"""Convert the official single-head MIT MACE checkpoints to PFW MACE HDF5 v1."""
import argparse
import hashlib
import io
import tempfile
from pathlib import Path

import e3nn
import h5py
import mace
import numpy as np
import torch

from export_off23_small import block_layout, dense_linear, export_layer_coefficients, normalized_silu

UPSTREAM = "https://github.com/ACEsuit/mace-foundations/releases/download/"
CHECKPOINTS = {
    "mace-mp-0-small": ("mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model",
                        "2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736"),
    "mace-mp-0-medium": ("mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model",
                         "01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845"),
    "mace-mp-0b3-medium": ("mace_mp_0b3/mace-mp-0b3-medium.model",
                           "2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012"),
}
EXPORTER_VERSION = "1.0.0"


def load_checkpoint(model_id, path):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != CHECKPOINTS[model_id][1]:
        raise ValueError(f"{model_id}: checkpoint SHA-256 mismatch")
    # Only the verified upstream pickle may run through torch.load.
    model = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    dtype, = {str(p.dtype).removeprefix("torch.") for p in model.parameters()}
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return model.double().eval(), dtype


class ModelFile:
    def __init__(self, file):
        self.file = file

    def array(self, name, values, axes):
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        if values.ndim != len(axes) or not np.isfinite(values).all():
            raise ValueError(f"{name}: invalid shape or nonfinite data")
        for i in (1, 2):
            prefix = f"layer{i}_"
            if name.startswith(prefix):
                name = f"layers/{i}/" + name[len(prefix):]
                break
        dtype = "<i8" if values.dtype.kind in "iu" else "<f8"
        dataset = self.file.create_dataset(name, data=values.astype(dtype), track_times=False)
        dataset.attrs["axes"] = ",".join(axes)


def channel_blocks(module, indices, species=None, source_layout=None):
    """Probe the serialized linear operation, including e3nn normalization."""
    source = module.irreps_in if species is None else module.irreps_in1
    if source_layout is not None:
        if source_layout.simplify() != source.simplify():
            raise ValueError("linear input does not match tensor-product outputs")
        source = source_layout
    target = module.irreps_out
    eye = torch.eye(source.dim)
    conditions = [None] if species is None else list(torch.eye(species))
    blocks = [[] for _ in indices]
    for attrs in conditions:
        dense = (module(eye) if attrs is None else module(eye, attrs.expand(len(eye), -1))).T
        for maps, (i, j) in zip(blocks, indices):
            co, out = target[j]
            if i is None:
                maps.append(torch.zeros(co, 0))
                continue
            ci, ir = source[i]
            if ir != out:
                raise ValueError("channel map mixes unmatched irreps")
            src, dst = source.slices()[i], target.slices()[j]
            block = dense[dst, src].reshape(co, ir.dim, ci, ir.dim)
            effective = block[:, 0, :, 0].clone()
            expected = torch.einsum("oc,ab->oacb", effective, torch.eye(ir.dim))
            torch.testing.assert_close(block, expected, rtol=0, atol=1e-14)
            maps.append(effective)
            dense[dst, src] = 0
        if torch.count_nonzero(dense):
            raise ValueError("unexported channel map")
    return [torch.stack(maps, dim=-1) for maps in blocks]


def matching_block(irreps, ir, optional=False):
    matches = [i for i, (_, other) in enumerate(irreps) if ir == other]
    if optional and not matches:
        return None
    match, = matches
    return match


def export_layer(file, model, i, interaction, product):
    prefix = f"layer{i}_"
    group = file.file.require_group(f"layers/{i}")
    variant = type(interaction).__name__
    group.attrs["interaction"] = variant
    residual = variant in ("RealAgnosticResidualInteractionBlock",
                           "RealAgnosticDensityResidualInteractionBlock")
    if variant not in ("RealAgnosticInteractionBlock", "RealAgnosticDensityInteractionBlock",
                       "RealAgnosticResidualInteractionBlock", "RealAgnosticDensityResidualInteractionBlock"):
        raise ValueError(f"unsupported interaction {variant}")
    if product.use_sc != residual:
        raise ValueError("interaction and product residual differ")
    group.attrs["average_neighbors"] = float(interaction.avg_num_neighbors)
    tp = interaction.conv_tp
    if (product.symmetric_contractions.irreps_in != interaction.linear.irreps_out
            or product.linear.irreps_in != product.symmetric_contractions.irreps_out
            or interaction.linear_up.irreps_out != tp.irreps_in1):
        raise ValueError(f"inconsistent irrep layouts in layer {i}")
    for name, irreps in {
        "input": interaction.linear_up.irreps_in, "up": tp.irreps_in1, "edge": tp.irreps_in2,
        "message": tp.irreps_out, "density": interaction.linear.irreps_out,
        "output": product.linear.irreps_out, "symmetric": product.symmetric_contractions.irreps_out,
    }.items():
        file.array(prefix + name, block_layout(irreps), ["block", "L_parity_channels"])

    skip = interaction.skip_tp
    maps = (
        ("lift", interaction.linear_up, [(b, b) for b in range(len(tp.irreps_in1))], None),
        ("post", interaction.linear, [(b, matching_block(interaction.linear.irreps_out, ir))
                                     for b, (_, ir) in enumerate(tp.irreps_out)], None),
        ("skip", skip, [(matching_block(skip.irreps_in1, ir, optional=residual), b)
                        for b, (_, ir) in enumerate(skip.irreps_out)], len(model.atomic_numbers)),
        ("mix", product.linear, [(b, b) for b in range(len(product.linear.irreps_out))], None),
    )
    for name, layer, indices, species in maps:
        for b, matrix in enumerate(channel_blocks(layer, indices, species, tp.irreps_out if name == "post" else None), 1):
            file.array(prefix + f"{name}{b}", matrix, ["out_channel", "in_channel", "species"])

    if "Density" in variant:
        stage, = interaction.density_fn
        if stage.act is not None or stage.var_in != 1 or stage.var_out != 1:
            raise ValueError("unsupported density function")
        file.array(prefix + "density_weights", (stage.weight / stage.h_in**0.5).flatten(), ["radial"])
    export_layer_coefficients(file, i, interaction, product)


@torch.no_grad()
def export_model(model, dtype, model_id, output):
    if (type(model).__name__ != "ScaleShiftMACE" or len(model.interactions) != 2
            or len(model.products) != 2 or len(model.readouts) != 2
            or len(getattr(model, "heads", ["default"])) != 1
            or any(hasattr(model, name) for name in ("joint_embedding", "embedding_readout"))):
        raise ValueError("unsupported model structure")
    radial = model.radial_embedding
    harmonics = model.spherical_harmonics
    if (type(radial.bessel_fn).__name__ != "BesselBasis"
            or type(radial.cutoff_fn).__name__ != "PolynomialCutoff"
            or float(model.r_max) != float(radial.cutoff_fn.r_max)
            or not harmonics.normalize or harmonics.normalization != "component"):
        raise ValueError("unsupported basis")
    url, digest = CHECKPOINTS[model_id]
    with h5py.File(output, "w") as h5:
        file = ModelFile(h5)
        h5.attrs.update(schema="pfw-mace", schema_version=np.int64(1), model_id=model_id,
                        checkpoint_url=UPSTREAM+url, checkpoint_sha256=digest, license="MIT",
                        model_class=type(model).__name__, original_dtype=dtype,
                        mace_torch=mace.__version__, pytorch=str(torch.__version__),
                        e3nn=e3nn.__version__, exporter_version=EXPORTER_VERSION)
        file.array("species", model.atomic_numbers, ["species"])
        file.array("embedding", dense_linear(model.node_embedding.linear), ["feature", "species"])
        file.array("atomic_energies", model.atomic_energies_fn.atomic_energies.flatten(), ["species"])
        file.array("harmonics", block_layout(harmonics.irreps_out), ["block", "L_parity_channels"])
        basis = h5.create_group("radial")
        basis.attrs.update(basis="bessel", cutoff=float(model.r_max), cutoff_kind="polynomial",
                           cutoff_power=np.int64(radial.cutoff_fn.p), prefactor=float(radial.bessel_fn.prefactor),
                           cutoff_placement="basis" if getattr(radial, "apply_cutoff", True) else "message")
        file.array("radial/frequencies", radial.bessel_fn.bessel_weights, ["radial"])
        transform = getattr(radial, "distance_transform", None)
        basis.attrs["transform"] = "identity" if transform is None else "agnesi"
        if transform is not None:
            if type(transform).__name__ != "AgnesiTransform":
                raise ValueError(f"unsupported distance transform {type(transform).__name__}")
            basis.attrs.update(a=float(transform.a), p=float(transform.p), q=float(transform.q))
            file.array("radial/radii", transform.covalent_radii[model.atomic_numbers], ["species"])
        repulsion = h5.create_group("repulsion")
        rep = getattr(model, "pair_repulsion_fn", None)
        repulsion.attrs["kind"] = "none" if rep is None else "zbl"
        if rep is not None:
            if type(rep).__name__ != "ZBLBasis":
                raise ValueError(f"unsupported repulsion {type(rep).__name__}")
            repulsion.attrs.update(cutoff_power=np.int64(rep.p), exponent=float(rep.a_exp),
                                   screening_prefactor=float(rep.a_prefactor)*0.529, coulomb=14.3996)
            file.array("repulsion/coefficients", rep.c, ["term"])
            file.array("repulsion/decays", [3.2, 0.9423, 0.4028, 0.2016], ["term"])
            file.array("repulsion/radii", rep.covalent_radii[model.atomic_numbers], ["species"])
        for i, (interaction, product, readout) in enumerate(zip(model.interactions, model.products, model.readouts), 1):
            export_layer(file, model, i, interaction, product)
            if i == 1 and type(readout).__name__ == "LinearReadoutBlock":
                stages, acts = [readout.linear], [0.]
            elif i == 2 and type(readout).__name__ == "NonLinearReadoutBlock":
                stages = [readout.linear_1, readout.linear_2]
                acts = [normalized_silu(readout.non_linearity.acts[0]), 0.]
            else:
                raise ValueError(f"unsupported readout {type(readout).__name__}")
            for j, stage in enumerate(stages, 1):
                matrix = dense_linear(stage)
                if j == 1:
                    b = matching_block(stage.irreps_in, e3nn.o3.Irrep("0e"))
                    scalar = stage.irreps_in.slices()[b]
                    if torch.count_nonzero(matrix[:, :scalar.start]) or torch.count_nonzero(matrix[:, scalar.stop:]):
                        raise ValueError("readout uses nonscalar features")
                    matrix = matrix[:, scalar]
                file.array(f"layer{i}_readout{j}", matrix, ["out_channel", "in_channel"])
            file.array(f"layer{i}_readout_activations", acts, ["stage"])
        h5.attrs.update(scale=float(model.scale_shift.scale), shift=float(model.scale_shift.shift))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", choices=CHECKPOINTS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model, dtype = load_checkpoint(args.model_id, args.checkpoint)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, suffix=".h5", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        export_model(model, dtype, args.model_id, temporary)
        temporary.replace(args.output)
    except Exception as error:
        raise ValueError(f"{args.model_id}: {error}") from error
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
