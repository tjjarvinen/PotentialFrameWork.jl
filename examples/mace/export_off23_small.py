"""Export the pinned MACE-OFF23 Small checkpoint and CPU Float64 references."""
import argparse
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path

import e3nn
import ase
import mace
import numpy as np
import torch
from mace import modules  # Load official classes for checkpoint deserialization.
from mace.modules.utils import get_edge_vectors_and_lengths

SHA256 = "165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f"
ATOMIC_NUMBERS = [6, 6, 8, 1, 1, 1, 1, 1, 1]
# ASE's CH3CH2OH molecule, frozen here in Å. Index 3 (zero-based) is the OH H.
ETHANOL = [
    [1.168181, -0.400382, 0.0],
    [0.0, 0.559462, 0.0],
    [-1.190083, -0.227669, 0.0],
    [-1.946623, 0.381525, 0.0],
    [0.042557, 1.207508, 0.886933],
    [0.042557, 1.207508, -0.886933],
    [2.115891, 0.144800, 0.0],
    [1.128599, -1.037234, 0.885881],
    [1.128599, -1.037234, -0.885881],
]
DIAMOND_CELLS = (
    ("diamond-noncubic1.xyz", 2, 1.785, True),
    ("diamond-noncubic2.xyz", 16, 3.570, True),
    ("diamond-noncubic3.xyz", 54, 5.355, True),
    ("diamond2.xyz", 64, 7.14, False),
    ("diamond3.xyz", 216, 10.71, False),
    ("diamond4.xyz", 512, 14.28, False),
)


def require(condition, detail):
    if not condition:
        raise ValueError(f"Unsupported OFF23 Small checkpoint structure: {detail}")


class Fixture:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self.arrays = {}

    def array(self, name, values, axes):
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        values = np.asarray(values)
        dtype = "<i8" if values.dtype.kind in "iu" else "<f8"
        values = values.astype(dtype)
        if values.ndim != len(axes):
            raise ValueError(f"{name}: shape {values.shape} does not match axes {axes}")
        filename = f"{name}.bin"
        (self.directory / filename).write_bytes(values.tobytes(order="F"))
        self.arrays[name] = dict(file=filename, dtype=dtype, shape=list(values.shape), axes=axes)

    def manifest(self, metadata):
        def entries(d):
            return [f"{key} = {json.dumps(value)}" for key, value in d.items()]

        lines = entries(metadata)
        for name, spec in self.arrays.items():
            lines.extend(["", f"[arrays.{name}]", *entries(spec)])
        (self.directory / "manifest.toml").write_text("\n".join(lines) + "\n")


def block_layout(irreps):
    return [[ir.l, ir.p, mul] for mul, ir in irreps]


def dense_linear(module):
    return module(torch.eye(module.irreps_in.dim)).T


def channel_maps(module, elements=None):
    """Fold e3nn's instruction normalization into component-shared channel maps."""
    if elements is None:
        matrix = dense_linear(module).unsqueeze(-1)
        input_irreps = module.irreps_in
    else:
        input_irreps = module.irreps_in1
        basis = torch.eye(input_irreps.dim)
        matrix = torch.stack([
            module(basis, one_hot.expand(len(basis), -1)).T
            for one_hot in torch.eye(elements)
        ], dim=2)
    result = []
    require(len(input_irreps) == len(module.irreps_out), "channel map block count")
    for (ci, ri), (co, ro), src, dst in zip(
        input_irreps, module.irreps_out, input_irreps.slices(), module.irreps_out.slices()
    ):
        require(ri == ro, "channel map irrep")
        require(torch.count_nonzero(matrix[dst, :src.start]) == 0, "cross-block map")
        require(torch.count_nonzero(matrix[dst, src.stop:]) == 0, "cross-block map")
        block = matrix[dst, src].reshape(co, ro.dim, ci, ri.dim, -1)
        effective = block[:, 0, :, 0, :]
        reconstructed = torch.einsum("ocs,ab->oacbs", effective, torch.eye(ri.dim))
        require(torch.allclose(block, reconstructed, rtol=0, atol=1e-14), "component mixing")
        result.append(effective)
    return result


def normalized_silu(act):
    require(type(act).__name__ == "normalize2mom" and act.f.__name__ == "silu",
            "expected normalized SiLU")
    return act.cst


def export_layer(fixture, i, interaction, product, elements):
    prefix = f"layer{i}_"
    residual = i == 2
    require(type(interaction).__name__ == (
        "RealAgnosticResidualInteractionBlock" if residual else "RealAgnosticInteractionBlock"
    ) and product.use_sc == residual, "interaction and self-connection variants")
    tp = interaction.conv_tp
    data = {
        "input": block_layout(interaction.linear_up.irreps_in),
        "up": block_layout(tp.irreps_in1),
        "edge": block_layout(tp.irreps_in2),
        "message": block_layout(tp.irreps_out),
        "density": block_layout(interaction.linear.irreps_out),
        "output": block_layout(product.linear.irreps_out),
        "symmetric": block_layout(product.symmetric_contractions.irreps_out),
    }
    for key, layout in data.items():
        fixture.array(prefix + key, layout, ["block", "L_parity_channels"])
    for key, module, species in (
        ("lift", interaction.linear_up, None),
        ("post", interaction.linear, None),
        ("skip", interaction.skip_tp, elements),
        ("mix", product.linear, None),
    ):
        for b, matrix in enumerate(channel_maps(module, species), 1):
            fixture.array(prefix + f"{key}{b}", matrix, ["out_channel", "in_channel", "species"])
    export_layer_coefficients(fixture, i, interaction, product)


def export_layer_coefficients(fixture, i, interaction, product):
    prefix = f"layer{i}_"
    tp = interaction.conv_tp
    # Recover the *effective* component coefficients from the serialized e3nn
    # primitive. This also captures any normalization folded into its code.
    paths = []
    offset = 0
    for p, instruction in enumerate(tp.instructions, 1):
        a, b, c = instruction.i_in1, instruction.i_in2, instruction.i_out
        ci, ri = tp.irreps_in1[a]
        ce, re = tp.irreps_in2[b]
        co, ro = tp.irreps_out[c]
        require(instruction.connection_mode == "uvu" and instruction.has_weight
                and ci == co and ce == 1 and instruction.path_shape == (ci, 1), "TP path mode")
        n = ri.dim * re.dim
        sender = torch.zeros(n, tp.irreps_in1.dim)
        harmonic = torch.zeros(n, tp.irreps_in2.dim)
        weights = torch.zeros(n, tp.weight_numel)
        pairs = torch.cartesian_prod(torch.arange(ri.dim), torch.arange(re.dim))
        rows = torch.arange(n)
        sender[rows, tp.irreps_in1.slices()[a].start + pairs[:, 0]] = 1
        harmonic[rows, tp.irreps_in2.slices()[b].start + pairs[:, 1]] = 1
        weights[:, offset] = 1
        start = tp.irreps_out.slices()[c].start
        coeff = tp(sender, harmonic, weights)[:, start:start + ro.dim]
        fixture.array(prefix + f"cg{p}", coeff.reshape(ri.dim, re.dim, ro.dim).permute(2, 0, 1),
                      ["out_component", "input_component", "edge_component"])
        paths.append([a + 1, b + 1, c + 1, offset + 1])
        offset += ci
    require(offset == tp.weight_numel, "radial weight coverage")
    fixture.array(prefix + "paths", paths, ["path", "input_edge_output_radial_start"])

    activations = []
    for j, layer in enumerate(interaction.conv_tp_weights, 1):
        require(layer.var_in == layer.var_out == 1, "radial MLP variances")
        fixture.array(prefix + f"radial{j}", layer.weight.T / layer.h_in**0.5,
                      ["out_channel", "in_channel"])
        activations.append(0.0 if layer.act is None else normalized_silu(layer.act))
    fixture.array(prefix + "radial_activations", activations, ["stage"])
    orders = []
    for b, (contraction, (_, ir)) in enumerate(zip(
        product.symmetric_contractions.contractions, product.symmetric_contractions.irreps_out
    ), 1):
        order = contraction.correlation
        orders.append(order)
        for degree in range(1, order + 1):
            U = contraction.U_tensors(degree)
            if ir.dim == 1:
                U = U.unsqueeze(0)
            W = contraction.weights_max if degree == order else contraction.weights[order - degree - 1]
            fixture.array(prefix + f"U{b}_{degree}", U,
                          ["out_component", *[f"angular{q}" for q in range(1, degree+1)], "path"])
            fixture.array(prefix + f"W{b}_{degree}", W.permute(1, 2, 0),
                          ["path", "channel", "species"])
    fixture.array(prefix + "orders", orders, ["block"])


def export_model(m, fixture, stored_dtype):
    require(type(m).__name__ == "ScaleShiftMACE" and len(m.interactions) == 2
            and len(m.products) == 2 and len(m.readouts) == 2, "model class or layer count")
    require(not any(hasattr(m, k) for k in ("pair_repulsion", "joint_embedding", "embedding_readout")),
            "additional energy terms")
    radial = m.radial_embedding
    require(type(radial.bessel_fn).__name__ == "BesselBasis"
            and type(radial.cutoff_fn).__name__ == "PolynomialCutoff"
            and not hasattr(radial, "distance_transform"), "radial embedding")
    harmonics = m.spherical_harmonics
    require(harmonics.normalize and harmonics.normalization == "component", "edge harmonics")
    fixture.array("harmonics", block_layout(harmonics.irreps_out), ["block", "L_parity_channels"])
    fixture.array("species", m.atomic_numbers, ["species"])
    fixture.array("embedding", dense_linear(m.node_embedding.linear), ["feature", "species"])
    fixture.array("atomic_energies", m.atomic_energies_fn.atomic_energies.flatten(), ["species"])
    fixture.array("bessel_frequencies", radial.bessel_fn.bessel_weights, ["radial"])
    for i, (interaction, product) in enumerate(zip(m.interactions, m.products), 1):
        export_layer(fixture, i, interaction, product, len(m.atomic_numbers))
    r1, r2 = m.readouts
    require(type(r1).__name__ == "LinearReadoutBlock"
            and type(r2).__name__ == "NonLinearReadoutBlock", "readout classes")
    for name, layer in (("readout1", r1.linear), ("readout2_in", r2.linear_1),
                        ("readout2_out", r2.linear_2)):
        fixture.array(name, dense_linear(layer), ["out_channel", "in_channel"])
    return dict(
        format="pfw-mace-off23-small-1", checkpoint_sha256=SHA256,
        mace_torch=mace.__version__, pytorch=str(torch.__version__), e3nn=e3nn.__version__,
        stored_dtype=stored_dtype, reference_dtype="float64", order="column-major",
        cutoff=float(m.r_max), bessel_prefactor=float(radial.bessel_fn.prefactor),
        cutoff_power=int(radial.cutoff_fn.p), apply_cutoff_at_basis=getattr(radial, "apply_cutoff", True),
        interaction_variants=[type(x).__name__ for x in m.interactions],
        average_neighbors=[float(x.avg_num_neighbors) for x in m.interactions],
        product_residual=[product.use_sc for product in m.products],
        readout_activation=normalized_silu(r2.non_linearity.acts[0]),
        scale=float(m.scale_shift.scale), shift=float(m.scale_shift.shift),
    )


def trace(m, fixture, name, positions):
    prefix = name + "_"
    positions = torch.tensor(positions)
    differences = positions[:, None, :] - positions[None, :, :]
    distances = torch.linalg.vector_norm(differences, dim=-1)
    edges = torch.nonzero((distances < m.r_max) & ~torch.eye(len(positions), dtype=torch.bool)).T
    n = len(positions)
    channels = [m.atomic_numbers.tolist().index(z) for z in ATOMIC_NUMBERS]
    data = dict(
        positions=positions, edge_index=edges, shifts=torch.zeros(edges.shape[1], 3),
        unit_shifts=torch.zeros(edges.shape[1], 3),
        node_attrs=torch.eye(len(m.atomic_numbers))[channels], batch=torch.zeros(n, dtype=torch.long),
        ptr=torch.tensor([0, n]), cell=torch.zeros(1, 3, 3),
    )
    vectors, lengths = get_edge_vectors_and_lengths(positions, edges, data["shifts"])
    fixture.array(prefix + "positions", positions.T, ["xyz", "atom"])
    fixture.array(prefix + "edges", edges, ["sender_receiver", "edge"])
    fixture.array(prefix + "displacements", vectors.T, ["xyz", "edge"])
    activations = {}

    def capture(module, key, get_value=lambda x: x):
        def hook(_module, _args, output):
            activations[key] = get_value(output)
        return module.register_forward_hook(hook)

    hooks = [capture(m.spherical_harmonics, "harmonics"),
             capture(m.radial_embedding, "radial", lambda x: x[0]),
             capture(m.node_embedding, "embedding"),
             capture(m.scale_shift, "node_interaction"),
             capture(m.atomic_energies_fn, "node_reference")]
    for i, (interaction, product, readout) in enumerate(zip(m.interactions, m.products, m.readouts), 1):
        hooks.extend([
            capture(interaction.conv_tp_weights, f"radial_weights{i}"),
            capture(interaction, f"density{i}", lambda x: x[0]),
            capture(product, f"features{i}"),
            capture(readout, f"readout{i}"),
        ])
    try:
        out = m(data, compute_force=True, compute_virials=True, compute_stress=False,
                compute_edge_forces=True)
    finally:
        for hook in hooks:
            hook.remove()
    for key, value in activations.items():
        if key.startswith("density"):
            axes = ["angular", "channel", "atom"]
        elif key in ("harmonics", "radial") or key.startswith("radial_weights"):
            axes = ["component", "edge"]
        elif key == "node_interaction":
            axes = ["atom"]
        else:
            axes = ["component", "atom"]
            if value.ndim == 1:
                value = value.unsqueeze(-1)
        fixture.array(prefix + key, value.permute(*reversed(range(value.ndim))), axes)
    fixture.array(prefix + "node_energy", out["node_energy"], ["atom"])
    fixture.array(prefix + "energies", torch.cat([out["interaction_energy"], out["energy"]]),
                  ["interaction_total"])
    fixture.array(prefix + "forces", out["forces"].T, ["xyz", "atom"])
    # torch-MACE differentiates a symmetric displacement for its virial. Use
    # its edge energy gradients to recover the raw tensor in PFW's convention.
    # Both vectors and their cotangents are in receiver-minus-sender order.
    virial = -vectors.T @ out["edge_forces"]
    torch.testing.assert_close((virial + virial.T) / 2, out["virials"][0], atol=2e-12, rtol=2e-12)
    fixture.array(prefix + "virial", virial, ["displacement_xyz", "gradient_xyz"])
    return out["energy"].item(), out["interaction_energy"].item()


def periodic_graph(model, atoms):
    from mace.data import AtomicData, config_from_atoms
    from mace.tools import AtomicNumberTable, torch_geometric

    graph = AtomicData.from_config(
        config_from_atoms(atoms), AtomicNumberTable(model.atomic_numbers.tolist()), float(model.r_max)
    )
    return torch_geometric.Batch.from_data_list([graph]).to_dict()


def image_edges(graph):
    return torch.cat((graph["edge_index"].T, graph["unit_shifts"].to(torch.int64)), dim=1)


def check_periodic_strain(model, atoms, graph, virial, strain):
    edges = sorted(map(tuple, image_edges(graph).tolist()))
    errors = []
    for h, tolerance in ((1e-4, 6e-4), (3e-5, 5e-5), (1e-5, 2e-5)):
        energies = []
        for sign in (1, -1):
            moved = atoms.copy()
            moved.set_cell(atoms.cell.array @ (np.eye(3) + sign * h * strain), scale_atoms=True)
            data = periodic_graph(model, moved)
            if sorted(map(tuple, image_edges(data).tolist())) != edges:
                raise ValueError("Periodic strain finite difference changed the directed image graph")
            with torch.no_grad():
                energies.append(model(data, compute_force=False)["energy"].item())
        derivative = -(energies[0] - energies[1]) / (2 * h)
        error = abs(derivative - np.sum(virial.detach().numpy() * strain))
        if error > tolerance:
            raise ValueError(f"Periodic virial finite difference error {error} exceeds {tolerance}")
        errors.append(error)
    if not errors[2] < errors[1] < errors[0]:
        raise ValueError(f"Periodic virial finite difference did not converge: {errors}")
    return errors


def export_periodic(model, fixture, directory):
    from ase.io import read

    for filename, count, length, skew in DIAMOND_CELLS:
        atoms = read(directory / filename, format="extxyz")
        expected_cell = length * (np.ones((3, 3)) - np.eye(3) if skew else np.eye(3))
        if len(atoms) != count or not atoms.pbc.all() or not np.all(atoms.numbers == 6):
            raise ValueError(f"{filename}: unexpected atom count, species or periodicity")
        np.testing.assert_array_equal(atoms.cell.array, expected_cell)

        graph = periodic_graph(model, atoms)
        edges = graph["edge_index"]
        shifts = graph["unit_shifts"]
        torch.testing.assert_close(graph["positions"], torch.from_numpy(atoms.positions), atol=0, rtol=0)
        torch.testing.assert_close(graph["cell"], torch.from_numpy(atoms.cell.array), atol=0, rtol=0)
        torch.testing.assert_close(shifts, shifts.round(), atol=0, rtol=0)
        torch.testing.assert_close(shifts @ graph["cell"], graph["shifts"], atol=2e-14, rtol=0)
        vectors, _ = get_edge_vectors_and_lengths(graph["positions"], edges, graph["shifts"])
        out = model(graph.copy(), compute_force=True, compute_virials=True, compute_stress=False,
                    compute_edge_forces=True)
        virial = -vectors.T @ out["edge_forces"]
        torch.testing.assert_close((virial + virial.T) / 2, out["virials"][0], atol=2e-11, rtol=2e-11)

        prefix = f"diamond_{count}_"
        fixture.array(prefix + "positions", atoms.positions.T, ["xyz", "atom"])
        fixture.array(prefix + "species", atoms.numbers, ["atom"])
        fixture.array(prefix + "cell", atoms.cell.array.T, ["xyz", "lattice"])
        fixture.array(prefix + "pbc", atoms.pbc.astype(np.int64), ["lattice"])
        fixture.array(prefix + "energy", out["energy"], ["total"])
        fixture.array(prefix + "interaction_energy", out["interaction_energy"], ["total"])
        fixture.array(prefix + "forces", out["forces"].T, ["xyz", "atom"])
        fixture.array(prefix + "virial", virial, ["displacement_xyz", "gradient_xyz"])
        if count in (2, 16):
            fixture.array(prefix + "edges", edges, ["sender_receiver", "edge"])
            fixture.array(prefix + "shifts", shifts.to(torch.int64).T, ["lattice", "edge"])
            fixture.array(prefix + "displacements", vectors.T, ["xyz", "edge"])
        if count in (2, 54):
            strain = (np.diag([1., 0., 0.]) if count == 2
                      else np.array([[0., 0., 1.], [0., 0., 0.], [1., 0., 0.]]))
            errors = check_periodic_strain(model, atoms, graph, out["virials"][0], strain)
            print(f"{filename}: Python virial FD errors (eV) {errors}", flush=True)
        print(f"{filename}: {count} atoms, {edges.shape[1]} directed edges", flush=True)

    return dict(periodic_files=[row[0] for row in DIAMOND_CELLS], ase=ase.__version__,
                matscipy=version("matscipy"), numpy=np.__version__,
                periodic_graph="mace.data.AtomicData.from_config",
                periodic_shift="receiver_image", length_unit="angstrom", energy_unit="eV",
                force_unit="eV/angstrom", virial_unit="eV",
                virial="negative_edge_displacement_outer_energy_gradient")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--periodic-structures", type=Path, help="directory with the six diamond ext-XYZ files")
    args = parser.parse_args()
    payload = args.checkpoint.read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        parser.error("checkpoint does not match the pinned official MACE-OFF23 Small SHA-256")
    # Only the verified upstream pickle may run through torch.load.
    model = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
    stored_dtype = str(next(model.parameters()).dtype)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    model = model.double().eval()
    fixture = Fixture(args.fixture)
    with torch.no_grad():
        metadata = export_model(model, fixture, stored_dtype)
    fixture.array("ethanol_species", ATOMIC_NUMBERS, ["atom"])
    moved = np.array(ETHANOL)
    moved[3, 0] += 0.025
    base = trace(model, fixture, "ethanol", ETHANOL)
    perturbed = trace(model, fixture, "perturbed", moved)
    fixture.array("ethanol_delta", np.array(perturbed) - base, ["total_interaction"])
    if args.periodic_structures is not None:
        metadata.update(export_periodic(model, fixture, args.periodic_structures))
    fixture.manifest(dict(**metadata, edge_index_base=0, displacement="receiver_minus_sender",
                          hydroxyl_h_index=3, hydroxyl_h_delta_angstrom=[0.025, 0.0, 0.0]))
    print(metadata)
    print(f"Ethanol total/interaction (eV) {base}; perturbed {perturbed}")


if __name__ == "__main__":
    main()
