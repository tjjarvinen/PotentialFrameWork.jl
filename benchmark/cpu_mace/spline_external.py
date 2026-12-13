"""Match stock Torch-MACE and Symmetrix-XL public EFV calls to direct PFW FP64."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import time
import tomllib

from ase.stress import voigt_6_to_full_3x3_stress
import h5py
import numpy as np
import torch

from torch_baseline import (
    CHECKPOINTS, HERE, SUITE, atoms_from_file, image_edges, load_checkpoint, samples, sha,
)

MODEL_ID = "mace-mp-0-medium"
CASES = SUITE["symmetrix"]["cases"]
MOVED = "water0000_displaced"
PROPERTIES = ["energy", "forces", "stress"]
TARGET_FILE = HERE / "results/2026-12-13-fp32-9950x/targets.toml"
TARGETS = tomllib.loads(TARGET_FILE.read_text())


def export_symmetrix(checkpoint, model_path, points):
    from symmetrix.extract_mace_data import extract_mace_data

    assert sha(checkpoint) == CHECKPOINTS[MODEL_ID][1]
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    model = extract_mace_data(str(checkpoint), num_spline_points=points)
    with model_path.open("w") as stream:
        json.dump(model, stream, separators=(",", ":"))
    return dict(export_seconds=time.perf_counter()-start, export_torch_default_dtype="float64",
                export_model_dtype="float64 (0.2.0 extractor explicitly widens the model)",
                export_format="universal compact", num_spline_points=points,
                exported_model_sha256=sha(model_path), exported_json_bytes=model_path.stat().st_size,
                radial_network_shapes={key: net["shape"] for key,net in model["compact_radial"]["networks"].items()})


def torch_calculator(checkpoint):
    from mace.calculators import MACECalculator

    start = time.perf_counter()
    model, source_dtype = load_checkpoint(MODEL_ID, checkpoint)
    calc = MACECalculator(models=model, device="cpu", default_dtype="float32")
    dtype = {str(p.dtype) for model in calc.models for p in model.parameters()}
    assert dtype == {"torch.float32"} and torch.get_num_threads() == torch.get_num_interop_threads() == 1
    return calc, dict(load_seconds=time.perf_counter()-start, runtime_dtype="float32",
                      checkpoint_dtype=source_dtype, parameter_dtype=sorted(dtype),
                      packages={p:version(p) for p in ("mace-torch", "torch", "e3nn", "numpy", "ase", "matscipy", "h5py")})


def symmetrix_calculator(checkpoint, output, dtype, points):
    import symmetrix
    from symmetrix import Symmetrix

    assert version("symmetrix-xl") == "0.2.0" and os.environ["SYMMETRIX_BACKEND"] == "cpu"
    model_path = output.with_suffix(".model.json")
    meta = export_symmetrix(checkpoint, model_path, points)
    start = time.perf_counter()
    calc = Symmetrix(str(model_path), dtype=dtype, neighbor_skin=0.0, streamed_edges="direct")
    evaluator = calc.evaluator
    assert type(evaluator).__module__ == "symmetrix._native_cpu"
    assert calc._dtype == dtype and evaluator.scalar_size_bytes == np.dtype(dtype).itemsize
    assert calc.streamed_edges == "direct" and evaluator.streamed_edges_mode == "direct"
    meta.update(load_and_specialization_seconds=time.perf_counter()-start,
                packages={p:version(p) for p in ("symmetrix-xl", "ase", "matscipy", "numpy", "torch")},
                runtime_dtype=calc._dtype, native_evaluator=type(evaluator).__name__,
                radial_table_dtype=dtype,
                table_dtype_evidence="R0 and both R1 coefficient views use the native Precision template",
                radial_interval_selection_dtype="float64",
                native_scalar_bytes=evaluator.scalar_size_bytes,
                build=json.loads(Path(symmetrix.__file__).with_name("_backend_cpu.json").read_text()),
                execution_profile=calc.execution_profile, streamed_edges_mode=str(evaluator.streamed_edges_mode))
    return calc, meta


def text_attribute(group, key):
    value = group.attrs[key]
    return value.decode("utf-8") if isinstance(value, bytes) else value


def graph_edges(calc, atoms, backend):
    if backend == "torch":
        return image_edges(calc._atoms_to_batch(atoms).to_dict()).numpy()
    assert not calc._can_use_native_geometry(PROPERTIES), "expected zero-skin host graph route"
    _, _, _, sender, _, vectors, _, receiver = calc._mace_inputs(atoms)
    cartesian_shift = vectors - (atoms.positions[sender] - atoms.positions[receiver])
    shifts = np.linalg.solve(atoms.cell.array.T, cartesian_shift.T).T
    np.testing.assert_allclose(shifts, np.rint(shifts), atol=1e-12, rtol=0)
    return np.column_stack((sender, receiver, -np.rint(shifts).astype(int)))


def accuracy(calc, atoms, ref, virial):
    energy, interaction = (float(ref[name][0]) for name in ("energy","interaction"))
    total = float(calc.results["energy"])
    # The exported checkpoint folds the learned per-atom shift into its
    # references. Use the originating checkpoint's unshifted atomic sum.
    ref_atomic = energy-interaction
    if "node_energy" in calc.results:
        actual_interaction = float(np.sum(calc.results["node_energy"], dtype=np.float64))
    else:
        actual_interaction = total - ref_atomic
    f = np.asarray(calc.results["forces"], dtype=np.float64) - ref["forces"][()]
    v = np.asarray(virial, dtype=np.float64) - ref["virial"][()]
    metrics = dict(interaction_eV_per_atom=abs(actual_interaction-interaction)/len(atoms),
                   force_rms_eV_per_A=float(np.sqrt(np.mean(f*f))), force_max_eV_per_A=float(np.max(abs(f))),
                   virial_rms_eV=float(np.sqrt(np.mean(v*v))), virial_max_eV=float(np.max(abs(v))))
    return dict(actual=dict(total_eV=total, interaction_eV=actual_interaction),
                reference=dict(total_eV=energy, interaction_eV=interaction),
                total_error_eV=total-energy, interaction_error_eV=actual_interaction-interaction,
                passed=all(value <= TARGETS[key] for key,value in metrics.items()), **metrics)


def fp64_baseline_parity(calc, ref, virial, metrics):
    virial_ref = ref["virial"][()]
    symmetric = (virial_ref + virial_ref.T)/2
    return bool(abs(metrics["total_error_eV"]) <= 2e-8
                and np.isclose(metrics["actual"]["interaction_eV"], ref["interaction"][0], atol=3e-9, rtol=2e-11)
                and np.allclose(calc.results["forces"], ref["forces"][()], atol=3e-9, rtol=2e-11)
                and np.allclose(virial, symmetric, atol=3e-9, rtol=2e-11))


def torch_virial_diagnostics(calc, atoms, ref, count):
    from mace.modules.utils import get_edge_vectors_and_lengths

    model, = calc.models
    graph = calc._atoms_to_batch(atoms).to_dict()
    virial_ref = ref["virial"][()]
    for dtype in (torch.float32, torch.float64):
        def run():
            data = graph.copy()
            vectors, _ = get_edge_vectors_and_lengths(data["positions"], data["edge_index"], data["shifts"])
            evaluated = model(data, compute_force=True, compute_virials=False, compute_stress=False,
                              compute_edge_forces=True)
            products = -vectors.detach()[:, :, None] * evaluated["edge_forces"].detach()[:, None, :]
            assert products.dtype == torch.float32
            return products.sum(dim=0, dtype=dtype).double().numpy()

        error = run() - virial_ref
        rms, maximum = float(np.sqrt(np.mean(error*error))), float(np.max(abs(error)))
        yield dict(boundary="prepared accumulation diagnostic", virial_accumulator=str(dtype),
                   virial_rms_eV=rms, virial_max_eV=maximum,
                   passed=rms <= TARGETS["virial_rms_eV"] and maximum <= TARGETS["virial_max_eV"],
                   **samples(run,count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("torch", "symmetrix"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--points", type=int, default=2048)
    parser.add_argument("--samples", type=int, default=3)
    args = parser.parse_args()
    assert args.samples >= 1 and len(os.sched_getaffinity(0)) == 1
    fingerprint = CHECKPOINTS[MODEL_ID][1]
    meta = dict(backend=args.backend, model_id=MODEL_ID, checkpoint_sha256=fingerprint,
                requested_runtime_dtype=args.dtype, cpu_affinity=list(os.sched_getaffinity(0)),
                python=platform.python_version(), topology="host rebuild every public EFV call",
                target_file=str(TARGET_FILE.relative_to(HERE.parent.parent)), targets=TARGETS,
                thread_env={k:os.environ.get(k, "") for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")})
    data = dict(metadata=meta, results=[])
    rows = data["results"]

    def save():
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")

    try:
        if args.backend == "torch":
            assert args.dtype == "float32"
            calc, setup = torch_calculator(args.checkpoint)
        else:
            calc, setup = symmetrix_calculator(args.checkpoint, args.output, args.dtype, args.points)
        meta.update(setup)
        save()
        with h5py.File(args.reference) as file:
            assert text_attribute(file, "checkpoint_sha256") == fingerprint
            for name in (*CASES, MOVED):
                atoms, digest = atoms_from_file(SUITE["fixtures"]["water0000" if name == MOVED else name])
                if name == MOVED:
                    atoms.positions[0] += [0.005,-0.003,0.002]
                ref = file[name]
                assert digest == text_attribute(ref, "fixture_sha256")
                for actual, key in ((atoms.positions,"positions"), (atoms.cell.array,"cell"),
                                    (atoms.numbers,"species"), (atoms.pbc,"pbc")):
                    np.testing.assert_array_equal(actual, ref[key][()])
                edges = graph_edges(calc, atoms, args.backend)
                same = sorted(map(tuple, edges)) == sorted(map(tuple, ref["edges"][()]))

                def run():
                    calc.calculate(atoms, PROPERTIES)
                    return -atoms.get_volume()*voigt_6_to_full_3x3_stress(calc.results["stress"])

                start = time.perf_counter()
                virial = run()
                cold_s = time.perf_counter()-start
                row = dict(fixture=name, fixture_sha256=digest, atoms=len(atoms), edges=len(edges),
                           request="EFV_from_stress", boundary="public", image_graph_equal=same,
                           first_call_s=cold_s, **accuracy(calc, atoms, ref, virial))
                if args.backend == "symmetrix":
                    if args.dtype == "float64":
                        row["historical_fp64_parity"] = fp64_baseline_parity(calc, ref, virial, row)
                    row["execution_plan"] = calc.execution_plan
                    row["jit_diagnostics"] = list(map(str, calc.jit_diagnostics))
                    row["neighbor_graph_backend"] = calc.neighbor_graph_backend
                    active = len(calc.evaluator.active_atomic_numbers)
                    unordered = active*(active+1)//2
                    r0 = meta["radial_network_shapes"]["R0"][-1]
                    *_, embedding, r1 = meta["radial_network_shapes"]["R1"]
                    unit = 4*(meta["num_spline_points"]-1)*calc.evaluator.scalar_size_bytes
                    # The pinned lifecycle retains ordered R0, standard R1 and
                    # the factorized R1 embedding coefficient views.
                    row["radial_table_payload_bytes_from_source"] = dict(
                        R0=active**2*r0*unit, standard_R1=unordered*r1*unit,
                        factorized_R1=unordered*embedding*unit)
                    row["active_atomic_numbers"] = list(calc.evaluator.active_atomic_numbers)
                if name != MOVED:
                    row.update(samples(run,args.samples))
                rows.append(row)
                print(name, row["passed"], same, row.get("median_s"), flush=True)
                save()
                if args.backend == "torch" and (
                    row["virial_rms_eV"] > TARGETS["virial_rms_eV"]
                    or row["virial_max_eV"] > TARGETS["virial_max_eV"]
                ):
                    rows.extend(dict(fixture=name, **entry)
                                for entry in torch_virial_diagnostics(calc, atoms, ref, args.samples))
                    save()
        a = next(r for r in rows if r["fixture"] == "water0000")
        b = next(r for r in rows if r["fixture"] == MOVED)
        delta = {key: {k: b[key][k]-a[key][k] for k in a[key]} for key in ("actual","reference")}
        errors = {k: abs(delta["actual"][k]-delta["reference"][k]) for k in delta["actual"]}
        rows.append(dict(fixture="water0000", boundary="nearby configuration pair", **delta,
                         absolute_delta_errors_eV=errors, passed=max(errors.values()) <= TARGETS["nearby_delta_eV"]))
        save()
    except Exception as exc:
        meta["failure"] = f"{type(exc).__name__}: {exc}"
        save()
        raise


if __name__ == "__main__":
    main()
