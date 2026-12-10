"""Generate Torch-MACE references, then run one-core FP64 timing and optional replay."""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import sys
import time
import tomllib

import h5py
import numpy as np
from ase.io import read
from ase.stress import voigt_6_to_full_3x3_stress
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "examples" / "mace"))
from export_foundation import CHECKPOINTS, load_checkpoint
from export_off23_small import image_edges, periodic_graph
from reference_foundation import reference

SUITE = tomllib.loads((HERE / "suite.toml").read_text())


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atoms_from_file(spec):
    path = ROOT / "data" / "structures" / spec["file"]
    atoms = read(path, format="extxyz")
    assert len(atoms) == spec["atoms"] and all(atoms.pbc)
    assert Counter(atoms.symbols) == spec["composition"]
    assert np.isfinite(atoms.positions).all() and np.linalg.det(atoms.cell) > 0
    return atoms, sha(path)


def samples(run, count, warm=True, divisor=1):
    if warm:
        run()
    elapsed = []
    for _ in range(count):
        start = time.perf_counter()
        run()
        elapsed.append((time.perf_counter() - start) / divisor)
    return dict(seconds=elapsed, median_s=float(np.median(elapsed)),
                min_s=min(elapsed), max_s=max(elapsed), n=count)


def requests(model, atoms, graph, count):
    for request, forces, virial in (("E", False, False), ("EF", True, False), ("EFV", True, True)):
        for boundary in ("end_to_end", "prepared"):
            def run():
                data = graph.copy() if boundary == "prepared" else periodic_graph(model, atoms)
                with torch.set_grad_enabled(forces):
                    return model(data, compute_force=forces, compute_virials=virial)
            yield dict(request=request, boundary=boundary, **samples(run, count))


def ase_requests(model, cases, reference_path, count):
    from mace.calculators import MACECalculator

    calc = MACECalculator(models=model, device="cpu", default_dtype="float64")
    with h5py.File(reference_path) as file:
        for name in cases:
            atoms, digest = atoms_from_file(SUITE["fixtures"][name])
            ref = file[name]
            assert digest == ref.attrs["fixture_sha256"]
            graph = calc._atoms_to_batch(atoms).to_dict()
            edges = image_edges(graph).numpy()
            assert sorted(map(tuple, edges)) == sorted(map(tuple, ref["edges"][()]))
            def run():
                calc.calculate(atoms, ["energy", "forces", "stress"])
                return -atoms.get_volume()*voigt_6_to_full_3x3_stress(calc.results["stress"])
            virial = run()
            expected_virial = ref["virial"][()]
            np.testing.assert_allclose(calc.results["energy"], ref["energy"][0], atol=2e-8, rtol=0)
            np.testing.assert_allclose(calc.results["forces"], ref["forces"][()], atol=3e-9, rtol=2e-11)
            np.testing.assert_allclose(virial, (expected_virial+expected_virial.T)/2, atol=3e-9, rtol=2e-11)
            yield dict(fixture=name, fixture_sha256=digest, atoms=len(atoms),
                       edges=len(edges), cutoff=float(model.r_max), request="EFV_from_stress",
                       boundary="ase_end_to_end", image_graph_equal=True, **samples(run,count))

def replay(model, path, start, count, repetitions):
    frames = read(path, index=slice(start, start+count), format="extxyz")
    if len(frames) != count or any(not all(frame.pbc) for frame in frames):
        raise ValueError("requested periodic frame range is unavailable")
    def run():
        for atoms in frames:
            model(periodic_graph(model, atoms), compute_force=True, compute_virials=True)
    return dict(boundary="replay", request="EFV", trajectory_sha256=sha(path),
                first_frame_zero_based=start, frames=count, rebuilds_per_sample=count,
                topology="rebuild", **samples(run, repetitions, divisor=count))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("reference", "timing", "ase", "replay"))
    parser.add_argument("model_id", choices=CHECKPOINTS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--trajectory", type=Path)
    parser.add_argument("--reference", type=Path, help="validated Torch reference for stock ASE timings")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--frames", type=int, default=10)
    parser.add_argument("--cases", nargs="+", help="optional subset for a quick run")
    args = parser.parse_args()
    if args.samples < 1 or args.frames < 1 or args.start < 0:
        parser.error("require positive sample/frame counts and a nonnegative start")
    if args.phase == "replay" and args.trajectory is None:
        parser.error("replay requires --trajectory")
    if args.phase == "ase" and args.reference is None:
        parser.error("ase requires --reference")
    assert len(os.sched_getaffinity(0)) == 1, "pin the process to one logical CPU using taskset"
    model, dtype = load_checkpoint(args.model_id, args.checkpoint)
    assert {p.dtype for p in model.parameters()} == {torch.float64}
    meta = dict(model_id=args.model_id, checkpoint_sha256=CHECKPOINTS[args.model_id][1],
                backend="Torch-MACE", checkpoint_dtype=dtype, compute_dtype="float64",
                cpu_affinity=list(os.sched_getaffinity(0)), python=platform.python_version(),
                packages={p:version(p) for p in ("mace-torch", "torch", "e3nn", "numpy", "ase", "matscipy", "h5py")},
                threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                thread_env={k:os.environ.get(k, "") for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
                topology="rebuild from ASE on end-to-end calls; immutable geometry in prepared calls")
    if args.phase == "replay":
        data = replay(model, args.trajectory, args.start, args.frames, args.samples)
        args.output.write_text(json.dumps(dict(metadata=meta, results=[data]), indent=2)+"\n")
        return
    cases = args.cases or SUITE["models"][args.model_id]
    if args.phase == "ase":
        results = []
        for record in ase_requests(model,cases,args.reference,args.samples):
            results.append(record)
            print(record["fixture"], record["boundary"], record["median_s"], flush=True)
            args.output.write_text(json.dumps(dict(metadata=meta,results=results), indent=2)+"\n")
    elif args.phase == "reference":
        with h5py.File(args.output, "w") as file:
            file.attrs["checkpoint_sha256"] = meta["checkpoint_sha256"]
            for name in cases:
                atoms, digest = atoms_from_file(SUITE["fixtures"][name])
                group = file.create_group(name)
                group.attrs["fixture_sha256"] = digest
                reference(model, atoms, group, name)
    else:
        results = []
        for name in cases:
            atoms, digest = atoms_from_file(SUITE["fixtures"][name])
            graph = periodic_graph(model, atoms)
            for record in requests(model, atoms, graph, args.samples):
                results.append(dict(fixture=name, fixture_sha256=digest, atoms=len(atoms),
                                    edges=graph["edge_index"].shape[1], cutoff=float(model.r_max), **record))
                print(name, record["request"], record["boundary"], record["median_s"], flush=True)
            args.output.write_text(json.dumps(dict(metadata=meta, results=results), indent=2)+"\n")


if __name__ == "__main__":
    main()
