"""Measure the FP64 Symmetrix ASE energy/force/stress call against Torch-MACE."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform

from ase.stress import voigt_6_to_full_3x3_stress
import h5py
import numpy as np
import symmetrix
from symmetrix import Symmetrix

from torch_baseline import SUITE, atoms_from_file, samples, sha

PROPERTIES = ["energy", "forces", "stress"]


def check_parity(calc, atoms, ref, digest):
    assert digest == ref.attrs["fixture_sha256"]
    np.testing.assert_array_equal(atoms.positions, ref["positions"][()])
    np.testing.assert_array_equal(atoms.cell.array, ref["cell"][()])
    np.testing.assert_array_equal(atoms.numbers, ref["species"][()])
    np.testing.assert_array_equal(atoms.pbc, ref["pbc"][()])
    assert not calc._can_use_native_geometry(PROPERTIES), "expected the pinned zero-skin host graph route"
    _, _, _, sender, _, vectors, _, receiver = calc._mace_inputs(atoms)
    cartesian_shift = vectors - (atoms.positions[sender] - atoms.positions[receiver])
    shifts = np.linalg.solve(atoms.cell.array.T, cartesian_shift.T).T
    np.testing.assert_allclose(shifts, np.rint(shifts), atol=1e-12, rtol=0)
    actual_edges = np.column_stack((sender, receiver, -np.rint(shifts).astype(int)))
    expected_edges = ref["edges"][()]
    assert sorted(map(tuple, actual_edges)) == sorted(map(tuple, expected_edges)), "directed image graph differs"
    ref_virial = ref["virial"][()]
    converted = -atoms.get_volume()*voigt_6_to_full_3x3_stress(calc.results["stress"])
    # The export folds the learned per-atom shift into its atomic energies.
    # Subtract the upstream checkpoint's unshifted atomic reference sum.
    reference_energy = ref["energy"][0] - ref["interaction"][0]
    energy = calc.results["energy"]
    actual = (energy, energy-reference_energy, calc.results["forces"], converted)
    expected = (ref["energy"][0], ref["interaction"][0], ref["forces"][()], (ref_virial+ref_virial.T)/2)
    tolerances = ((2e-8,0), (3e-9,2e-11), (3e-9,2e-11), (3e-9,2e-11))
    passed = all(np.allclose(a,b,atol=atol,rtol=rtol)
                 for a,b,(atol,rtol) in zip(actual,expected,tolerances))
    errors = dict(zip(("energy_error_eV","interaction_error_eV","force_error_eV_A","virial_error_eV"),
                      (float(np.max(np.abs(a-b))) for a,b in zip(actual,expected))))
    return dict(edges=len(actual_edges), image_graph_equal=True, numerical_parity=passed, **errors)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--parity-only", action="store_true")
    parser.add_argument("--route", choices=("direct","reference"), default="direct")
    parser.add_argument("--cases", nargs="+", default=SUITE["symmetrix"]["cases"])
    args = parser.parse_args()
    assert args.samples >= 1 and len(os.sched_getaffinity(0)) == 1
    assert os.environ.get("SYMMETRIX_BACKEND") == "cpu"
    calc = Symmetrix(str(args.model), dtype="float64", neighbor_skin=0.0, streamed_edges=args.route)
    meta = dict(backend="Symmetrix", packages={name:version(name) for name in ("symmetrix-xl","ase","matscipy")},
                python=platform.python_version(), compute_dtype="float64",
                cpu_affinity=list(os.sched_getaffinity(0)),
                thread_env={k:os.environ.get(k, "") for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
                exported_model_sha256=sha(args.model), model_id="mace-mp-0-medium",
                build=json.loads(Path(symmetrix.__file__).with_name("_backend_cpu.json").read_text()),
                execution_profile=calc.execution_profile,
                streamed_edges_mode=str(calc.evaluator.streamed_edges_mode),
                topology="host rebuild every call, neighbor_skin=0.0",
                export_format="universal compact",
                num_spline_points=json.loads(args.model.read_text())["compact_radial"]["num_spline_points"])
    results = []
    with h5py.File(args.reference) as file:
        meta["checkpoint_sha256"] = file.attrs["checkpoint_sha256"]
        for name in args.cases:
            atoms, digest = atoms_from_file(SUITE["fixtures"][name])
            def run():
                calc.calculate(atoms, PROPERTIES)
                return -atoms.get_volume()*voigt_6_to_full_3x3_stress(calc.results["stress"])

            run()
            errors = check_parity(calc, atoms, file[name], digest)
            row = dict(fixture=name, fixture_sha256=digest, atoms=len(atoms), cutoff=calc.cutoff,
                       request="EFV_from_stress", boundary="end_to_end", **errors)
            if errors["numerical_parity"] and not args.parity_only:
                row.update(samples(run,args.samples))
            results.append(row)
            args.output.write_text(json.dumps(dict(metadata=meta,results=results),indent=2)+"\n")
            print(name, errors, row.get("median_s"), flush=True)


if __name__ == "__main__":
    main()
