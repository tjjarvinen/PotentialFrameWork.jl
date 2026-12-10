"""Generate local periodic parity fixtures and optionally benchmark upstream MACE."""
import argparse
from pathlib import Path
import statistics
import time

from ase.io import read
import h5py
import numpy as np
import torch

from export_foundation import load_checkpoint, CHECKPOINTS
from export_off23_small import DIAMOND_CELLS, image_edges, periodic_graph
from mace.modules.utils import get_edge_vectors_and_lengths


def structures(directory):
    for name, count, _, _ in DIAMOND_CELLS:
        yield f"diamond_{count}", read(directory / name, format="extxyz")
    mixed = read(directory / "diamond-noncubic2.xyz", format="extxyz")
    mixed.numbers[1:5] = [14, 8, 12, 1]
    mixed.positions[1] += [0.147, -0.084, 0.058]
    mixed.positions[3] += [-0.109, 0.078, 0.027]
    yield "mixed", mixed
    mixed = mixed.copy()
    mixed.set_cell(mixed.cell.array @ np.array([[.66, .05, 0.], [.05, .69, .02], [0., .02, .72]]),
                   scale_atoms=True)
    yield "compressed", mixed


def reference(model, atoms, group, name):
    graph = periodic_graph(model, atoms)
    edges = image_edges(graph)
    vectors, lengths = get_edge_vectors_and_lengths(graph["positions"], graph["edge_index"], graph["shifts"])
    out = model(graph.copy(), compute_force=True, compute_virials=True, compute_edge_forces=True)
    virial = -vectors.T @ out["edge_forces"]
    torch.testing.assert_close((virial + virial.T) / 2, out["virials"][0], atol=2e-10, rtol=2e-11)
    arrays = dict(positions=atoms.positions, species=atoms.numbers, cell=atoms.cell.array, pbc=atoms.pbc,
                  edges=edges, vectors=vectors, energy=out["energy"], interaction=out["interaction_energy"],
                  forces=out["forces"], virial=virial)
    if name in ("mixed", "compressed") and hasattr(model, "pair_repulsion_fn"):
        args = graph["node_attrs"], graph["edge_index"], model.atomic_numbers
        arrays["repulsion"] = model.pair_repulsion_fn(lengths, *args)
        arrays["transform"] = model.radial_embedding.distance_transform(lengths, *args).flatten()
    if name in ("mixed", "compressed"):
        directions = np.array([[0.7, -0.2, 0.3], [0, -0.2, 0.4]])
        strain = np.array([[.30,.10,0.], [.10,-.27,.05], [0.,.05,.21]])
        seeds = [("FD_position", directions, -(out["forces"][:2].detach().numpy()*directions).sum()),
                 ("FD_strain", strain, -(virial.detach().numpy()*strain).sum())]
        for kind, delta, expected in seeds:
            h = 2e-6
            energies = []
            for sign in (1, -1):
                moved = atoms.copy()
                if kind == "FD_position":
                    moved.positions[:2] += sign*h*delta
                else:
                    moved.set_cell(moved.cell.array @ (np.eye(3) + sign*h*delta), scale_atoms=True)
                probe = periodic_graph(model, moved)
                assert sorted(map(tuple, image_edges(probe).tolist())) == sorted(map(tuple, edges.tolist()))
                with torch.no_grad():
                    energies.append(model(probe, compute_force=False)["interaction_energy"].item())
            fd = (energies[0] - energies[1])/(2*h)
            np.testing.assert_allclose(fd, expected, atol=3e-6, rtol=2e-7)
            arrays[kind] = delta
            print(f"{name} {kind} Python error {abs(fd-expected):.3g}", flush=True)
    for key, value in arrays.items():
        group.create_dataset(key, data=value.detach().numpy() if isinstance(value, torch.Tensor) else value)
    print(f"{name}: {len(atoms)} atoms, {len(edges)} edges", flush=True)
    return graph


def benchmark(model, atoms, graph, samples, name):
    for combined in (False, True):
        for prepared in (False, True):
            def evaluate():
                data = graph.copy() if prepared else periodic_graph(model, atoms)
                with torch.set_grad_enabled(combined):
                    return model(data, compute_force=combined, compute_virials=combined)

            evaluate()
            timings = []
            for _ in range(samples):
                start = time.perf_counter()
                evaluate()
                timings.append(time.perf_counter() - start)
            print(f"{name} {combined=} {prepared=} samples={samples} median_s={statistics.median(timings):.6g}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", choices=CHECKPOINTS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("structures", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=0, help="timed repetitions per benchmark case")
    args = parser.parse_args()
    start = time.perf_counter()
    model, _ = load_checkpoint(args.model_id, args.checkpoint)
    print(f"load_validate_and_construct_s={time.perf_counter()-start:.6g}", flush=True)
    with h5py.File(args.output, "w") as fixture:
        probe = fixture.create_dataset("axis_probe", data=np.fromfunction(
            lambda i, j, k: 100*(i+1) + 10*(j+1) + (k+1), (2, 3, 4), dtype=float))
        probe.attrs["axes"] = "i,j,k"
        fixture.attrs["checkpoint_sha256"] = CHECKPOINTS[args.model_id][1]
        for name, atoms in structures(args.structures):
            if name == "compressed" and args.model_id != "mace-mp-0b3-medium":
                continue
            graph = reference(model, atoms, fixture.create_group(name), name)
            if args.samples and len(atoms) in (64, 216, 512):
                benchmark(model, atoms, graph, args.samples, name)


if __name__ == "__main__":
    main()
