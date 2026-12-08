# CPU MACE milestone 3

The serial Float64 two-layer MACE calculator evaluates energy, forces and
configurational virial on periodic, mixed-boundary and isolated 3D AtomsBase
systems through the existing AtomsCalculators entry points. The implementation
started from local revision `d1b8d570556c5b4fd67997f7672abc4a4c25c175`.

The default evaluation rebuilds the directed graph from the current positions,
cell and periodicity using caller-owned workspace buffers. A topology refresh
with `reuse_topology=true` requires both a nonperiodic input and a prepared
nonperiodic graph. Force outputs own their data in original atom order. The
reverse passes accumulate into one sorted force array. Self-image edges use
the feature and feature adjoint of the underlying atom. Their position
derivatives cancel and their image displacements enter the virial.

## Reproduction

Use the [milestone 1 checkpoint and environment setup](CPU-MACE-MILESTONE-1.md).
The exporter verifies SHA-256
`165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f`
before loading the official MACE-OFF23 Small checkpoint. The six local inputs
are under `data/structures`. The checkpoint and generated arrays live in a
local fixture directory.

```sh
checkpoint=/tmp/pfw-off23-small.model
fixture_dir=/tmp/pfw-m3/fixture-final
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/mace/export_off23_small.py \
  "$checkpoint" "$fixture_dir" --periodic-structures data/structures
OPENBLAS_NUM_THREADS=1 julia --project examples/mace/validate_off23_small.jl "$fixture_dir"
OPENBLAS_NUM_THREADS=1 julia --project examples/mace/validate_off23_small_periodic.jl "$fixture_dir"
OPENBLAS_NUM_THREADS=1 julia --project test/mace.jl
OPENBLAS_NUM_THREADS=1 julia --threads=4 --project \
  -e 'using Pkg; Pkg.test(; julia_args=["--threads=4"])'
```

For Julia 1.10.14, use the separate project from the milestone 1 setup for
the validators and synthetic suite. Run the full suite in that project with
`Pkg.test("PotentialFrameWork"; julia_args=["--threads=4"])`.

The reference used Python 3.13.7, torch-MACE 0.3.14, PyTorch 2.8.0+rocm6.4 in
CPU mode, e3nn 0.4.4, ASE 3.26.0, matscipy 1.1.1 and NumPy 1.26.4. Julia checks
used Julia 1.13.4 and 1.10.14 on an AMD Ryzen 9 9950X with one OpenBLAS thread.
The local Python command used `~/.local/bin/python3.13` with
`PYTHONPATH=/mnt/work/mace-test/.venv/lib/python3.13/site-packages`.
The full test environments resolved AtomsBase 0.5.3, AtomsCalculators 0.2.3,
StaticArrays 1.9.26, Unitful 1.29.0, KernelAbstractions 0.9.48,
AcceleratedKernels 0.5.15, NeighbourLists 0.5.10 and SpheriCart 0.2.4.
The Julia 1.13.4 standalone validators used StaticArrays 1.9.25,
KernelAbstractions 0.10.8 and AcceleratedKernels 0.5.13. The Julia 1.10.14
standalone environment differs from its test environment in
KernelAbstractions 0.10.9. All four environments use SIMD 3.8.2.

## Cell, image and virial conventions

ASE reads the ext-XYZ positions in file order. All six cells are periodic on
all three lattice axes and contain only carbon. The skew cells have zeros on
the diagonal and the listed values off the diagonal. The cubic cells have the
listed values on the diagonal. Velocity columns play no role in the reference.
The fixture stores Cartesian coordinates in Å and cell vectors as columns.

Python uses `mace.data.AtomicData.from_config`. It supplies cell vectors as rows
and constructs each directed edge from zero-based sender and receiver indices,
an integer shift on the receiver, and its Cartesian image offset. PFW stores
the sender image relative to the receiver and uses one-based underlying atom
indices. The validator negates the PFW image shifts and displacements before
comparing sorted edge multisets against the Python reference with the original
file coordinates on both sides. The 2-atom cell contains 42 nonzero-shift
self-edges per atom, 84 self-edges out of 148 directed edges. The 16-atom cell
contains multiple images of distinct-atom pairs.

PFW uses the sum of `-d * g'` over the directed edges and both layers, where
`d` is the image-aware displacement and `g` its energy gradient. The exporter
checks the symmetric part of the full tensor reconstructed from torch-MACE
edge gradients against upstream's symmetric configurational virial. Centered
energy differences apply `I ± h*A` to both coordinates and the cell, with
fractional positions fixed. The negative derivative is compared with
`sum(W .* A)`, including both off-diagonal entries under symmetric shear.
The 54-atom case uses xz shear because an xy shear at the largest step changes
the active graph. Both Python and Julia check the directed edges at every
perturbation. The steps are `1e-4`, `3e-5` and `1e-5`, with absolute
tolerances `6e-4`, `5e-5` and `2e-5` eV, respectively.

The 54-atom rotation test rotates positions and cell together and checks
energy invariance and force and virial covariance. The 64-atom case checks
public API agreement and lattice-translation invariance, including agreement
between a rebuilt workspace and a fresh workspace. The regular synthetic suite
checks AtomsCalculators conformance, open-axis shifts, positional derivatives,
workspace rejection and recovery, and output ownership.

## Reference tolerances

The force checks use absolute and relative tolerances of `2e-11`, and the
virial checks use `2e-10 eV` absolute and `2e-11` relative. The total energy
tolerance is `2e-10 eV` plus the difference between sequential and Julia
`sum` accumulation of the checkpoint atomic reference energies. Torch-MACE
accumulates those energies sequentially into a graph scalar. This accounts
for most of the total energy difference at the largest sizes. The validator
also checks the interaction energy with a fixed absolute tolerance of
`2e-10 eV`.

## Reference results

The periodic validator passed 142 assertions and the existing ethanol
validator passed 631 assertions on each Julia version. The table gives maximum
errors across both versions. Force and virial errors were identical on both.
Exporting without the periodic option produced the same 115 model and ethanol
binary arrays as the periodic fixture.
The standalone synthetic tests passed 236 assertions on each Julia version,
including 83 for periodic workspace and mixed-boundary behavior.
The full package suite passed 59,463 assertions on each Julia version with
four Julia threads.

| Structure | Atoms | Lattice entry (Å) | Directed edges | Total energy error (eV) | Max. force error (eV/Å) | Max. virial error (eV) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `diamond-noncubic1.xyz` | 2 | 1.785 | 148 | 0 | 5.40e-13 | 1.32e-12 |
| `diamond-noncubic2.xyz` | 16 | 3.570 | 1,066 | 7.28e-12 | 1.24e-13 | 3.45e-13 |
| `diamond-noncubic3.xyz` | 54 | 5.355 | 3,664 | 3.64e-11 | 2.82e-13 | 9.08e-13 |
| `diamond2.xyz` | 64 | 7.14 | 4,336 | 4.37e-11 | 3.20e-13 | 7.53e-13 |
| `diamond3.xyz` | 216 | 10.71 | 14,652 | 1.02e-9 | 1.41e-12 | 7.99e-12 |
| `diamond4.xyz` | 512 | 14.28 | 34,418 | 5.12e-9 | 4.04e-12 | 5.50e-11 |

The largest interaction energy difference was `2.46e-11 eV`. Both image
multisets matched exactly, with zero displacement differences in Å. In Julia,
the strain derivative error decreased from `2.76e-4` to `2.73e-6 eV` for the
2-atom normal strain and from `1.12e-5` to `1.84e-7 eV` for the 54-atom
symmetric shear. Python errors decreased from `2.76e-4` to `2.77e-6 eV`
and from `1.12e-5` to `1.84e-7 eV`, respectively.

Log files are under `/tmp/pfw-m3`, including `export-final.log`,
`periodic-{113,110}.log`, `ethanol-{113,110}.log` and `full-{113,110}.log`.

## Warmed allocations

On Julia 1.13.4 with one Julia and one OpenBLAS thread, a warmed
`@allocated request(sys, calc; workspace, reuse_topology=false)` call used
486,992 bytes for energy and 681,984 bytes for energy, forces and virial at
64 atoms. At 512 atoms the same requests allocated 2,303,296 and 3,202,256
bytes, respectively. These measurements include graph rebuild, model scratch
and output allocation. The workspace was warmed by one call of each measured
request on the same system.
