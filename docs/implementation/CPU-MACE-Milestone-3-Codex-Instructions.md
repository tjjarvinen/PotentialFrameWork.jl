# CPU MACE milestone 3 — periodic systems

## Goal and starting point

Enable periodic energy, forces, and configurational virial for the existing serial CPU Float64 two-layer MACE calculator in PotentialFrameWork.jl. Work and run tests in Teemu's local VS Code checkout. The baseline is the MACE forces patch merged as #24 (`d1b8d57`). Confirm the actual local revision, read the repository instructions, and preserve local changes, including the six diamond ext-XYZ inputs under `data/structures`. The inputs are local and may be absent from GitHub. Resolve their filenames from the checkout by inspecting the headers.

Inspect `src/submodules/MACE/calculator.jl`, the shared `NeighbourList` chunk and image code, `test/mace.jl`, and the exporter and validator under `examples/mace/`. Use the existing MACE-OFF23 Small checkpoint and synthetic test model. GPU execution, threading, training, a public stress API, and additional checkpoint formats belong to later milestones.

## Enable periodic evaluation

1. Replace the blanket PBC rejection in `prepare_mace!` with support through the existing `prepare_neighbors` and `prepare_neighbors!` paths. Use the actual AtomsBase cell vectors and PBC flags. Both MACE layers and their pullbacks should keep using the shared image-aware displacement and per-atom feature access. Preserve the edge sign conversion used by the MACE model.
2. Keep every active directed edge, including distinct images of the same atom pair and nonzero-shift self-images. Each image supplies its own displacement, while feature reads, feature adjoints, and force scatter use the underlying atom index. A self-edge's two position contributions cancel on that atom, while its cell derivative can contribute to the virial. Use the existing image-correct displacement in the virial and the existing directed-edge accumulation convention.
3. Leave `reuse_topology=false` as the default. Reuse workspace buffers safely while rebuilding the graph from the current positions, cell vectors, and PBC flags. For this milestone, reject `reuse_topology=true` when the requested system is periodic. Also guard against refreshing a previously periodic graph as a nonperiodic system. Preserve valid nonperiodic reuse. Update the relevant docstrings and test the rejection and recovery with a normal rebuild.
4. Exercise periodic calculations through the existing public AtomsCalculators entry points. Keep standalone and combined requests consistent, preserve original atom order and output ownership, and use eV for energy and virial and eV/Å for forces. Keep the existing nonperiodic coverage.

## Generate the Python reference

- Extend the existing exporter or add a periodic mode alongside it. Use the same hash-verified MACE-OFF23 Small checkpoint and upstream Python MACE in Float64. Build periodic graph inputs with the upstream neighborhood/atomic-data path, including the full cell, per-edge integer lattice shifts, and the corresponding Cartesian shifts. The existing ethanol graph construction uses zero shifts and remains the aperiodic reference.
- Read the supplied ext-XYZ files using the established reader. Confirm the expected atom counts, cells, and PBC flags. Compare forces in file order. The velocity columns are irrelevant to these static properties.
- Export total energy, all force components, and the full configurational virial for all six cells. Keep units, tensor/sign conventions, and reference provenance explicit. Use the upstream virial where available. If a Python path exposes stress instead, expand its tensor representation and apply the verified sign and volume conversion. Confirm the mapping against a strain finite difference. Record the Python MACE version or revision and the checkpoint hash.
- For the 2- and 16-atom cases, export directed edge identities and lattice shifts. Compare edge multisets after normalizing sender/receiver, index base, and shift orientation. Use equivalent coordinate representatives on both sides when comparing integer shifts. Compare image-aware Cartesian displacements as a cross-check. Keep the current local fixture workflow for the external checkpoint and generated data.

## Validation

| Input | Check |
| --- | --- |
| 2 atoms, skew primitive cell, lattice entries 1.785 Å | Expect 42 nonzero-shift self-edges per atom and 84 for the full directed graph at 4.5 Å. Exclude zero-shift self-edges. Check Python parity, near-zero total force, and the strain derivative of the virial. The two individual forces can be nonzero. |
| 16 atoms, skew cell, lattice entries 3.570 Å | Assert that at least one directed pair of distinct atoms appears with multiple lattice shifts. Compare the graph and energy, forces, and virial with Python. |
| 54 atoms, skew cell, lattice entries 5.355 Å | Check Python parity and the virial under symmetric shear. Use a properly rotated copy of both cell and positions to exercise a nonsymmetric cell matrix and check energy invariance and force/virial covariance. |
| 64 atoms, cubic 7.14 Å | Check Python parity, public API agreement, and invariance after shifting one atom by a lattice vector. |
| 216 atoms, cubic 10.71 Å | Check energy, forces, and virial against Python. |
| 512 atoms, cubic 14.28 Å | Check energy, forces, and virial against Python at the largest supplied size. |

Use `AtomsCalculators.Testing.test_energy_forces_virial(sys, calc)` on a small periodic synthetic fixture in the regular Julia suite, independent of Python and external model data. Keep the checkpoint-based checks in the existing local reference validator. Check representative standalone and combined calls. If the calculator exposes mixed periodicity through the shared neighbor list, include a small synthetic case that verifies shifts vanish on open axes.

For the lattice-translation and strain checks, keep the same `MACEWorkspace` and set `reuse_topology=false` on each evaluation. Check agreement with a fresh workspace for a changed periodic geometry. For an independent virial check, deform both Cartesian positions and cell vectors with `I ± h*A` for symmetric `A`. Keep fractional positions fixed and compare the negative central energy derivative with `sum(W .* A)` in PFW's virial convention. This contraction includes both off-diagonal entries under symmetric shear. Choose steps away from edge crossings and verify convergence across step sizes. Use separate tolerances for Float64 reference parity and finite differences.

## Completion

Run the regular Julia suite, the existing nonperiodic MACE reference checks, and the new periodic validator locally. Record reproduction commands, fixture filenames, dependency versions, the verified cell and edge conventions, tolerances, and maximum energy, force-component, and virial-component differences. Report which checks ran and any that remain blocked. Completion requires periodic parity for all six structures, the image and workspace regressions, and passing nonperiodic tests.
