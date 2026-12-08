# CPU MACE milestone 2

The existing serial Float64 MACE calculator now supplies energy, forces and
configurational virial on nonperiodic three-dimensional AtomsBase systems.
The supported models are the pinned MACE-OFF23 Small checkpoint and the synthetic
two-layer regression fixture. Periodic systems, stress, threading, GPU execution,
parameter derivatives, and differentiation through forces or virial remain outside
this milestone.

```julia
using PotentialFrameWork.MACE
import AtomsCalculators as AC

calc = load_off23_small("/tmp/pfw-mace-m2/fixture")
workspace = MACEWorkspace()
result = AC.energy_forces_virial(system, calc; workspace)
```

The combined request runs one forward pass through both layers and one reverse
pass through both layers. Energy and virial use eV. Forces use eV/Å and are
returned in original atom order. The property tuple
`(AC.Energy(), AC.Forces(), AC.Virial())` also requests the combined result
through `AC.calculate`. With `reuse_topology=true` the caller guarantees the
same atom identities, cell-list mapping and active edges. Both layers and their
adjoints use the refreshed geometry.

## Reverse storage and accumulation

The reverse sweep keeps the forward atom features and a per-atom first-layer
feature adjoint. It accumulates sender and center-residual contributions from
the second layer before seeding the first readout and reversing the first layer.
Per-pass scratch is reused across sites and edges. Site densities and edge-local
intermediates are recomputed. The energy-only path allocates no reverse scratch
or adjoints.

Both layers accumulate into one sorted force array and one full virial tensor.
The model's edge adjoint is converted from the e3nn direction to PFW's
sender-minus-receiver displacement convention. Each active directed edge
contributes `+g` to the receiver, `-g` to the sender, and `-d * transpose(g)`
to the virial. The force array returned to the caller owns its contents.
The workspace guard covers geometry preparation, both passes and result export.

## Reproduction

Use the [milestone 1 checkpoint and environment setup](CPU-MACE-MILESTONE-1.md).
The source checkpoint retains SHA-256
`165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f`,
verified before deserialization. Generate a separate fixture directory for the new
reference arrays. The existing native checkpoint loader also accepts milestone 1
weight fixtures.

```sh
fixture_dir=/tmp/pfw-mace-m2/fixture
checkpoint=/tmp/pfw-mace/MACE-OFF23_small.model
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/mace/export_off23_small.py \
  "$checkpoint" "$fixture_dir"
OPENBLAS_NUM_THREADS=1 julia --project examples/mace/validate_off23_small.jl "$fixture_dir"
OPENBLAS_NUM_THREADS=1 julia --project test/mace.jl
OPENBLAS_NUM_THREADS=1 julia --threads=4 --project \
  -e 'using Pkg; Pkg.test(; julia_args=["--threads=4"])'
```

For Julia 1.10.14, use the separate project from the milestone 1 setup for
the synthetic and reference commands. Run the full suite with
`Pkg.test("PotentialFrameWork"; julia_args=["--threads=4"])` in that project.

The reference ran in CPU mode with Python 3.13.7, torch-MACE 0.3.14,
PyTorch 2.8.0+rocm6.4, e3nn 0.4.4, ASE 3.26.0 and NumPy 2.3.3. Julia validation
used 1.13.4 and 1.10.14 on an AMD Ryzen 9 9950X with one OpenBLAS thread.
Both full test environments resolved AtomsBase 0.5.3, AtomsCalculators 0.2.3,
StaticArrays 1.9.26, Unitful 1.29.0, KernelAbstractions 0.9.48,
AcceleratedKernels 0.5.15, SpheriCart 0.2.4 and NeighbourLists 0.5.10. The full
suites used four Julia threads. This milestone adds no dependencies.

## Numerical validation

The standalone synthetic tests passed 153 assertions, the reference validator
passed 631 assertions, and the full PFW suite passed 59,380 assertions on each
Julia version. The original milestone 1 fixture also loaded on Julia 1.13.4
and returned zero force and virial for a single isolated hydrogen atom.
Run logs are in `/tmp/pfw-mace-m2` under `synthetic-*.log`, `reference-*.log`,
and `full-final-*.log`.

Each reference geometry has nine atoms and 72 active directed edges. The second
geometry moves ethanol's hydroxyl hydrogen 0.025 Å along x. The exporter
computes forces and virial with torch-MACE and recovers the raw configurational
tensor from the torch edge gradients. It checks the symmetric part of that
tensor against torch-MACE's symmetric-displacement virial. Julia compares all
nine raw tensor entries. The reference checks also cover the original feature
traces, absolute energies and energy differences.

| Geometry | Maximum force parity error (eV/Å) | Maximum virial parity error (eV) |
| --- | ---: | ---: |
| Ethanol | 4.11e-15 | 6.31e-15 |
| Perturbed ethanol | 3.39e-15 | 4.50e-15 |

The componentwise reference limits use absolute and relative tolerances of
`2e-11`. The two Julia versions and the two graph routes gave the same maxima.
Total energies and the change in total energy matched the reference exactly.
Maximum rotation covariance errors across the geometries were `1.01e-14 eV/Å`
for force and `1.60e-14 eV` for virial.

Coordinate finite differences use total energy and check each force component.
Strain differences apply both signs of a normal strain and a symmetric shear.
The expected shear derivative uses both off-diagonal entries of the virial.
Every reference perturbation preserves active edges. The table gives the
largest errors across both geometries and the absolute tolerance at each step.

| Step (Å for forces, dimensionless for strain) | Force error (eV/Å) | Strain derivative error (eV) | Absolute tolerance in respective units |
| ---: | ---: | ---: | ---: |
| 1e-4 | 2.28e-7 | 1.15e-6 | 3e-6 |
| 1e-5 | 3.86e-8 | 3.56e-8 | 2e-7 |
| 1e-6 | 4.08e-7 | 2.57e-7 | 8e-7 |

The synthetic three-atom chain exercises model-local and two-hop geometry
derivatives independently of Python. The isolated leftmost layer-2 readout
has a nonzero derivative with respect to the far atom. Centered differences
check all three components with the four directed edges preserved. Synthetic
finite difference tolerances at the same steps are `2e-7`, `2e-9`, and `2e-9`.
The regular suite also checks AtomsCalculators conformance, repeated and zero
contraction factors, both placements of the radial envelope, force order,
rotation covariance, workspace refresh and output ownership.

## Warmed runtime and allocations

The local measurement uses the base ethanol geometry, 30 measured calls per
case after five warmup calls, Julia 1.13.4, one Julia thread and one OpenBLAS
thread. A prepared workspace is used in each case. The fresh runs rebuild
topology on each call.

| Request | Topology | Median ms | Median allocated bytes |
| --- | --- | ---: | ---: |
| Energy | Fresh | 2.83 | 162,512 |
| Energy, forces, virial | Fresh | 10.32 | 345,136 |
| Energy | Reused | 2.88 | 160,128 |
| Energy, forces, virial | Reused | 10.26 | 342,752 |

The difference in allocated bytes between the combined and energy-only
requests was 182,624 bytes in both modes. Keep the recomputation design for this
milestone. This measurement is for one nine-atom geometry.

To repeat the measurement, start Julia with `OPENBLAS_NUM_THREADS=1` and
`--threads=1` and give the validator the fixture directory as its only argument.
After including the validator, use its `reference_geometry` and `calc`:

```julia
using Statistics: median

function measure(request, sys, calc; reuse_topology)
    workspace = MC.MACEWorkspace()
    request(sys, calc; workspace)
    call() = request(sys, calc; workspace, reuse_topology)
    for _ in 1:5
        call()
    end
    samples = [@timed call() for _ in 1:30]
    (; ms=1e3 * median(s.time for s in samples), bytes=median(s.bytes for s in samples))
end

sys = reference_geometry("ethanol").system
for reuse_topology in (false, true), request in (AC.potential_energy, AC.energy_forces_virial)
    @show request reuse_topology measure(request, sys, calc; reuse_topology)
end
```
