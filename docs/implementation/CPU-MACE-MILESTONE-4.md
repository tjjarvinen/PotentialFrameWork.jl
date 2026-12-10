# CPU MACE milestone 4

Starting checkout `41c181f3801f6ed8e350407199de7dc706bccd15`. The implementation
is in the working tree at that revision. The six diamond ext-XYZ inputs were
preserved. The [HDF5 schema](MACE-HDF5-SCHEMA.md) specifies format version 1.

## Models and provenance

All three checkpoints are serial CPU Float64 single-head `ScaleShiftMACE`
models. The files below were downloaded from the listed upstream tags and
hashed before deserialization. The inputs have Float64 parameters, 89 species in
the same checkpoint order, a 6 Å cutoff and ten Bessel functions. The embedded
features and updated scalar blocks have 128 channels. Both Medium models
also propagate 128 vector channels across the first layer. The older OFF23
Small regression has a separate local fixture and 10 species.

| ID | Upstream file | SHA-256 |
| --- | --- | --- |
| `mace-mp-0-small` | [2023-12-10-mace-128-L0_energy_epoch-249.model](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-10-mace-128-L0_energy_epoch-249.model) | `2ddb079cee0e131eaaf6912ba581b394551ead283e95c99cfe78c605d10b5736` |
| `mace-mp-0-medium` | [2023-12-03-mace-128-L1_epoch-199.model](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0/2023-12-03-mace-128-L1_epoch-199.model) | `01bfe22100139f424713cf921144e5509cbe353d67aa9fa1be9c6e1e0ed35845` |
| `mace-mp-0b3-medium` | [mace-mp-0b3-medium.model](https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0b3/mace-mp-0b3-medium.model) | `2f2be696351ac9e94fbe01cdfb6f017679acdbd2db7645209ef55fec9826b012` |

Both original MP-0 checkpoints use two `RealAgnosticResidualInteractionBlock`
blocks with constant neighbor normalization. MP-0b3 uses
`RealAgnosticDensityInteractionBlock` then
`RealAgnosticDensityResidualInteractionBlock` with learned density
normalization. In the pinned Python implementation, the MP-0b3 Agnesi
transform feeds the Bessel basis, the physical distance feeds the radial
cutoff, and covalent-radius ZBL repulsion enters before the learned energy scale.
The three archives include the original MIT license with the MACE-MP copyright
notice. The license at both checkpoint tags has SHA-256
`31ea0ccf7bc19797081bff51c7eff3a3927c8cb6c1d7a726dec3d157b436da1c`.
[Model catalogue](https://github.com/ACEsuit/mace-foundations)

## Reproduction

Use the CPU path of Python 3.13.7 with `mace-torch==0.3.14`,
`torch==2.8.0+rocm6.4`, `e3nn==0.4.4`, `h5py==3.14.0`,
`ase==3.26.0`, `matscipy==1.1.1` and `numpy==1.26.4`. Exporter
version 1.0.0 records the model digest, original dtype and tool versions in each
file. The following commands show Small. Substitute the corresponding ID, Torch
checkpoint, and MIT license tag for the other models.

```sh
run_dir=/tmp/pfw-m4
model_id=mace-mp-0-small
tag=mace_mp_0
filename=2023-12-10-mace-128-L0_energy_epoch-249.model
mkdir -p "$run_dir"
curl -fL "https://github.com/ACEsuit/mace-foundations/releases/download/$tag/$filename" -o "$run_dir/$filename"
curl -fL "https://raw.githubusercontent.com/ACEsuit/mace-foundations/$tag/LICENSE" -o "$run_dir/LICENSE-$tag"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python examples/mace/export_foundation.py "$model_id" "$run_dir/$filename" "$run_dir/$model_id.h5"
python examples/mace/reference_foundation.py "$model_id" "$run_dir/$filename" data/structures "$run_dir/$model_id-ref.h5" --samples 3
julia --project -e 'using Pkg; Pkg.instantiate()'
julia --threads=1 --project examples/mace/validate_foundation.jl "$run_dir/$model_id.h5" "$run_dir/$model_id-ref.h5" 3
bash examples/mace/package_foundation.sh "$model_id" "$run_dir/$model_id.h5" "$run_dir/LICENSE-$tag" "$run_dir/release"
julia --threads=4 --project -e 'using Pkg; Pkg.test(; julia_args=["--threads=4"])'
```

Omit the sample arguments for parity only. Run the OFF23 ethanol and diamond
validators using the [milestone 3 commands](CPU-MACE-MILESTONE-3.md).

```julia
using PotentialFrameWork.MACE
import AtomsCalculators as AC

calc = load_model("/path/to/model.h5")
result = AC.energy_forces_virial(system, calc; workspace=MACEWorkspace(), reuse_topology=false)
# Named loading uses the selected lazy artifact.
calc = foundation_model("mace-mp-0-small")
```

## Verification method

The validators compare total and interaction energies, every force component in
file atom order, and all nine components of the configurational virial. The
Python reference uses edge gradients to recover the full tensor and compares
its symmetric part with the upstream virial. Both graphs use active directed
images. The checks compare exact multisets and signed image shifts and use
3e-14 Å displacement tolerance. The 2-atom cell covers nonzero-shift
self-images and the 16-atom cell covers multiple images of distinct-atom pairs.
All periodic Julia runs rebuild topology. The mixed fixture perturbs a skew
16-atom cell with C, Si, O, Mg and H in fixed order. The compressed, sheared
MP-0b3 fixture additionally checks the transform and per-atom repulsion
against upstream. Both implementations check force and strain finite
differences with a centered 2e-6 step on interaction energy.
The comparison also checks that the finite difference leaves graph connectivity
unchanged. Separate and combined property calls agree on the mixed fixtures.

The absolute tolerances are `2e-8 eV` for total energy and `3e-9` for
interaction energy, forces and virial, with `2e-11` relative tolerance on the
last three checks. Finite differences use `3e-6 eV` plus `2e-7` relative.
The unequal-axis `2 × 3 × 4` fixture is written with h5py and read by the
same Julia axis-mapping routine as the models.

### Observed parity

The table gives maximum absolute differences over all validated cases on
Julia 1.10.14 and 1.13.4. The Python-generated axis and checkpoint identity
checks are separate from the per-structure counts.

| Checkpoint | Per-structure checks per Julia version | Total energy (eV) | Interaction (eV) | Force (eV/Å) | Virial (eV) |
| --- | ---: | ---: | ---: | ---: | ---: |
| MP-0 Small | 52 | 1.59e-11 | 3.41e-13 | 7.11e-14 | 6.37e-12 |
| MP-0 Medium | 52 | 1.64e-11 | 2.84e-14 | 8.53e-14 | 2.06e-11 |
| MP-0b3 Medium | 71 | 5.46e-12 | 9.09e-13 | 8.33e-13 | 1.03e-11 |

All directed image multisets matched exactly and the largest displacement
difference was zero. In the MP-0b3 compressed case, unscaled per-atom ZBL
repulsion differed by at most `1.78e-15 eV`, and the Agnesi transform by
`1.11e-16`. Upstream unscaled ZBL repulsion summed to `0.330 eV` in the
mixed fixture and `17.622 eV` in the compressed one. Julia's largest finite-difference errors across the models were
`1.22e-8 eV` for the position direction and `1.71e-7 eV` for strain.
Python's corresponding errors were `6.13e-8 eV` and `8.55e-8 eV`.


The network-independent MACE tests passed 243 assertions on each Julia
version, including the AtomsCalculators interface cases and malformed HDF5
checks. The local OFF23 Small validators passed 631 ethanol and 142 periodic
assertions on each version. Their maximum ethanol force and virial component
errors were `4.11e-15 eV/Å` and `6.32e-15 eV`, respectively. The periodic
reference errors remained within the milestone 3 tolerances. The full
package suite passed 59,470 assertions on each of Julia 1.10.14 and 1.13.4
with four Julia threads. Both test environments used HDF5.jl 0.17.5,
KernelAbstractions 0.9.48 and AcceleratedKernels 0.5.15. Logs are available
under `/tmp/pfw-m4`, including `full110.log`, `full113.log`,
`artifacts-all.log` and the model-specific parity and benchmark logs.

## Published release

The archives in `/tmp/pfw-m4/release` contain `model.h5` and `LICENSE`
at the archive root. The packaging script fixes tar ownership, mode and
timestamp and removes the gzip filename and timestamp. The staged archives
were reproduced with GNU tar 1.35 and gzip 1.14.

| Archive | SHA-256 | Extracted Git tree SHA-1 |
| --- | --- | --- |
| `mace-mp-0-small.tar.gz` | `b79f25ddbea7fa0d88021d23180d07845a72bdcdd8de9c9f719f95bc47b9f959` | `907345f47a24ee5acc629da4d52799a0eadd803c` |
| `mace-mp-0-medium.tar.gz` | `f4b51e9db7889a1e2579db902036a1581b8b76a06cae4d477013e310f590bff8` | `88e93e5d79777d041940ea224e2a942cf0c2a367` |
| `mace-mp-0b3-medium.tar.gz` | `b55d5deddffcc63b35a49c95a932596a058d632c944f3529e9d57c955c05b223` | `9c8f788db8cc5baadc7766debf4aefcbe6e99aec` |

The three archives are published in the [MACE-foundations GitHub release](https://github.com/tjjarvinen/PotentialFrameWork.jl/releases/tag/MACE-foundations).
`Artifacts.toml` pins the lazy downloads to the archive and tree hashes above.
Re-exporting and repackaging reproduced all three HDF5 files and tarballs
byte for byte. Use a new release or asset name if an archive changes.

Public download checks on 10 December 2026 used Julia 1.13.4 and a fresh
model cache. Instantiation and import left the cache empty. Each named call
downloaded only its selected archive from GitHub with the Julia package
server disabled. All three passed archive SHA-256 and extracted Git tree
checks. Each extracted model and MIT license matched its original local
file byte for byte. Energy, forces and virial matched exactly between the
named and local calculators. All three cached loads passed again offline on
Julia 1.10.14 and 1.13.4. The logs are in `/tmp/pfw-m4/public-check.R6QVDl`.

The manual check below compares the named calculator with the local model on
a mixed structure and verifies the installed tree and layout. Use a fresh
first depot with the populated dependency depot after it. For the offline
check, repeat with the same depots in an offline environment.

```sh
depots="$(mktemp -d):${JULIA_DEPOT_PATH:-$HOME/.julia}"
JULIA_DEPOT_PATH="$depots" julia --project -e 'using Pkg; Pkg.instantiate(); using PotentialFrameWork.MACE'
JULIA_DEPOT_PATH="$depots" JULIA_PKG_SERVER="" julia --project examples/mace/check_foundation_artifacts.jl "$model_id" "$run_dir/$model_id.h5" first
JULIA_DEPOT_PATH="$depots" JULIA_PKG_SERVER="" julia --project examples/mace/check_foundation_artifacts.jl "$model_id" "$run_dir/$model_id.h5" cached
```

## CPU baseline

Measured on an AMD Ryzen 9 9950X (16 cores, 32 logical CPUs) with one Julia
thread, one OpenBLAS thread and one PyTorch intra-op and inter-op thread.
The Julia benchmark uses 1.13.4, HDF5.jl 0.17.5, HDF5_jll 2.3.0+0,
AtomsBase 0.5.3, AtomsCalculators 0.2.3, SIMD 3.8.2, StaticArrays 1.9.25,
KernelAbstractions 0.10.8, AcceleratedKernels 0.5.13 and OpenBLAS 0.3.30.
The Python versions are listed above. Both runs use the same verified
weights, the same periodic structures and Float64 calculations.

Values in each cell are median seconds for end-to-end / prepared-graph
evaluation after one warm-up, with three timed repetitions. The Julia
end-to-end call uses the public AtomsCalculators entry point with a warmed
workspace and fresh geometry. Python constructs its upstream AtomicData
graph from ASE on each end-to-end call and invokes the original checkpoint
forward directly on each repetition. This permits matching property requests
because the upstream ASE calculator wrapper evaluates forces for energy requests.
The prepared timings reuse graph connectivity and geometry, recompute both
MACE layers, and request the same derivatives. These are local wall-clock
baselines, measured without CPU affinity while other validation jobs ran.

| Checkpoint | Atoms | Directed edges | PFW energy | Python energy | PFW energy + forces + virial | Python energy + forces + virial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MP-0 Small | 64 | 10,010 | 0.093 / 0.095 | 0.219 / 0.213 | 0.367 / 0.365 | 0.618 / 0.595 |
| MP-0 Small | 216 | 33,892 | 0.310 / 0.307 | 0.869 / 0.853 | 1.359 / 1.242 | 2.863 / 2.555 |
| MP-0 Small | 512 | 80,120 | 0.752 / 0.746 | 2.196 / 2.155 | 2.957 / 2.995 | 6.538 / 6.680 |
| MP-0 Medium | 64 | 10,010 | 0.239 / 0.243 | 0.704 / 0.687 | 0.905 / 0.903 | 2.122 / 2.187 |
| MP-0 Medium | 216 | 33,892 | 0.822 / 0.831 | 2.513 / 2.601 | 3.056 / 3.081 | 7.649 / 7.819 |
| MP-0 Medium | 512 | 80,120 | 1.969 / 1.948 | 5.905 / 6.030 | 7.661 / 7.270 | 19.848 / 19.579 |
| MP-0b3 Medium | 64 | 10,010 | 0.202 / 0.200 | 0.570 / 0.589 | 0.785 / 0.787 | 1.767 / 1.705 |
| MP-0b3 Medium | 216 | 33,892 | 0.699 / 0.690 | 2.348 / 2.372 | 2.705 / 2.695 | 8.225 / 7.902 |
| MP-0b3 Medium | 512 | 80,120 | 1.630 / 1.643 | 5.904 / 5.916 | 6.504 / 6.585 | 17.352 / 16.787 |

Model loading and calculator construction are measured separately from
evaluation. Julia reports a second HDF5 load after specializing the loader.
Python reports checkpoint verification, deserialization and CPU model
construction after imports. Conversion runs separately before measurement.
The allocation column counts Julia allocations for the warmed 512-atom
combined end-to-end request, including graph rebuilding and outputs.

| Checkpoint | PFW load and construct (s) | Python load and construct (s) | PFW combined allocation (bytes) |
| --- | ---: | ---: | ---: |
| MP-0 Small | 0.073 | 0.056 | 4,171,456 |
| MP-0 Medium | 0.087 | 0.068 | 7,517,664 |
| MP-0b3 Medium | 0.082 | 0.105 | 7,396,784 |
