# CPU MACE baseline

This suite uses nine stored, fully periodic FP64 structures. The
[case list](suite.toml) fixes filenames, atom counts and compositions. ASE
and ExtXYZ read the same files independently. Validation compares the file
digest, exact coordinates, cell, PBC and input atom order. It also checks
the directed graph with integer periodic shifts and all force and
configurational virial components. Total-energy tolerance is `2e-8 eV`.
Interaction energy, force and virial use `3e-9` absolute and `2e-11`
relative tolerances in Å/eV units. The force and strain derivative
regressions for ethanol and periodic diamond remain separate from timings.

The [measured baseline](results/2026-12-10-9950x/baseline.md) and
[machine-readable samples](results/2026-12-10-9950x/baseline.json) cover the
Ryzen 9 9950X run.

This run started at `01affda4a97f6e6eda61cfce02caa6ae38af788a`. The two
water snapshots and the benchmarking instructions were already untracked.
There were no tracked edits. The benchmark implementation uses the same
calculator and released model weights as that revision.

## Run locally

The benchmark uses a separate Julia project so the fixture tooling stays
outside the core package. The recorded run used Julia 1.13.5, AtomsBuilder
0.2.3, AtomsSystems 0.1.2 and ExtXYZ 0.4.4. The Python environment matches
the [foundation checkpoint reference](../../docs/implementation/CPU-MACE-MILESTONE-4.md).
Set `PYTHON_EXE` to that environment's interpreter and `PYTHONPATH` if needed.

```sh
run_dir=/tmp/pfw-mace-baseline
bench_project="$run_dir/julia-env"
mkdir -p "$bench_project" "$run_dir/models"
julia --project="$bench_project" -e '
using Pkg
Pkg.develop(path=pwd())
Pkg.add([PackageSpec(name="AtomsBuilder",version="0.2.3"),
         PackageSpec(name="AtomsSystems",version="0.1.2"),
         PackageSpec(name="ExtXYZ",version="0.4.4"),
         map(n -> PackageSpec(name=n), ["AtomsBase","AtomsCalculators","HDF5","StaticArrays","Unitful"])...])
'
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
core=10
profile_core=2
python - "$run_dir/run.json" "$core" "$profile_core" <<'PYMETA'
import json, platform, subprocess, sys
from pathlib import Path
path, core, profiles = sys.argv[1:]
def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()
data = dict(starting_revision=git("rev-parse","HEAD"),
            starting_worktree=git("status","--short").splitlines(),
            host=platform.platform(),
            cpu_description=subprocess.check_output(["lscpu"],text=True),
            timing_cpu_affinity=[int(core)], profiling_cpu_affinity=[int(profiles)],
            torch_ase_subset_cpu_affinity=[int(profiles)])
Path(path).write_text(json.dumps(data,indent=2)+"\n")
PYMETA
```

Put the original Torch checkpoints and the corresponding released HDF5 models
in the model directory as `small.model`, `medium.model`, `0b3.model` and
`small.h5`, `medium.h5`, `0b3.h5`. Use the original release URLs and
fingerprints in the milestone report. The HDF5 model is `model.h5` inside
each PFW archive. The reference runner verifies the Torch checkpoint SHA-256
before loading. The PFW runner compares the source checkpoint fingerprint
against the reference file and records its converted file hash.

```sh
bash benchmark/cpu_mace/run_static.sh "$core" "$bench_project" "$run_dir/models" "$run_dir"
cc -O2 -Wall -Wextra -shared -fPIC benchmark/cpu_mace/perf_counters.c -o "$run_dir/perf_counters.so"
export PFW_MACE_COUNTERS="$run_dir/perf_counters.so"
for entry in 'mace-mp-0-small small' 'mace-mp-0-medium medium'; do
    read -r id name <<< "$entry"
    taskset -c "$profile_core" julia --threads=1 --project="$bench_project" \
      benchmark/cpu_mace/pfw_baseline.jl profile "$id" "$run_dir/models/$name.h5" \
      "$run_dir/ref-$name.h5" "$run_dir/profile-$name.toml" 5
    taskset -c "$profile_core" julia --threads=1 --project="$bench_project" \
      benchmark/cpu_mace/pfw_baseline.jl graph "$id" "$run_dir/models/$name.h5" \
      "$run_dir/ref-$name.h5" "$run_dir/graph-$name.toml" 25
done
taskset -c "$profile_core" "${PYTHON_EXE:-python}" -B benchmark/cpu_mace/torch_baseline.py \
  ase mace-mp-0-medium "$run_dir/models/medium.model" "$run_dir/torch-ase-medium.json" \
  --reference "$run_dir/ref-medium.h5" --cases diamond64 water0000 cu_compressed
```

The static runner validates a model's cases before timing them. Use
`BASELINE_PHASE=reference`, `parity`, or `timing` to run a phase separately.
Use `SAMPLES` to control the number of measured calls. After running the
matched subset below, combine results with
`python benchmark/cpu_mace/summarize.py "$run_dir" OUTPUT_DIRECTORY`.

The PFW timings reuse the workspace and rebuild graph connectivity on each
public call. Torch's request-specific end-to-end route builds its standard
graph from ASE and calls the upstream Torch model with the requested
derivatives. The stock ASE wrapper always performs the energy, force and
stress work, so it has its own row and uses `-volume × stress` for the
configurational virial. The prepared calls reuse a validated static graph
and recompute the model and requested derivatives. Every timed call
recomputes the result.

The sampling pass runs the unchanged public PFW calculator. It classifies
Julia source frames and their callers at a 1 ms interval, checks wall time
against an unprofiled batch of the same call, and scales stage fractions to
that unprofiled time. The separate Linux `perf_event_open` pass counts
userspace cycles, instructions and generic cache misses on the calling thread.
The counter pass and profiling overhead are outside headline latency.
Cache misses are event counts. Memory traffic would require a separate
measurement.


## Matched Symmetrix subset

The Symmetrix-XL 0.2.0 Linux x86-64-v3 wheel reports source commit
`72f85389b419c655d12f7b9f4911b7f948cf86c5`, GNU 14.2.1, and CPU/OpenMP
native ABI 1. Its ASE calculator calls the `direct` route with the
`capacity` profile, FP64 and `neighbor_skin=0.0`. The chosen call builds the
host graph and evaluates energy, forces and stress each time. The runner
checks outgoing graph edges and converts stress using `-volume × stress`.

The default 256-point compact export failed the FP64 tolerances. Increasing
the grid alone left a measurable energy discrepancy on diamond and water.
Setting Torch's default dtype to FP64 before conversion resolved that energy
difference. With an FP64 export and 65,536 grid points the same tolerances
passed on diamond64, water0000 and compressed Cu. Each graph matched
exactly. Coefficients and runtime spline tables are included in the tested
Symmetrix configuration. The model JSON and spline setup are outside the
timed calls. The matched calculator subset uses logical CPU 2 for all
three implementations. [Symmetrix release and CPU wheel](https://pypi.org/project/symmetrix-xl/0.2.0/)

```sh
# Install symmetrix-xl==0.2.0 into the pinned Python reference environment.
export SYMMETRIX_BACKEND=cpu OMP_PROC_BIND=false
export XDG_CACHE_HOME="$run_dir/symmetrix-cache"
taskset -c "$core" "${PYTHON_EXE:-python}" -B benchmark/cpu_mace/export_symmetrix.py \
  "$run_dir/models/medium.model" "$run_dir/symmetrix-medium-fp64-65536.json" --points 65536
taskset -c "$profile_core" julia --threads=1 --project="$bench_project" \
  benchmark/cpu_mace/pfw_baseline.jl combined mace-mp-0-medium "$run_dir/models/medium.h5" \
  "$run_dir/ref-medium.h5" "$run_dir/pfw-ase-medium.toml" 3 diamond64 water0000 cu_compressed
taskset -c "$profile_core" "${PYTHON_EXE:-python}" -B benchmark/cpu_mace/symmetrix_baseline.py \
  "$run_dir/symmetrix-medium-fp64-65536.json" "$run_dir/ref-medium.h5" "$run_dir/symmetrix-matched.json"
```

## What to optimize first

1. **Batch the radial MLP and its reverse operations over a bounded edge
   tile.** The radial forward, reverse recomputation and radial adjoint
   together account for 51–56% of Small EFV time and 28–38% on the measured
   Medium cases. That is about 197 ms for Small on diamond64 and 664 ms
   for Medium on compressed Cu. The final radial stage of layer two emits
   512 weights in Small and 1,280 in Medium. Evaluate forward and reverse
   work through the same parity gate. Full-graph caching would add edge-scaled memory,
   so measure bounded scratch and peak memory alongside latency.
2. **Profile and optimize Medium's per-atom contraction and adjoint on
   dense systems.** They take 42% of sampled EFV time on reference Cu
   and 26% on compressed Cu. On the same reference Cu graph the estimated
   product time grows from 119 ms in Small to 910 ms in Medium. The
   vector feature block changes the arithmetic at fixed atom and edge
   count. Use both Cu and diamond to distinguish per-atom product gains
   from radial and message gains.

The PFW Medium diamond sweep grows from 10,010 to 80,120 edges and from
0.820 to 6.835 s for EFV, about 81–85 μs per directed edge across the
three cells. The Cu sweep holds the atom count fixed. Its edge count grows
1.59× and EFV time grows 1.36×, from 1.474 to 2.002 s. That agrees with
a substantial per-atom product cost in addition to the edge work.

The isolated graph rebuilds take 0.61–1.88 ms on the sampled cases and are
a small fraction of complete Medium and Small calls. Reported allocation
counts, GC time and hardware cache misses are separate measurements.
The Medium EFV water0000 call used a median 9.32 MB and 40,565
GC-visible allocations, with zero median GC time in its three samples.
For example, the Medium reference Cu EFV counter batch averaged 32.7
billion instructions and 127 million generic cache misses per call. Those
Memory bandwidth and cache-miss attribution require separate measurements.
Profiled wall time was 0.87–1.04 times the unprofiled batch. The low
compressed Cu energy ratio shows run-to-run variation at this scale.
Readout samples were sparse at 1 ms resolution. Use the sampled fractions to identify stages, and the uninstrumented rows for
latency comparisons.

The water0500 EF median exceeded EFV in both the initial run and a
same-affinity repeat. In the repeat the public calls took 5.121 s and
4.698 s, respectively, and the prepared calls took 5.852 s and 4.694 s.
Initial sample GC time was at most 1.6 ms. Both measurements are in the
baseline, and the cause of the EF timing difference remains open.

## Fixed structures

The alloy is synthetic, made from a two-site HCP Ti cell with
`a = 2.95 Å` and `c = 4.68 Å`, repeated 5 × 5 × 5. Julia's Xoshiro generator
uses seed 20261210. A random permutation chooses the first 25 sites for Al
and the next nine for V. Independent Gaussian displacements of standard
deviation 0.03 Å follow the species assignment, leaving 216 Ti, 25 Al and
9 V in file order. The three Cu fixtures come from one conventional FCC
parent with `a = 3.615 Å`, repeated 4 × 4 × 4. Position and cell scales are
1.10, 1.00 and 0.90. The volumes are 4024.231, 3023.465 and 2204.106 Å³.
The exact image graphs have 13,824, 19,968 and 22,016 directed edges.
The nearest perfect shell is at least 0.0867 Å from the 6 Å cutoff in
each case. The file checksums and volumes are recorded with the results.

Regenerate the four synthetic files into a separate directory and compare
them with the stored inputs. The diamond and supplied water files are read
as supplied.

```sh
regenerated="$(mktemp -d)"
julia --project="$bench_project" benchmark/cpu_mace/generate_fixtures.jl "$regenerated"
for path in "$regenerated"/*.extxyz; do cmp "$path" "data/structures/$(basename "$path")"; done
```

## Optional water replay

Supply a local ext-XYZ trajectory containing consecutive periodic water
frames. Frame index 0 is the first frame in both commands. Each independent
sample starts with a fresh workspace or local graph construction.
Output seconds are amortized per frame. The current periodic PFW API
rebuilds every frame, so the two runners use the same rebuild policy.
The two supplied snapshots separated by 500 trajectory steps are static
benchmark inputs. The full trajectory stays local.

```sh
trajectory=/path/to/water.extxyz
taskset -c "$core" julia --threads=1 --project="$bench_project" \
  benchmark/cpu_mace/pfw_baseline.jl replay mace-mp-0-medium \
  "$run_dir/models/medium.h5" - "$run_dir/replay-pfw.toml" 3 "$trajectory" 0 10
taskset -c "$core" "${PYTHON_EXE:-python}" -B benchmark/cpu_mace/torch_baseline.py \
  replay mace-mp-0-medium "$run_dir/models/medium.model" "$run_dir/replay-torch.json" \
  --trajectory "$trajectory" --start 0 --frames 10 --samples 3
```

Both replay entry points were smoke-tested on a one-frame water file. A
consecutive multi-frame trajectory was unavailable for this run.

## Correctness regressions

Julia 1.13.5 passed 243 regular MACE assertions, 631 OFF23 ethanol assertions,
142 OFF23 periodic assertions, and 52, 52 and 71 assertions for MP-0 Small,
MP-0 Medium and MP-0b3 Medium in the foundation validators. Run the existing
`test/mace.jl`, `validate_off23_small.jl`, `validate_off23_small_periodic.jl`
and `validate_foundation.jl` commands from the earlier milestone with the
original local fixtures.

## FP64 optimization runs

The [optimization results](results/2026-12-13-fp64-9950x/results.md)
give the hardware, checkout state, validated spline domains and measured
tradeoffs. The original FP64 baseline above remains a historical reference.

The public calculator uses exact FP64 radial networks and replays site
densities by default. To retain densities, pass `density_layers=(1, 2)`
with an optional `density_budget` in bytes. The executor considers the
layers in the supplied order and caches whole layers that fit. It replays
the other layers. `density_layers=()` or `density_budget=0` selects replay
for both layers. The enabled budget defaults to `64*1024^2` bytes per
workspace. `MACE.density_cache_bytes(workspace)` reports allocated density
and denominator array payloads. For MP-0b3, layer 1 combines learned
normalization with a selector. Its adjoint needs the pre-selector density,
so the executor always replays that layer. Layer 2 retains its density and
one normalization scalar per site.

The spline builder starts with uniform FP64 cubic Hermite intervals. It
probes three interior distances per interval against the exact value and
analytic distance derivative. Adaptive refinement bisects failed radial
intervals. If the radial checks pass and a structure check fails, it
refines intervals visited by the validation structures. The validation
report covers the declared species, sampled distances and tested structures.
Use `adaptive=false` for uniform refinement. `max_bytes` bounds one
candidate's interval coefficients, knots, reciprocal step lengths and
lookup arrays. `max_intervals` applies per table. Process RSS also includes
the frozen model, the validator and runtime allocations. A converted
calculator owns a copy of the exact model and its `model` property returns
an inspection copy. Build a fresh calculator from updated exact weights
and representative validation structures when the weights change.

### Reproduce the measurements

Set up the Julia and Python environments and hash-verified model/reference
files as described above. Use the same environment for both source trees
and use the released HDF5 checkpoints for inference. These commands start
from the repository root and use a temporary source snapshot. Run timed
commands sequentially on each logical core.

```sh
root=$PWD
start="$run_dir/start-68283c3"
mkdir -p "$start" "$run_dir/optimization"
git archive 68283c39856bb11203b3d3b5c6d97fdcf5053707 | tar -x -C "$start"
# Resolve and instantiate the snapshot in its own project with the same dependencies.
julia --project="$start" -e 'using Pkg; Pkg.instantiate()'
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Fresh full starting-checkout suite. The Torch references are generated
# with the existing run_static.sh reference phase.
for entry in 'small mace-mp-0-small' 'medium mace-mp-0-medium' '0b3 mace-mp-0b3-medium'; do
    read -r short id <<< "$entry"
    JULIA_LOAD_PATH="$start:$bench_project:@stdlib" /usr/bin/time -v \
      taskset -c 10 julia --threads=1 "$start/benchmark/cpu_mace/pfw_baseline.jl" timing \
      "$id" "$run_dir/models/$short.h5" "$run_dir/ref-$short.h5" \
      "$run_dir/optimization/start-$short.toml" 3
done

run_opt() {
    local core=$1 source=$2 name=$3 mode=$4 short=$5 suffix=$6
    shift 6
    JULIA_LOAD_PATH="$source:$bench_project:@stdlib" /usr/bin/time -v \
      taskset -c "$core" julia --threads=1 benchmark/cpu_mace/optimize_fp64.jl \
      "$mode" "mace-mp-$suffix" "$run_dir/models/$short.h5" "$run_dir/ref-$short.h5" \
      "$run_dir/optimization/$name.toml" 3 "$@" \
      > "$run_dir/optimization/$name.log" 2>&1
}

for mode in start exact spline; do
    source=$root
    if [[ $mode == start ]]; then source=$start; fi
    run_opt 2 "$source" "$mode-focus" "$mode/" medium 0-medium diamond64 water0000 cu_compressed
done

# One change at a time, then the four density policies.
for mode in legacy silu species exact; do
    PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
      run_opt 2 "$root" "ablate-$mode" "$mode/" medium 0-medium diamond64
done
for layers in 1 2 12; do
    PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
      run_opt 2 "$root" "cache-$layers" "exact/$layers" medium 0-medium diamond64
done
PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
  run_opt 2 "$root" ablate-atom atom/ medium 0-medium diamond64
for layers in '' 12; do
    PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 PFW_MACE_SPLINE_MIN=1.2 \
      run_opt 2 "$root" "spline-cache-$layers" "spline/$layers" medium 0-medium diamond64
done

# Broad Medium spline coverage used an explicit 1 GiB limit for the candidate.
for layers in '' 12; do
    PFW_MACE_SPLINE_BUDGET=1073741824 \
      run_opt 8 "$root" "medium-spline-$layers" "spline/$layers" medium 0-medium diamond64 water0000 cu_compressed
done
run_opt 8 "$root" medium-exact exact/ medium 0-medium diamond64 water0000 cu_compressed
PFW_MACE_REQUESTS=parity PFW_MACE_SPLINE_BUDGET=1073741824 \
  run_opt 14 "$root" medium-spline-suite spline/ medium 0-medium

# Final exact timings use every fixture configured for each checkpoint.
run_opt 10 "$root" exact-medium exact/ medium 0-medium
run_opt 10 "$root" exact-small exact/ small 0-small
run_opt 10 "$root" exact-0b3 exact/ 0b3 0b3-medium

# Reproducible sparse working set with 2,112 atoms and 2,112 directed edges.
PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
  run_opt 12 "$start" large-start start/ medium 0-medium dimers2112
PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
  run_opt 12 "$root" large-exact exact/ medium 0-medium dimers2112
PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
  run_opt 12 "$root" large-cached exact/12 medium 0-medium dimers2112
for mode in species exact; do
    PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
      run_opt 12 "$root" "large-project-$mode" "$mode/" medium 0-medium dimers2112
done

# Small and MP-0b3 checkpoint-specific spline comparisons.
for mode in exact spline; do
    run_opt 4 "$root" "small-$mode" "$mode/" small 0-small
    PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
      run_opt 8 "$root" "0b3-copper-$mode" "$mode/" 0b3 0b3-medium cu_compressed
    PFW_MACE_REQUESTS=EFV PFW_MACE_REPLAY=1 \
      run_opt 8 "$root" "0b3-copper-$mode-cached" "$mode/12" 0b3 0b3-medium cu_compressed
done
PFW_MACE_REQUESTS=EFV run_opt 14 "$root" 0b3-exact exact/ 0b3 0b3-medium
PFW_MACE_REQUESTS=EFV PFW_MACE_SPLINE_BUDGET=1073741824 \
  run_opt 14 "$root" 0b3-spline spline/ 0b3 0b3-medium
PFW_MACE_REQUESTS=EFV PFW_MACE_SPLINE_BUDGET=1073741824 PFW_MACE_SPLINE_MIN=1.8 \
  run_opt 14 "$root" 0b3-spline-metal spline/ 0b3 0b3-medium

```

The suffix after `/` lists cache layers in priority order, so `exact/21`
tries layer 2 first. `legacy/` disables the new SiLU and projection
optimizations to check the ablation controls against the starting code.
`silu/` enables only slope reuse. `species/` adds layer-1 projection
reuse, `atom/` adds layer-2 projection reuse, and `exact/` enables both
projection passes. The runner defaults to
every case for the checkpoint when given no fixture names. Spline conversion
and Torch parity run outside the warm samples. `PFW_MACE_REPLAY=1` adds a
separate instrumented pass that records density replay for each layer.
The runner also saves the process RSS high-water mark from Linux
`/proc/self/status`. GNU `time -v` records the lifetime process peak.

Run the dedicated comparison and cap checks after the existing validators.
The snapshot and comparison commands save only local numerical data.

```sh
export JULIA_LOAD_PATH="$root:$bench_project:@stdlib"
verify=benchmark/cpu_mace/verify_fp64.jl
julia --threads=1 test/mace.jl
for short in medium 0b3; do
    taskset -c 4 julia --threads=1 "$verify" cap "$run_dir/models/$short.h5"
done
taskset -c 6 julia --threads=1 "$verify" fd "$run_dir/models/medium.h5"
taskset -c 6 julia --threads=1 "$verify" allocation "$run_dir/models/medium.h5"
JULIA_LOAD_PATH="$start:$bench_project:@stdlib" \
  taskset -c 4 julia --threads=1 "$verify" snapshot mace-mp-0-medium \
  "$run_dir/models/medium.h5" "$run_dir/start-medium.h5" diamond64 water0000 cu_compressed dimers2112
taskset -c 4 julia --threads=1 "$verify" compare mace-mp-0-medium \
  "$run_dir/models/medium.h5" "$run_dir/start-medium.h5" diamond64 water0000 cu_compressed dimers2112
```

## Model precision comparison

The [FP32 milestone results](results/2026-12-13-fp32-9950x/results.md)
compare direct-radial FP64 and FP32 models with FP64 input geometry,
density replay and both public and prepared requests. The
[commands](results/2026-12-13-fp32-9950x/reproduce.md) reproduce the
accuracy, latency and sender projection comparisons.

## FP32 spline comparison

The MP-0 Medium comparison regenerates PFW direct and spline rows in both
precisions, the stock Torch-MACE FP32 row and the Symmetrix-XL CPU spline
rows. It uses direct PFW FP64 as the numerical reference, verifies directed
periodic images and applies the PR #29 structure targets. The run includes
a same-knot precision diagnostic, the nearby water displacement, sparse
dimers and the MP-0b3 compressed-Cu virial regression.
[Results and raw samples](results/2026-12-13-fp32-splines-9950x/results.md) ·
[Reproduction commands](results/2026-12-13-fp32-splines-9950x/reproduce.md)
