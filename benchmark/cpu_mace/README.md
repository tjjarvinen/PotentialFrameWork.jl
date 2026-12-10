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
