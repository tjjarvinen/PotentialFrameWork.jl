# CPU ACE pullbacks and scalar GPU baseline

6 December 2026. Starting checkout was `b7fd3e02fc9a4e0c3a6252d002cd19ecb28898fb` (PR #21).
The supplied closeout instructions were the only untracked path at the start.
Local model exports, oracle files, and historical benchmark results were preserved.
Timing reports record source and harness hashes for the dirty checkout.

## Derivatives and ownership

The numerical chunk APIs keep serial execution as the default. Add
`executor=:threaded, workers=4` to opt in on `ace_evaluate_chunks`,
`ace_features_chunks`, and `feature_energy_evaluate` and their ChainRules paths.
Scalar and invariant-head E/F/V cotangents reach positions and explicit
parameters at fixed cell and topology. The feature readout rule uses views
into the incoming `(m, channel, atom)` blocks and supports zero and thunk
cotangents. Lux chunk layers pass through the same options. The numerical
API and model callback contracts are documented in [CPU numerical site derivatives](../site_pullbacks.md).

A reverse slot owns its angular provider, local displacement cotangents,
site output and optional parameter buffers. It reuses these across sites.
Parameter buffers reduce in ascending slot order and geometry uses the
bounded chunk scatter routes. The rule saves positions, directed images,
cell, species, maps, parameters and selection. It recomputes local
intermediates in reverse. The snapshot borrows no live workers or rebuild
scratch. Regression coverage includes an actual two-task reverse pass,
injected worker failure and retry, independent outstanding pullbacks after
position refresh and rebuild, and parameter changes. Mixed-irrep and
force/virial directional checks keep the graph fixed. Parameter gradients
were bitwise identical over 32 repeated calls at fixed worker and layout
settings after fixing a captured variable that could alias accumulators
in different callbacks.

The final full suites passed 59,227 assertions on Julia 1.13.4 and
59,227 on Julia 1.10.14, both with four compute threads. The focused
Julia 1.13.4 ACE chunk suite passed 1,697 assertions, and the isolated
feature-energy stress suite passed 197. The full suites include the
portable KernelAbstractions CPU tests. The standalone RX 6800 XT
runs are recorded separately.

## Force merging

Inline merging is the default for threaded public scalar ACE E/F/V. Both
policies matched bit for bit before timing. The 16-core public latency
improved by 6–13% in the paired medians across both sizes and models.
The split eight-core placement improved by 4–14%. The single-CCD
eight-core paired medians ranged from 1.1% faster to 0.6% slower, with
paired ranges crossing zero. The production choice uses these real
three-component results. Worker dispatch remains available internally
and is the generic numerical chunk policy.

Each timing used ten pairs with alternating policy order, one logical
group, width 4, a 6 Å cutoff and a requested scatter capacity of 4,096.
The observed capacity was 243 destinations at 3,456 atoms and 182 at
27,648 atoms. A fixed directed graph served all three frames. The public
timer included the owning E/F/V call and position refresh. The separately
instrumented merge timer measured dispatch and synchronized completion
and excluded the final energy/virial sum. The paired ranges below are
inline minus worker latency. Source bytes and route counts per wave,
peak active slots, capacity and every sample are in the raw reports.

| Placement | Model | Atoms | Worker / inline public (ms) | Paired inline/worker | Paired Δ median [min, max] (ms) | Worker / inline merge (ms) | Scatter (MiB) | Waves | Synthetic ratio 3 / 16 / 64 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| one-ccd | Ti bcc | 3,456 | 112.42 / 112.89 | 1.006 | +0.64 [-4.44, +11.50] | 0.143 / 0.152 | 0.36 | 4 | 1.937 / 2.709 / 3.000 |
| one-ccd | Ti–Al–V bcc | 3,456 | 288.01 / 286.40 | 0.995 | -1.33 [-5.76, +5.40] | 0.183 / 0.213 | 0.36 | 4 | 1.885 / 2.032 / 2.796 |
| one-ccd | Ti bcc | 27,648 | 992.52 / 977.89 | 0.989 | -11.03 [-34.93, +6.92] | 10.951 / 1.132 | 0.27 | 37 | 2.717 / 2.685 / 3.297 |
| one-ccd | Ti–Al–V bcc | 27,648 | 2332.12 / 2334.52 | 1.002 | +5.33 [-39.32, +22.70] | 7.248 / 1.578 | 0.27 | 37 | 1.682 / 2.316 / 2.957 |
| split-ccd | Ti bcc | 3,456 | 233.09 / 209.07 | 0.880 | -27.97 [-56.44, -19.79] | 27.624 / 0.171 | 0.36 | 4 | 0.003 / 0.003 / 0.010 |
| split-ccd | Ti–Al–V bcc | 3,456 | 487.18 / 473.73 | 0.964 | -18.10 [-47.50, +53.48] | 36.372 / 0.203 | 0.36 | 4 | 0.003 / 0.004 / 0.009 |
| split-ccd | Ti bcc | 27,648 | 1892.43 / 1604.33 | 0.856 | -271.54 [-330.13, -205.45] | 314.494 / 1.215 | 0.27 | 37 | 0.002 / 0.003 / 0.011 |
| split-ccd | Ti–Al–V bcc | 27,648 | 4117.65 / 3804.51 | 0.918 | -340.32 [-486.08, -246.37] | 290.050 / 1.741 | 0.27 | 37 | 0.002 / 0.003 / 0.010 |
| all | Ti bcc | 3,456 | 94.83 / 85.60 | 0.902 | -9.54 [-15.56, -1.75] | 11.509 / 0.132 | 0.71 | 2 | 0.011 / 0.017 / 0.045 |
| all | Ti–Al–V bcc | 3,456 | 210.77 / 191.49 | 0.910 | -18.92 [-41.28, +23.59] | 6.279 / 0.199 | 0.71 | 2 | 0.016 / 0.018 / 0.052 |
| all | Ti bcc | 27,648 | 861.93 / 753.90 | 0.873 | -108.62 [-175.46, -80.36] | 116.136 / 1.366 | 0.53 | 21 | 0.692 / 0.988 / 2.454 |
| all | Ti–Al–V bcc | 27,648 | 1876.77 / 1739.83 | 0.943 | -107.79 [-245.53, -42.46] | 108.713 / 1.731 | 0.53 | 21 | 0.714 / 1.097 / 0.044 |

Synthetic inputs were prepared before timing. They used 3, 16, or 64
Float64 values contiguous per destination. The 64 case represents
`16×0e + 16×1o`. Synthetic replay used the same route planning,
per-destination addition order, and completion barrier as E/F/V.
On one CCD the worker policy was faster at all tested widths and sizes.
Split-CCD dispatch had much higher wall time even at width 64. On all
16 cores the large Ti case crossed over between widths 16 and 64:
worker / inline was 0.86 / 0.84 ms at width 16 and 1.28 / 3.14 ms at
width 64. The large alloy width-64 median was 68.00 / 3.01 ms on that
placement, so the Ti crossover does not generalize to the alloy replay.
The synthetic cases exercise width and placement for future feature
cotangents. A focused feature test ran on separate physical cores
during part of the split-CCD campaign.

See the [raw CPU observations](../../benchmark/cpu_chunks/results/closeout/)
and the [prior PR #21 campaign](../../benchmark/cpu_chunks/MERGE-REBUILD-REPORT.md).

## CPU scaling and memory

The Float64 scalar workload uses the bundled TiAl model and periodic BCC
fixtures. Its public fresh E/F/V call rebuilds geometry and routes using
retained capacity. The public refresh call extracts and refreshes the
three fixed-topology frames and returns owning unitful data. The serial
comparison is the existing colored evaluator with `parallel=false`.
The one-worker chunk result anchors speedup and efficiency.

The mixed fixture uses real L2 harmonics with `0e`, `1o`, `1e`, and `2e`
outputs and an invariant nonlinear head. The Si/O layer uses four
callable radial channels, a 3.2 Å cutoff and correlation order two.
Fixed-topology numeric forward starts from explicit positions and
the prepared graph and includes
transient chunk setup, execution and owning export. Fresh calls also
prepare the graph. The serial feature reference is `ace_features`.
The serial invariant-head reference is `feature_energy_evaluate` with
its default serial chunk executor. Rule forward timings include the
snapshot. Reverse timings start with a captured pullback, include
recomputation and parameter reduction, and request geometry and
parameter derivatives for feature, force and virial cotangents.
The readout-weight selection returns only the mixing gradient while
the parameter-only rule still computes the other feature and head
parameter derivatives. It omits the geometry cotangent.

At 3,456 atoms the old feature snapshot retained 7.40 MiB, including
4.95 MiB of neighbor-build storage. Its replacement retains 1.52 MiB
and the complete feature pullback closure retains 1.84 MiB. At 27,648
atoms the corresponding values are 60.07 MiB, 45.07 MiB, 12.09 MiB and
14.62 MiB. These are Julia reachable-object sizes. The snapshot no
longer carries a neighbor-builder object. The allocating local site
products remain a separate cost. The single-worker 27,648-atom
force/virial backward allocated 3.40 GiB cumulatively in a warmed call.
The raw data report per-slot scratch, parameter buffers and peak
allocated scatter arrays separately. That explicit workspace excludes
short-lived local-product temporaries. Their process high-water mark was
unavailable. The initial CPU scaling samples were discarded after
a repeated VJP exposed a captured variable that could alias parameter
accumulators.
The final scaling harness checks both VJPs against the serial path and
warms the instrumented reverse probes before collecting them.

The five-sample medians below are reported as milliseconds / ns per
atom / speedup / efficiency. At 27,648 atoms with eight workers,
feature and force/virial VJPs ran 2.28× and 2.87× faster than the
one-worker chunk path. The full 16-core placement was slower than
eight for both. In its warmed probes, merge barriers accounted for
49 ms of a 257 ms feature VJP and 408 ms of a 1,204 ms force/virial
VJP. The uninstrumented trial ranges are in the raw data.

| Atoms | Cores | Scalar E/F/V refresh | Feature readout fixed | Feature VJP | Force/virial VJP |
|---:|---:|---:|---:|---:|---:|
| 3,456 | 1 | 39.72 / 11492 / 1.00× / 100% | 12.05 / 3487 / 1.00× / 100% | 42.65 / 12341 / 1.00× / 100% | 183.19 / 53008 / 1.00× / 100% |
| 3,456 | 2 | 21.68 / 6274 / 1.83× / 92% | 12.25 / 3545 / 0.98× / 49% | 30.18 / 8732 / 1.41× / 71% | 126.27 / 36536 / 1.45× / 73% |
| 3,456 | 4 | 12.00 / 3474 / 3.31× / 83% | 10.29 / 2977 / 1.17× / 29% | 20.53 / 5940 / 2.08× / 52% | 87.11 / 25207 / 2.10× / 53% |
| 3,456 | 8 | 7.07 / 2044 / 5.62× / 70% | 12.84 / 3716 / 0.94× / 12% | 14.84 / 4294 / 2.87× / 36% | 72.40 / 20949 / 2.53× / 32% |
| 3,456 | 16 | 24.36 / 7049 / 1.63× / 10% | 80.07 / 23169 / 0.15× / 1% | 166.36 / 48136 / 0.26× / 2% | 163.22 / 47228 / 1.12× / 7% |
| 27,648 | 1 | 313.38 / 11335 / 1.00× / 100% | 126.12 / 4562 / 1.00× / 100% | 363.82 / 13159 / 1.00× / 100% | 1464.73 / 52978 / 1.00× / 100% |
| 27,648 | 2 | 160.32 / 5799 / 1.95× / 98% | 125.35 / 4534 / 1.01× / 50% | 252.62 / 9137 / 1.44× / 72% | 931.15 / 33679 / 1.57× / 79% |
| 27,648 | 4 | 90.22 / 3263 / 3.47× / 87% | 95.65 / 3460 / 1.32× / 33% | 179.16 / 6480 / 2.03× / 51% | 639.85 / 23143 / 2.29× / 57% |
| 27,648 | 8 | 53.95 / 1951 / 5.81× / 73% | 95.29 / 3447 / 1.32× / 17% | 159.40 / 5765 / 2.28× / 29% | 510.80 / 18475 / 2.87× / 36% |
| 27,648 | 16 | 126.26 / 4567 / 2.48× / 16% | 173.90 / 6290 / 0.73× / 5% | 1084.02 / 39208 / 0.34× / 2% | 1377.18 / 49811 / 1.06× / 7% |

For the 27,648-atom, one-worker case, public scalar fresh and refresh
median latencies were 356.32 and 313.38 ms, with 42.33 and 24.36 MB of
host allocations.
Serial colored fresh was 359.30 ms and allocated 134.97 MB. Serial
functional feature readout took 96.28 ms with the graph prepared.
Numeric chunk feature fixed and fresh were 126.12 and 208.12 ms.
Invariant head fixed and fresh were 396.75 and 522.43 ms.
The feature and head rule forwards took 143.71 and 413.42 ms,
respectively. The parameter-only force/virial loss returning readout
weights took 742.18 ms and allocated 2.56 GB.

The warm 27,648-atom force/virial parameter reduction took 7.3 µs
with one worker and 41.6 µs with 16. The 16-worker force/virial VJP
used 160,896 bytes of explicit workspace, including 49,152 bytes for
scatter staging, 85,632 bytes of worker scratch, and 26,112 bytes of
parameter accumulation. The total reverse-call allocation median was
3.72 GB. The matching readout-only request used 101,376 bytes of
explicit workspace and no position scatter. All ten scaling cases
checked geometry and parameter parity against one worker before timing.
The raw output contains each sample, the forward and reverse stage
costs, and both fresh and fixed-topology allocation counts.

The CPU environment used Julia 1.13.4, ChainRulesCore 1.26.8,
ForwardDiff 1.5.0, LuxCore 1.5.5, SpheriCart 0.2.4, SIMD 3.8.2,
AtomsBase 0.5.3, AtomsCalculators 0.2.3 and KernelAbstractions
0.9.48. CPU timing runs and the later device runs used separate
processes.

## Live ACEpotentials and ETACE references

The May30 fitted Ti–Al–V checkpoint was reloaded in Float64. The
campaign checked polynomial ACEpotentials against polynomial ETACE,
and checked PFW against ACEpotentials using the same fitted spline
tables. Comparing ETACE against spline timings therefore includes a
radial-representation difference. Every case passed the existing
basis and combined E/F/V tolerances. The cases below give median
milliseconds from three observations on physical CPU 8. Public
boundaries use the same fixture, fresh topology preparation and owning
unitful E/F/V. The prepared PFW DAG boundary starts with resident host
geometry and numerical scratch. The larger 27,648-atom live reference
case was omitted because this polynomial ETACE fit already takes
seconds per call at 3,456 atoms.

| Fixture | ACE polynomial public | ETACE polynomial public | ACE spline public | PFW DAG public | PFW DAG prepared |
|---|---:|---:|---:|---:|---:|
| bcc-128 | 21.06 | 158.01 | 12.66 | 10.36 | 9.80 |
| bcc-3456 | 573.36 | 6687.43 | 359.51 | 278.11 | 257.03 |
| hcp-150 | 17.25 | 116.43 | 11.86 | 9.05 | 8.42 |
| omega-240 | 40.01 | 277.76 | 23.14 | 19.74 | 17.90 |

ACEpotentials 0.10.3, EquivariantTensors 0.4.3, Polynomials4ML 0.5.10,
Lux 1.31.6 and BenchmarkTools 1.8.0 ran on Julia 1.13.4. The raw live
reference data include accuracy bounds, actual sample counts and model
identity. Some live-reference, GPU and validation processes overlapped
on disjoint physical CPU masks. The scalar force-merge and mixed-irrep
scaling campaigns ran separately from the live reference timing.

## Scalar GPU device checks

The test target was the Radeon RX 6800 XT, PCI device 1002:73bf,
gfx1030, with 15.984 GiB reported device memory. AMDGPU 2.10.0,
KernelAbstractions 0.10.8 and AcceleratedKernels 0.5.13 ran on
Julia 1.13.4. The Fedora ROCm packages report 7.1.1 and AMDGPU reports
HIP runtime 7.1.52802. Host CPU validation uses KernelAbstractions 0.9.48.
The standalone AMDGPU scalar ACE suite passed 756 assertions, the pair
suite passed 1,539, and the independent public ACE suite passed 20.
The public CPU oracle check passed 20 assertions in a separate process.

On the public 128-atom frames, the largest Float64 errors against the
independent reference were (3.50 × 10⁻¹⁰) eV in total energy,
(3.34 × 10⁻¹⁴) eV/Å in a force component and (3.70 × 10⁻¹²) eV
in a virial component. The Float32 device comparison with the same
rounded CPU input and model had a maximum force component error of
(9.13 × 10⁻⁶) eV/Å and virial component error of (1.84 × 10⁻⁴)
eV. Differences from the original Float64 oracle are recorded separately.

The initial auto-strategy full-batch Float64 process completed both sizes
for the bundled TiAl model and published Ti, plus 3,456 atoms for the
published alloy. At 27,648 alloy atoms the ROCm runtime reported a GPU
hang and aborted. The log preserves the completed cases' prepared
medians. The updated harness writes a report after each completed case,
and can cap the GPU site batch while retaining the same graph and device.
A follow-up with 256 sites per launch was interrupted after several
minutes while waiting for the device status readback on a public call.
The prepared calculation had completed in that process. The test and timing records are in the [raw GPU observations](../../benchmark/gpu_ace/results/2026-12-06-closeout/).

The warmed device timing covers the resident numeric executor with
fresh device cells and connectivity, readout refresh, status readback,
and synchronized completion. Its outputs borrow executor storage.
The public timer adds host extraction, position and species upload,
and owning E/F/V host output with units. It reuses warmed model
and buffer capacity. Resident array totals exclude host descriptors
and auxiliary sorting, reduction and skin storage.

The staged Float64 alloy rerun completed at 27,648 atoms with a
4,096-site batch. The prepared and public medians were 22.166 and
22.216 seconds. The Float32 batch-4,096 run completed at 3,456
atoms, then failed the nonfinite device status check at 27,648
atoms. The large Float32 workload was retried with a 3,456-site
batch using the same structure and model.

The 3,456-site batch completed both timing boundaries for the large
Float32 alloy case. All timing cases passed their precision checks in
the configurations below. Error columns are against the PFW Float64
CPU values on the same structure, in eV/atom, eV/Å, and eV,
respectively. The independent small public oracles were verified
separately. The large Float32 alloy result applies to its measured batch
and strategy.

| Model | Precision | Atoms | Strategy / batch | Prepared / public (ms) | Prepared / public samples | Device arrays (MiB) | ΔE/N / max ΔF / max ΔV |
|---|---|---:|---|---:|---:|---:|---:|
| tial | Float64 | 3,456 | staged / 3,456 | 12.45 / 13.73 | 5 / 5 | 3.56 | 1.35e-13 / 8.59e-15 / 9.09e-12 |
| tial | Float64 | 27,648 | staged / 27,648 | 60.59 / 69.20 | 5 / 5 | 24.79 | 0.00e+00 / 8.65e-15 / 4.29e-10 |
| ti | Float64 | 3,456 | staged / 3,456 | 346.89 / 348.59 | 5 / 5 | 21.34 | 0.00e+00 / 2.19e-14 / 2.36e-11 |
| ti | Float64 | 27,648 | staged / 27,648 | 1795.26 / 1808.99 | 5 / 5 | 159.96 | 2.69e-13 / 2.53e-14 / 4.37e-10 |
| tial | Float32 | 3,456 | staged / 3,456 | 4.99 / 6.18 | 5 / 5 | 2.31 | 2.42e-05 / 1.65e-05 / 1.07e-03 |
| tial | Float32 | 27,648 | staged / 27,648 | 12.14 / 20.61 | 5 / 5 | 16.62 | 1.27e-05 / 2.82e-05 / 8.61e-03 |
| ti | Float32 | 3,456 | staged / 3,456 | 213.43 / 214.89 | 5 / 5 | 12.17 | 1.64e-04 / 2.26e-05 / 5.63e-02 |
| ti | Float32 | 27,648 | staged / 27,648 | 749.05 / 757.17 | 5 / 5 | 88.12 | 2.71e-04 / 2.48e-05 / 4.27e-01 |
| tialv | Float64 | 3,456 | staged / 3,456 | 3024.20 / 3026.09 | 3 / 3 | 38.07 | 0.00e+00 / 1.05e-14 / 1.36e-11 |
| tialv | Float64 | 27,648 | staged / 4,096 | 22166.24 / 22216.24 | 3 / 3 | 59.54 | 2.69e-13 / 1.11e-14 / 1.67e-10 |
| tialv | Float32 | 3,456 | staged / 3,456 | 1864.79 / 1867.04 | 3 / 3 | 23.04 | 7.17e-05 / 1.87e-05 / 3.00e-02 |
| tialv | Float32 | 27,648 | staged / 3,456 | 15348.99 / 15455.52 | 3 / 3 | 38.27 | 6.08e-04 / 2.94e-05 / 2.41e-01 |

For the Float32 calculations, the largest implementation differences
against the **same rounded CPU input and model** are tabulated below.
Energy is the absolute total in eV. Forces and virials are maximum
component errors in eV/Å and eV. Both prepared and owning calls were
checked with the same numeric bounds. The table gives the larger
observed error across those two boundaries. Raw files retain per-case
CPU comparison errors and synchronized stage timings.

| Model | Atoms | Energy | Force | Virial |
|---|---:|---:|---:|---:|
| tial | 3,456 | 0.25 | 3.96e-06 | 0.00439 |
| tial | 27,648 | 4 | 4.38e-06 | 0.0703 |
| ti | 3,456 | 1 | 1.27e-05 | 0.00342 |
| ti | 27,648 | 8 | 1.3e-05 | 0.148 |
| tialv | 3,456 | 3.5 | 5.5e-06 | 0.00684 |
| tialv | 27,648 | 24 | 6.97e-06 | 0.18 |

## Reproduction

Run from the repository root. The CPU application environment includes
the package's root dependencies and test extras with this checkout
developed into it. These commands create isolated environments without
editing the root or pinned reference manifests.

```bash
export JULIA_DEPOT_PATH="/tmp/pfw-closeout-depot:$HOME/.julia"
export OPENBLAS_NUM_THREADS=1
for env in /tmp/pfw-closeout-test /tmp/pfw-closeout-test110; do
  mkdir -p "$env"
  JULIA_PKG_PRECOMPILE_AUTO=0 julia --project="$env" -e '
    using TOML
    p=TOML.parsefile("Project.toml")
    open(io -> TOML.print(io, Dict("deps"=>merge(p["deps"],p["extras"]))),
         joinpath(dirname(Base.active_project()),"Project.toml"),"w")
  '
done
JULIA_PKG_PRECOMPILE_AUTO=0 julia --project=/tmp/pfw-closeout-test -e 'using Pkg; Pkg.develop(path=pwd())'
JULIA_PKG_PRECOMPILE_AUTO=0 julia +1.10 --project=/tmp/pfw-closeout-test110 -e 'using Pkg; Pkg.develop(path=pwd())'
taskset -c 8-11 julia --project=/tmp/pfw-closeout-test --threads=4,0 -e '
  using Test
  @testset "Focused ACE chunks" begin
    include("test/site_chunks_runtests.jl")
    include("test/site_pullbacks_runtests.jl")
    include("test/feature_energy_runtests.jl")
  end
'
taskset -c 8-11 julia --project=/tmp/pfw-closeout-test --threads=4,0 -e '
  using Test
  @testset "PotentialFrameWork" begin include("test/runtests.jl"); end
'
taskset -c 12-15 julia +1.10 --project=/tmp/pfw-closeout-test110 --threads=4 test/runtests.jl
```

The Ryzen 9 9950X has two eight-core CCDs. Physical CPU masks 0–7 and
8–15 map to the two L3 groups. Their SMT siblings are 16–23 and 24–31.
Each timing process uses one logical CPU per physical core and one BLAS
thread. CPUs 0, 0–1, 0–3, 0–7, and 0–15 form the scaling placements.
The split eight-core placement uses CPUs 0–3 and 8–11.

```bash
out=benchmark/cpu_chunks/results/closeout
mkdir -p "$out"
for entry in one-ccd:8:0-7 split-ccd:8:0-3,8-11 all:16:0-15; do
  IFS=: read -r placement count mask <<< "$entry"
  taskset -c "$mask" julia --project=/tmp/pfw-closeout-test --threads="$count,0" \
    benchmark/cpu_chunks/merge_rebuild.jl merge "$out/merge-$placement.toml" 10 12,24
done
for entry in 1:0 2:0-1 4:0-3 8:0-7 16:0-15; do
  IFS=: read -r count mask <<< "$entry"
  taskset -c "$mask" julia --project=/tmp/pfw-closeout-test --threads="$count,0" \
    benchmark/cpu_chunks/closeout.jl closeout "$out/cpu-$count.toml" 5 12,24
done
```

The AMDGPU application environment uses the GPU benchmark project's
dependencies with this checkout developed into it. The launch must have
access to `/dev/kfd` and the RX 6800 XT render node. These paths refer to
the byte-verified Ti and Ti–Al–V exports and independent ACEpotentials
oracle data already in the repository.

```bash
mkdir -p /tmp/pfw-closeout-amd /tmp/pfw-closeout-public
cp benchmark/gpu_ace/amd/Project.toml /tmp/pfw-closeout-amd/
JULIA_PKG_PRECOMPILE_AUTO=0 julia --project=/tmp/pfw-closeout-amd -e 'using Pkg; Pkg.develop(path=pwd())'
export JULIA_LOAD_PATH="@:$PWD:@stdlib"
export ROCR_VISIBLE_DEVICES=0
data=/tmp/pfw-closeout-public
for name in ti tialv; do
  ln -sf "$PWD/benchmark/cpu_ace/results/2026-11-10/models/$name-resolved.toml" "$data/$name-resolved.toml"
  ln -sf "$PWD/benchmark/cpu_ace/results/2026-11-10/oracles-final/$name-oracle.toml" "$data/$name-oracle.toml"
done
julia --project=/tmp/pfw-closeout-amd --threads=4,0 test/gpu_ace_public.jl "$data"
julia --project=/tmp/pfw-closeout-amd --threads=4,0 test/gpu_ace.jl --amdgpu
julia --project=/tmp/pfw-closeout-amd --threads=4,0 test/gpu_pairs.jl --amdgpu
julia --project=/tmp/pfw-closeout-amd --threads=4,0 test/gpu_ace_public.jl "$data" --amdgpu
```

Use the following for the warmed device timing boundaries. The full-batch
attempt is retained separately in the raw directory. The alloy rerun uses
the staged strategy and up to 4,096 sites per launch, including the public calculator.

```bash
out=benchmark/gpu_ace/results/2026-12-06-closeout
for precision in Float64 Float32; do
  taskset -c 0-3 julia --project=/tmp/pfw-closeout-amd --threads=4,0 \
    benchmark/gpu_ace/run.jl --preset full --backend amd --models tial,ti \
    --precision "$precision" --strategy auto --trajectory false --sizes 12,24 \
    --data "$data" --samples 5 --seconds 60 --output "$out/amd-$precision.toml"
done
for precision in Float64 Float32; do
  taskset -c 0-3 julia --project=/tmp/pfw-closeout-amd --threads=4,0 \
    benchmark/gpu_ace/run.jl --preset full --backend amd --models tialv \
    --precision "$precision" --strategy staged --batch-size 4096 --trajectory false \
    --sizes 12,24 --data "$data" --samples 3 --seconds 90 --output "$out/amd-alloy-$precision.toml"
done
taskset -c 0-3 julia --project=/tmp/pfw-closeout-amd --threads=4,0 \
  benchmark/gpu_ace/run.jl --preset full --backend amd --models tialv \
  --precision Float32 --strategy staged --batch-size 3456 --trajectory false \
  --sizes 24 --data "$data" --samples 3 --seconds 90 --output "$out/amd-alloy-Float32-large.toml"
```

The live May30 comparison can be reproduced with its existing pinned package
setup. It reloads the supplied fitted checkpoint and measures combined
owning E/F/V. It does not refit the model.

```bash
mkdir -p /tmp/pfw-closeout-may30
julia --project=/tmp/pfw-closeout-may30 benchmark/cpu_ace/may30_setup.jl
PFW_MAY30_SAMPLES=3 PFW_MAY30_SECONDS=60 PFW_MAY30_SIZES=4,12 \
  taskset -c 8 julia --project=/tmp/pfw-closeout-may30 --threads=1,0 \
    benchmark/cpu_ace/may30.jl /tmp/pfw-closeout-may30-results
```
