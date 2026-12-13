# CPU MACE FP32 on the Ryzen 9 9950X

Direct-radial FP32 met the interaction-energy, nearby energy-difference and
force targets on all tested geometries. It exceeded the virial targets on
the 2,112-atom dimer grid and MP-0b3 compressed Cu. Diamond and both water
configurations met the virial targets. Public API results matched the
shared prepared graph results at both precisions.

The run started on branch `MACE_fp32` at PR #28's merge,
`ad74afdd03be1eebdf958dae669bd7073e748498`. The tracked tree was clean,
and the supplied milestone instructions were untracked. Timings use the same
released MP-0 Medium checkpoint, direct radial networks, density replay,
one Julia thread and one OpenBLAS thread on logical CPU 2. The separate
starting-checkout run used the same pin and three samples per request.
The matched run warms each request and boundary before recording three
samples. [Run metadata](run.toml) · [Starting FP64 samples](starting-fp64.toml) ·
[Reproduction commands](reproduce.md)

## Accuracy

The [milestone targets](targets.toml) were set before running FP32.
The interaction-energy target is 0.1 meV/atom, and the nearby
energy-difference target is 0.5 meV. The force targets are 0.1 meV/Å RMS
and 0.5 meV/Å maximum. Virial targets are 5 meV RMS and 20 meV maximum
per tensor component, with a larger absolute budget for the extensive
reduction. Errors are computed in FP64 from the returned results.

| Fixture | Interaction eV/atom | Force RMS eV/Å | Force max eV/Å | Virial RMS eV | Virial max eV |
|---|---:|---:|---:|---:|---:|
| MP-0 Medium diamond64 | 3.68e-7 | 2.78e-6 | 1.28e-5 | 2.06e-4 | 3.93e-4 |
| MP-0 Medium water0000 | 2.30e-8 | 1.22e-6 | 4.97e-6 | 9.54e-4 | 2.22e-3 |
| MP-0 Medium water0000 displaced | 1.88e-8 | 1.22e-6 | 5.22e-6 | 9.79e-4 | 2.47e-3 |
| MP-0 Medium dimers2112 | 1.10e-6 | 1.05e-7 | 1.81e-7 | **8.86e-2** | **2.66e-1** |
| MP-0b3 Medium compressed Cu | 8.39e-7 | 3.46e-7 | 1.25e-6 | **9.67e-2** | **1.68e-1** |

| Fixture | Signed total error eV | Signed reference error eV | Signed interaction error eV |
|---|---:|---:|---:|
| Diamond | −3.54e-5 | −7.99e-5 | +2.35e-5 |
| Water | −5.55e-4 | −5.93e-4 | −1.53e-5 |
| Displaced water | −6.39e-4 | −5.93e-4 | −1.25e-5 |
| Dimer grid | −2.52e-3 | −4.83e-3 | +2.31e-3 |
| Compressed Cu | −2.48e-4 | −4.82e-5 | −2.15e-4 |

The nearby water displacement changes the FP64 energy by −6.019 meV.
The FP32 error in this difference is 0.0849 meV for the returned total
and 0.00283 meV for the interaction term. The atomic-reference term
cancels within each precision for this configuration pair. The totals
round when the reference and interaction energies are added. The raw
data include the rounding residual and both energy terms.
[Accuracy samples](accuracy.toml)

The supported checkpoints use bias-free dense stages and an explicit
energy shift. Conversion copies the shift, the sparse contraction
coefficients and the optional Agnesi and ZBL data along with the weights.

The FP64 neighbor geometry supplies topology and periodic shifts. The
executor forms each full displacement in FP64 before rounding it to the
model type, including the displacement used in the virial outer product.
The public graph uses the model's cutoff, which can move by its rounding
error when converted. The tested checkpoints use an exactly representable
6 Å cutoff. All public graph memberships matched across precisions,
including the displaced water configuration, and the fixed-topology
comparison returned the same outputs as independently prepared public
graphs. Diamond, water, dimers, and Cu had 10,010, 50,006, 2,112, and 22,016
directed edges, respectively.

## Matched timings

Seconds are medians with observed minimum and maximum in brackets. E requests
energy, EF adds forces, and EFV adds the configurational virial. The two
matched columns use the precision-enabled checkout. The starting column
uses the archived PR #28 merge. Speedup divides the matched FP64 median by
the matched FP32 median.

| Fixture | Boundary | Request | Starting FP64 s | Matched FP64 s | Matched FP32 s | Speedup |
|---|---|---|---:|---:|---:|---:|
| diamond64 | public | E | 0.153 [0.152–0.154] | 0.163 [0.162–0.163] | 0.130 [0.130–0.131] | 1.25× |
| diamond64 | public | EF | 0.617 [0.614–0.617] | 0.642 [0.640–0.651] | 0.488 [0.487–0.493] | 1.31× |
| diamond64 | public | EFV | 0.615 [0.615–0.616] | 0.759 [0.746–0.760] | 0.489 [0.488–0.491] | 1.55× |
| diamond64 | prepared | E | 0.153 [0.152–0.154] | 0.162 [0.161–0.162] | 0.129 [0.129–0.130] | 1.25× |
| diamond64 | prepared | EF | 0.612 [0.611–0.613] | 0.646 [0.637–0.670] | 0.493 [0.491–0.496] | 1.31× |
| diamond64 | prepared | EFV | 0.614 [0.614–0.615] | 0.640 [0.639–0.640] | 0.488 [0.486–0.495] | 1.31× |
| water0000 | public | E | 0.984 [0.978–0.994] | 1.508 [1.421–1.545] | 0.822 [0.820–0.832] | 1.84× |
| water0000 | public | EF | 4.802 [3.990–4.809] | 3.817 [3.800–3.827] | 3.013 [3.013–3.031] | 1.27× |
| water0000 | public | EFV | 3.768 [3.749–3.772] | 3.808 [3.808–4.252] | 3.038 [3.022–3.077] | 1.25× |
| water0000 | prepared | E | 0.973 [0.971–0.982] | 1.493 [1.490–1.496] | 0.816 [0.816–0.818] | 1.83× |
| water0000 | prepared | EF | 4.232 [3.782–4.476] | 4.782 [3.826–4.974] | 3.022 [3.010–3.025] | 1.58× |
| water0000 | prepared | EFV | 4.155 [3.762–4.801] | 4.532 [4.026–4.886] | 3.031 [3.009–3.050] | 1.50× |
| dimers2112 | public | E | 1.764 [1.516–1.770] | 1.842 [1.835–1.847] | 1.263 [1.251–1.277] | 1.46× |
| dimers2112 | public | EF | 5.772 [5.689–5.810] | 4.374 [4.350–5.375] | 4.056 [4.055–4.132] | 1.08× |
| dimers2112 | public | EFV | 4.320 [4.306–4.327] | 5.712 [5.673–5.737] | 4.085 [4.069–4.094] | 1.40× |
| dimers2112 | prepared | E | 1.393 [1.382–1.726] | 1.810 [1.797–1.826] | 1.249 [1.248–1.260] | 1.45× |
| dimers2112 | prepared | EF | 4.312 [4.243–4.357] | 4.537 [4.457–5.262] | 4.124 [4.071–4.142] | 1.10× |
| dimers2112 | prepared | EFV | 5.082 [4.329–5.684] | 4.357 [4.332–4.366] | 4.119 [4.053–4.155] | 1.06× |

The matched speedups ranged from 1.06× to 1.84×. No request reached 2×.
The largest FP64 median increase between the fresh archive run and the
matched run was 1.53× for prepared water energy. The FP64 public EF and
EFV medians on the dimer grid also moved in opposite directions between
runs. The speedups are ratios from the same precision-enabled process,
with the archived measurements shown separately to expose this variation. [All timing and allocation samples](timing.toml)

Warm conversion of MP-0 Medium allocated 18.94 MB across 267
GC-visible allocations and took 2.79 ms [2.72–2.83 ms]. The first
conversion call took 0.924 s. Conversion and compilation are
outside the latency samples.

## Workspace and allocations

Workspace sizes use `Base.summarysize` on a warmed EFV workspace. These
sizes include FP64 graph storage and published site features. Projection
and density sizes below count scalar array payloads. Replay retains zero
per-atom density buffers. The density column gives the size a full
per-atom slice would occupy in each of the two layers.

| Fixture | Scalar | EFV public allocated MB / allocations | Workspace MB | Species projections KiB | Atom projections KiB | Projection KiB/atom | Density KiB/atom/layer |
|---|---|---:|---:|---:|---:|---:|---:|
| diamond64 | Float64 | 1.44 / 6,119 | 1.85 | 89.0 | 256.0 | 4.0 | 16 / 16 |
| diamond64 | Float32 | 0.88 / 5,969 | 1.51 | 44.5 | 128.0 | 2.0 | 8 / 8 |
| water0000 | Float64 | 9.39 / 41,482 | 11.30 | 89.0 | 2652.0 | 4.0 | 16 / 16 |
| water0000 | Float32 | 6.00 / 40,134 | 8.20 | 44.5 | 1326.0 | 2.0 | 8 / 8 |
| dimers2112 | Float64 | 29.03 / 137,008 | 24.41 | 89.0 | 8448.0 | 4.0 | 16 / 16 |
| dimers2112 | Float32 | 18.81 / 132,762 | 14.64 | 44.5 | 4224.0 | 2.0 | 8 / 8 |

## Sender projections and stage timing

The projection ablation is a separate warmed EFV series. The density
replay times instrument the two reverse layer aggregations on prepared
geometry. Zero retained density applies to every row.

| Fixture | Scalar | Projection layers | Public EFV s | Prepared EFV s | Reverse replay L1 / L2 ms |
|---|---|---|---:|---:|---:|
| diamond64 | Float64 | 1 | 0.815 [0.734–0.817] | 0.818 [0.816–0.819] | 31.0 / 118.7 |
| diamond64 | Float64 | 1 + 2 | 0.625 [0.621–0.627] | 0.626 [0.625–0.628] | 31.3 / 86.0 |
| diamond64 | Float32 | 1 | 0.510 [0.509–0.515] | 0.508 [0.508–0.509] | 23.4 / 74.7 |
| diamond64 | Float32 | 1 + 2 | 0.472 [0.471–0.472] | 0.473 [0.473–0.473] | 23.2 / 62.8 |
| dimers2112 | Float64 | 1 | 4.949 [4.717–5.627] | 5.323 [4.459–5.492] | 26.6 / 79.8 |
| dimers2112 | Float64 | 1 + 2 | 5.578 [5.220–5.708] | 5.376 [4.336–5.748] | 27.5 / 73.0 |
| dimers2112 | Float32 | 1 | 4.154 [4.069–4.158] | 4.164 [4.153–4.166] | 15.9 / 40.8 |
| dimers2112 | Float32 | 1 + 2 | 4.063 [4.048–4.078] | 4.099 [4.023–4.137] | 15.3 / 38.1 |

Adding layer 2 projections reduced diamond public EFV latency by 23% in
FP64 and 7% in FP32, with disjoint sample ranges in both cases. On the
dimer grid the FP64 public median rose by 13%, with overlapping ranges
and little movement in the prepared median. The FP32 public median fell
by 2%, and the public sample ranges overlap slightly. The prepared FP32
samples showed a small benefit from layer 2. The reduction in sparse
projection payload from 8.25 MiB to 4.125 MiB coincided with a shift
from a possible public penalty to a small possible public benefit.

The table below uses 1 ms public EFV stack samples with both projection
layers. Estimated stage times scale the sample fractions to an
unprofiled call. Radial MLP includes forward, reverse recomputation and
adjoint samples. Forward aggregation uses the message-aggregation
classification. Pullback includes the reverse and adjoint categories,
so its total includes reverse radial samples already counted in the
radial column. Diamond and dimers were sampled on logical CPU 2. Water was
sampled separately with both precisions on logical CPU 10.
[Water profiles](water-profile.toml)

| Fixture | Scalar | Radial MLP s | Forward aggregation s | Pullback s | Profiled / unprofiled wall time |
|---|---|---:|---:|---:|---:|
| diamond64 | Float64 | 0.293 | 0.041 | 0.482 | 1.00× |
| diamond64 | Float32 | 0.153 | 0.050 | 0.350 | 1.03× |
| water0000 | Float64 | 1.528 | 0.244 | 3.698 | 1.02× |
| water0000 | Float32 | 0.862 | 0.241 | 2.325 | 1.02× |
| dimers2112 | Float64 | 0.073 | 0.077 | 3.917 | 1.02× |
| dimers2112 | Float32 | 0.051 | 0.048 | 2.836 | 1.03× |

## Mixed-precision virial diagnostic

On logical CPU 10, both variants used the same prepared EFV routine
and graph. In the mixed variant, FP32 edge outer products are added
to a nine-component FP64 virial accumulator. Energy and forces retain
their FP32 results. Both failed homogeneous cases meet the original
targets with this change, which locates the dominant error in the
virial sum. The dimer median increased by 0.5%, and the Cu sample
spreads overlap. This was a benchmark-only configuration. [Mixed-precision samples](virial.toml)

| Fixture | Virial accumulator | Virial RMS eV | Virial max eV | Prepared EFV s |
|---|---|---:|---:|---:|
| dimers2112 | FP32 | 0.0886 | 0.266 | 4.290 [4.280–4.291] |
| dimers2112 | FP64 | 0.000401 | 0.0012 | 4.310 [4.305–4.311] |
| cu_compressed | FP32 | 0.0967 | 0.168 | 1.414 [1.411–1.414] |
| cu_compressed | FP64 | 0.00136 | 0.00236 | 1.413 [1.407–1.417] |

## Regression checks

The 346 MACE assertions passed on Julia 1.13.5 and 1.10.14. Coverage includes
native FP32 models, explicit conversion, typed workspaces and derivatives,
periodic multispecies geometry, public and prepared calls, and FP64 splines.
A separate AtomsSystems water smoke check passed repeated and individual
energy, force and virial calls with FP64 input coordinates and cell vectors.
OFF23 ethanol and periodic checks passed 631 and 142 assertions.
Foundation checks passed 52, 52 and 71 assertions for MP-0 Small,
MP-0 Medium and MP-0b3 Medium. The new FP64 path matched fresh
PR #28 snapshots exactly for total energy, interaction energy, all
forces and the virial on the three timing fixtures and compressed Cu.
[Validation logs](validation/)
