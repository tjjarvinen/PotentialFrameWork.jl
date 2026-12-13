# CPU MACE FP64 optimization on the Ryzen 9 9950X

The fresh run started at `68283c39856bb11203b3d3b5c6d97fdcf5053707`.
The supplied optimization instructions were untracked and the tracked
worktree was clean. The historical comparison is the original PR #27 run.
The tables below use new measurements with the released HDF5 models and
regenerated Torch references. [Run metadata](run.json)

Timing processes used Julia 1.13.5, OpenBLAS with one BLAS thread, one
Julia thread and one pinned logical CPU. Each public call rebuilt the full
directed graph. Prepared measurements reused a static graph and recomputed
all requested outputs. Three wall-time samples followed one warmup for each
request and boundary. The primary table uses logical CPU 2. Compare rows
within each affinity group. [Reproduction commands](../../README.md#reproduce-the-measurements)

## Correctness

All 291 MACE assertions passed on Julia 1.13.5 and 1.10.14. The
regressions exercise exact and spline public calls, cache-policy
changes, failed spline conversion, active-edge distance bounds, frozen
weight ownership, and centered Cartesian and strain differences.
The OFF23 ethanol and periodic validators passed 631 and 142 checks.
The foundation validators passed 52, 52 and 71 checks for MP-0 Small,
MP-0 Medium and MP-0b3 Medium. Numerical outputs matched the starting
checkout on both Small benchmark fixtures, three Medium static structures
and the 2,112-atom dimer grid, and both MP-0b3 structures. Total and
interaction energies agreed exactly. The largest force and virial
component differences were 5.33e-15 eV/Å and 4.55e-13 eV.

The MP-0 Medium cap tests retained 67,108,864 bytes for both layers at
2,048 atoms and 33,570,816 bytes for one layer at 2,049 atoms. They
retained one layer at 4,096 atoms and none at 4,097. Public calls on the
same workspace at 2,048, 2,050 and 2,048 atoms matched replay exactly
for energy, forces and virial. MP-0b3 retained 67,108,848 bytes for its
second layer at 4,094 atoms and none at 4,095. Its first layer always
replayed. [Verification logs](validation/)

The Medium checkpoint spline position and strain finite-difference errors
on diamond64 were 2.73e-9 and 4.11e-9 eV. Its validation domain was
[1.2, 6.0] Å and carbon. An out-of-domain species was rejected.
[Finite differences](validation/fd-medium.log)

## Matched public requests

Times are median seconds with the observed minimum and maximum in brackets. E, EF and EFV request energy, energy and forces, and energy, forces and virial, respectively. The sample-level files also contain the matched prepared times and allocation counts.

| Medium, core 2 | Configuration | E | EF | EFV |
|---|---|---:|---:|---:|
| diamond64 | Starting exact | 0.236 [0.231–0.236] | 0.860 [0.859–0.870] | 0.857 [0.855–0.863] |
| diamond64 | Optimized exact | 0.194 [0.193–0.195] | 0.740 [0.738–0.741] | 0.734 [0.734–0.734] |
| water0000 | Starting exact | 1.555 [1.552–1.557] | 5.695 [5.542–5.699] | 5.743 [5.740–5.761] |
| water0000 | Optimized exact | 1.374 [1.369–1.377] | 4.995 [4.914–5.014] | 4.922 [4.898–4.971] |
| cu_compressed | Starting exact | 0.679 [0.675–0.683] | 2.442 [2.420–2.457] | 2.394 [2.375–2.421] |
| cu_compressed | Optimized exact | 0.571 [0.569–0.573] | 2.068 [2.056–2.111] | 2.036 [2.026–2.059] |

The starting and optimized processes peaked at 1,016 and 1,307 MiB RSS, respectively. These peaks include Julia compilation, model loading, validation and evaluation. The optimized Medium workspace on diamond64 retained 91,136 bytes of species projections and 262,144 bytes of atom projections. [Focused samples](measurements/focused/) · [Process measurements](measurements/process.json)

## Ablation and cache policy

Diamond64 uses 1 MiB per density layer. The separate replay samples time the aggregation inside each reverse layer. A zero indicates that the reverse layer used its retained density.

| MP-0 Medium diamond64, core 2 | Public EFV s | Replay L1 / L2 ms | Density MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|
| Legacy controls | 0.864 [0.862–0.866] | 39.4 / 118.8 | 0.00 | 1,230 |
| SiLU slopes only | 0.858 [0.853–0.862] | 40.5 / 119.7 | 0.00 | 1,232 |
| SiLU + layer 1 projection | 0.816 [0.815–0.817] | 31.2 / 114.5 | 0.00 | 1,349 |
| SiLU + layer 2 projection | 0.761 [0.759–0.768] | 40.2 / 80.9 | 0.00 | 1,349 |
| SiLU + both projections | 0.680 [0.611–0.717] | 31.3 / 80.0 | 0.00 | 1,303 |
| Exact + cache layer 1 | 0.702 [0.698–0.709] | 0.0 / 81.7 | 1.00 | 1,337 |
| Exact + cache layer 2 | 0.654 [0.651–0.654] | 31.8 / 0.0 | 1.00 | 1,355 |
| Exact + cache layers 1 and 2 | 0.612 [0.609–0.614] | 0.0 / 0.0 | 2.00 | 1,255 |
| Spline + replay | 0.612 [0.610–0.617] | 23.6 / 79.2 | 0.00 | 1,771 |
| Spline + cache layers 1 and 2 | 0.395 [0.395–0.398] | 0.0 / 0.0 | 2.00 | 1,767 |

The SiLU factor payload is 1,536 bytes per layer for three 64-unit activations. After warmup, the isolated 1,000-edge pullback allocated zero bytes for either setting. [Allocation check](validation/radial-alloc.log)

| MP-0 Medium dimers2112, core 12 | Public EFV s | Projection MiB | Density MiB | Peak RSS MiB |
|---|---:|---:|---:|---:|
| Starting exact | 6.406 [6.330–6.442] | 0.00 | 0.00 | 1,055 |
| Optimized exact | 4.883 [4.760–4.889] | 8.34 | 0.00 | 1,298 |
| Cache layer 1, view experiment | 7.565 [7.412–7.633] | 8.34 | 33.00 | 1,308 |
| Cache layer 1, scratch copy | 6.050 [6.026–6.067] | 8.34 | 33.00 | 1,374 |
| Repeat, layer 1 projection | 6.083 [5.446–6.175] | 0.09 | 0.00 | 1,285 |
| Repeat, both projections | 6.322 [6.121–6.326] | 8.34 | 0.00 | 1,267 |

The dimer grid has one directed edge per atom, 2,112 atoms and 2,112 edges. The 8.25 MiB atom projection buffer and retained density put more pressure on the working set. Reading saved densities through views slowed this case. Restoring to the existing contiguous scratch matrix reduced the regression, and replay was still faster. The cache request was layers (1, 2), with layer 1 fitting the 64 MiB cap. On the layer-2 projection repeat, retaining this layer’s 8.25 MiB buffer slowed the low-degree case by 4%. The small dense diamond case showed a gain from layer-2 projections. [Working-set samples](measurements/quick/)

## Spline conversion and throughput

The default radial gates for these runs were 1e-9 for sampled effective radial values and 2e-6 per Å for sampled analytic distance derivatives. Accepted structural gates use 2e-8 eV for total energy and 3e-9 absolute plus 2e-11 relative for interaction, forces and configurational virial. The tables store one map per layer for MP-0. MP-0b3 shares maps where the Agnesi radius sums are identical.

| Checkpoint/domain | Layer grids | Table MiB | Conversion s | Compilation s in conversion | Peak RSS MiB |
|---|---|---:|---:|---:|---:|
| Small, diamond64 and Cu | 7213 / 5118 | 192.92 | 18.99 | 13.74 | 1,517 |
| Medium, diamond64, 1.2–6 Å | 6603 / 8772 | 446.12 | 19.36 | 13.16 | 1,771 |
| Medium, diamond64, water and Cu, 0.65–6 Å | 12710 / 15539 | 806.08 | 51.03 | 14.88 | 2,232 |
| MP-0b3, compressed Cu | 1832 / 1455 | 85.57 | 21.11 | 14.47 | 1,539 |
| MP-0b3, Ti–Al–V and compressed Cu, 1.8–6 Å | 1060–2040 (10 maps) / 826–1437 (10 maps) | 593.57 | 32.61 | 14.19 | 2,656 |

Conversion time is the cold conversion call including compilation, exact structural baselines and candidate validation. The steady-state runs exclude conversion and compile a warm call at every request boundary. The radial and per-structure error maxima, checkpoint fingerprints, species domains and interval counts are in each spline TOML file.

| Public EFV | Exact replay s | Exact cached s | Spline replay s | Spline cached s |
|---|---:|---:|---:|---:|
| Small diamond64, core 4 | 0.297 [0.297–0.297] | — | 0.172 [0.171–0.173] | — |
| Small Cu reference, core 4 | 0.661 [0.659–0.661] | — | 0.339 [0.339–0.341] | — |
| Medium diamond64, core 8 | 0.782 [0.781–0.810] | — | 0.511 [0.504–0.517] | 0.537 [0.537–0.541] |
| Medium water0000, core 8 | 5.358 [5.324–5.409] | — | 3.230 [3.186–3.280] | 2.934 [2.933–2.972] |
| Medium compressed Cu, core 8 | 1.736 [1.730–1.757] | — | 1.137 [1.128–1.144] | 1.506 [1.487–1.527] |
| MP-0b3 compressed Cu, core 8 | 1.779 [1.739–1.788] | 1.590 [1.589–1.613] | 1.223 [1.218–1.228] | 1.120 [1.113–1.140] |
| MP-0b3 Ti–Al–V, core 14 | 1.329 [1.319–1.332] | — | 1.038 [1.030–1.040] | — |
| MP-0b3 compressed Cu, core 14 | 1.758 [1.750–1.761] | — | 1.207 [1.207–1.214] | — |

The initial uniform Small fit hit 512 MiB at 8,192 intervals. Its maximum slope error was 9.02e-5 per Å against the requested 2e-10 per Å. Adaptive refinement also hit that memory ceiling with the tighter 1e-8 slope target. The adaptive Small run above passed the subsequent specified radial and structural targets. [Failed small fits](experiments/)

The broad Medium fit passed the radial gate and exhausted the default 512 MiB candidate cap during structural refinement. At the final rejected grid the compressed Cu virial absolute error reached 2.01e-6 eV. The explicit 1 GiB limit allowed it to meet all three structural gates. The accepted table is 845,233,464 bytes. The narrower diamond-only domain fit within 512 MiB. [Medium cap failure](measurements/focused/spline-focus.log)

The broad MP-0b3 [0.65, 6] Å fit for Ti–Al–V and compressed Cu failed the structural gate within its 1 GiB and 20-refinement limits. Narrowing the lower bound to 1.8 Å passed both fixtures using 10 maps per layer over four species. The compressed-Cu-only fit also passed with a 0.65 Å lower bound. [MP-0b3 broad-domain limit](measurements/extra-splines/0b3-spline.log)

## Full exact suite

The fresh starting and optimized exact runs on logical CPU 10 cover every configured model/fixture pair with public and prepared E, EF and EFV samples. The focused core-2 run is the primary comparison because several full-run cases showed larger run-to-run variation. The optimized public EFV call on water0500 took 5.197 s versus 4.804 s in the starting run.

| Checkpoint | Fixture | Starting public EFV s | Optimized public EFV s |
|---|---|---:|---:|
| small | diamond64 | 0.747 [0.746–0.748] | 0.307 [0.305–0.307] |
| small | cu_reference | 1.635 [1.625–1.639] | 0.676 [0.671–0.678] |
| medium | diamond64 | 1.837 [1.830–1.838] | 0.778 [0.777–0.799] |
| medium | diamond216 | 3.078 [3.075–3.079] | 2.657 [2.482–2.752] |
| medium | diamond512 | 7.386 [7.378–7.405] | 6.300 [6.274–6.361] |
| medium | water0000 | 5.881 [5.840–5.987] | 5.298 [4.879–5.327] |
| medium | water0500 | 4.804 [4.803–4.815] | 5.197 [4.394–5.297] |
| medium | tialv | 1.482 [1.465–1.483] | 1.281 [1.277–1.289] |
| medium | cu_expanded | 1.496 [1.486–1.508] | 1.278 [1.277–1.287] |
| medium | cu_reference | 1.931 [1.928–1.942] | 1.621 [1.610–1.631] |
| medium | cu_compressed | 2.556 [2.542–2.569] | 1.719 [1.715–1.729] |
| 0b3 | tialv | 1.562 [1.542–1.586] | 1.259 [1.248–1.261] |
| 0b3 | cu_compressed | 2.142 [2.127–2.156] | 1.684 [1.679–1.690] |

[Starting suite](measurements/baseline/) · [Optimized suite](measurements/matrix/)

The full Medium spline parity run passed all 9 fixtures with seven species over [0.65, 6] Å. It used 984.08 MiB in table payloads and converted in 122.55 s, including 13.86 s of compilation. The maximum absolute errors against Torch were 1.86e-11 eV for total energy, 2.96e-12 eV for interaction energy, 3.55e-10 eV/Å per force component and 7.11e-09 eV per virial component. Steady-state Medium spline timing used the three-fixture subset. [Full Medium spline parity](measurements/extra-splines/medium-spline-suite.toml)

## Recommendations

Use optimized exact FP64 with replay for routine calls. For repeated dense evaluations under a tight density budget, test layer 2 first. On diamond64 it saved more replay time per byte than layer 1. Keep replay for sparse systems like dimers2112. The value of caching with splines depends on the fixture. Use splines for repeated evaluations on a frozen checkpoint when the validated domain covers the workload and conversion time and table RSS are acceptable.
