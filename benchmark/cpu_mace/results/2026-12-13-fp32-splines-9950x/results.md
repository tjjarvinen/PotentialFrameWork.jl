# CPU MACE FP32 splines on the Ryzen 9 9950X

The run started on branch `MACE_fp32-splines` at PR #29, commit `7560afb161b9f545e029a3353252081f33b20ff0`. The supplied instructions were the only untracked file. The matched series ran each backend on logical CPU 10 with one evaluation thread and one BLAS thread where applicable. Every public call rebuilt the directed periodic graph and recomputed energy, forces and virial. PFW used both sender projections and density replay with zero retained density. ASE virials used `−volume × stress`. [Environment](run.json) · [Reproduction commands](reproduce.md) · [Unchanged PR #29 targets](targets.toml)

The FP32 spline met the accuracy targets on all three timing fixtures. It ran 1.33× faster than direct FP32 on diamond64 and 1.24× faster on water. Direct FP32 compressed Cu missed the virial target, so that comparison has no speedup ratio. Relative to FP64 splines, FP32 improved public median latency by 1.25× on diamond and 1.19× on water, with nearly identical medians on Cu. All PFW public and prepared results agreed exactly on the same image graphs. [PFW raw timings and errors](pfw.toml)

The Symmetrix native FP32 route met all three timing-fixture targets and the water-displacement target. Its public medians were 0.325 s below PFW on diamond, 2.215 s below on water and 1.029 s below on Cu. Stock Torch-MACE FP32 met the diamond and water targets and missed the public Cu virial RMS target. Both prepared Torch edge-force reductions passed on Cu. [Symmetrix FP32 raw results](symmetrix-float32.json) · [Torch FP32 raw results](torch-fp32.json)

PFW's primary FP32 fit sampled the released MP-0 Medium FP64 radial networks and their analytic slopes across `[0.65, 6.0] Å` for H, C, O and Cu. A checkpoint-specific fit used absolute radial gates of `1.2e-4` for values and `3.5e-3 Å⁻¹` for slopes. Medium's short-range radial slopes exceed 2,000 per Å in the sampled output channels. At 0.65 Å, converting the query radius to FP32 alone changed layer-1 outputs and slopes by up to `5.61e-5` and `2.32e-4 Å⁻¹`. The initial `5e-6 / 8e-5 Å⁻¹` fit exhausted 20 refinements with maxima `9.33e-5 / 2.94e-3 Å⁻¹`. A `1.2e-4 / 8e-4 Å⁻¹` retry also hit its limit, with maxima `9.84e-5 / 2.99e-3 Å⁻¹`. All structure-level gates stayed fixed. The successful FP32 build used diamond64 for its required fit-time structure check, then measured water, displaced water, Cu and dimers independently. The FP64 fit kept the original radial and structure gates and used diamond64, water and Cu at build time. [Original failure](validation/initial-fit.log) · [Tighter-slope retry](validation/tighter-slope-fit.log) · [Radius-rounding probes](validation/radius-rounding.log)

Symmetrix-XL 0.2.0 used the x86-64-v3 CPU/OpenMP wheel, native ABI 1, the `direct` route and the `capacity` profile with zero skin. The compact exporter promoted the model to FP64 and ran with Torch's default dtype explicitly set to FP64 for both exports. The native evaluator reported four or eight bytes per scalar as requested. The pinned source shows R0 and both R1 coefficient views use that scalar type, with interval selection in FP64. The table byte estimates are the live coefficient payload for the active composition, derived from those view extents. They exclude temporary fitting arrays, projection matrices, and native allocator overhead. The FP32 smoke run with 256 grid points missed the structure targets on diamond64 and water. The matched FP32 series uses 2,048 points. The regenerated FP64 baseline uses 65,536. [PyPI CPU release](https://pypi.org/project/symmetrix-xl/0.2.0/) · [Pinned native table construction](https://github.com/bonan-group/symmetrix-xl/blob/72f85389b419c655d12f7b9f4911b7f948cf86c5/libsymmetrix/source/mace_kokkos_factorized_lifecycle.cpp#L4420) · [256-point smoke data](symmetrix-fp32-256-diagnostic.json)

The Julia MACE suite passed 553 assertions on Julia 1.13.5 and 1.10.14, including all 50 existing FP64 optimization and spline checks. The new tests cover typed and inferred precision, source-specific knot values, analytic slopes around knots and cutoffs, frozen weights, the public AtomsCalculators entry points, and species, distance, interval and payload guards. The MP-0 Medium FP64 spline finite differences matched to `2.73e-9 eV` in position and `4.11e-9 eV` in strain. The OFF23 validators passed 631 and 142 checks. MP-0 Small, MP-0 Medium and MP-0b3 Medium passed 52, 52 and 71 foundation checks. [Validation logs](validation/)

The same-knot diagnostic rebuilt FP64 polynomials on the stored FP32 grid and verified that rounding the FP64 coefficients reproduced the stored FP32 coefficients. On the three timing fixtures, changing table and model arithmetic precision on that grid moved force RMS by 0.00026–0.0031 meV/Å and virial RMS by 0.24–1.35 meV. On the dimer grid, the coarse FP64 grid alone gave 6.59 meV RMS virial error against direct FP64. The homogeneous FP32 spline gave 88.25 meV RMS. The FP64 accumulator reduced it to 7.37 meV RMS and 22.10 meV maximum, still outside both virial targets. This repeated bond length exposes a coherent spline error after the accumulation error is reduced.

Symmetrix's FP32 execution plan reports FP64 accumulation, and the native stress reduction uses double geometry and a double accumulator. The latency gap to that route is given in seconds. A homogeneous-FP32 Symmetrix ratio is unavailable for this configuration. [Pinned native stress reduction](https://github.com/bonan-group/symmetrix-xl/blob/72f85389b419c655d12f7b9f4911b7f948cf86c5/libsymmetrix/source/mace_kokkos_evaluate.cpp#L175)

The separate PFW cold diagnostic recorded 2.42 s for model load, including 2.33 s of compilation, and 8.75 s for the first public direct FP64 diamond request, including 8.01 s of compilation. [Cold diagnostic](cold-direct-fp64.toml)

The regenerated Symmetrix FP64 baseline also passed the historical FP64 parity gates on all three matched fixtures and displaced water. All external public graphs matched the direct PFW FP64 image keys. The raw files include full energies, nearby differences, precision and execution-plan metadata, and sample-level timing. [Symmetrix FP64 raw results](symmetrix-float64.json)

## Warm public energy, forces and virial

Times are median seconds, with minimum and maximum in brackets. Each row has three samples. A † marks a failed numerical target.

| Configuration | Diamond64 | Water0000 | Compressed Cu |
|---|---:|---:|---:|
| PFW direct FP64 | 0.658 [0.653–0.658] | 3.986 [3.978–4.015] | 1.677 [1.672–1.689] |
| PFW direct FP32 | 0.500 [0.498–0.501] | 3.198 [3.188–3.198] | 1.394 [1.393–1.397] † |
| PFW spline FP64 | 0.469 [0.468–0.470] | 3.064 [3.061–3.071] | 1.121 [1.117–1.123] |
| PFW spline FP32 from FP64 | 0.376 [0.374–0.376] | 2.575 [2.563–2.584] | 1.116 [1.109–1.121] |
| Torch-MACE direct FP32 | 1.031 [1.031–1.071] | 7.397 [7.379–7.483] | 3.049 [3.041–3.067] † |
| Symmetrix-XL spline FP32 | 0.051 [0.051–0.051] | 0.361 [0.360–0.362] | 0.088 [0.087–0.088] |
| Symmetrix-XL spline FP64 | 0.137 [0.137–0.137] | 0.736 [0.735–0.737] | 0.155 [0.154–0.155] |

| Fixture | PFW FP32 direct / FP32 spline | PFW FP64 spline / FP32 spline | PFW FP32 spline minus Symmetrix native FP32 route (s) |
|---|---:|---:|---:|
| diamond64 | 1.33× | 1.25× | 0.325 |
| water0000 | 1.24× | 1.19× | 2.215 |
| cu_compressed | — | 1.00× | 1.029 |

## Accuracy against direct PFW FP64

Force and virial columns give RMS / maximum component errors. Total and interaction energies in eV are in the raw rows for both calculations. All differences use FP64.

| Fixture | Configuration | Δ total (meV) | Absolute Δ interaction (meV/atom) | Force (meV/Å) | Virial (meV) | Gate |
|---|---|---:|---:|---:|---:|---|
| diamond64 | PFW direct FP32 | -0.03538 | 0.0003677 | 0.002776 / 0.01277 | 0.2062 / 0.393 | Pass |
| diamond64 | PFW spline FP64 | 0 | 5.829e-13 | 7.506e-08 / 2.231e-07 | 5.882e-07 / 9.735e-07 | Pass |
| diamond64 | PFW spline FP32 from FP64 | -0.09642 | 5.473e-05 | 0.01211 / 0.03703 | 0.2881 / 0.5832 | Pass |
| diamond64 | Torch-MACE direct FP32 | -0.1575 | 0.0002321 | 0.005833 / 0.02333 | 0.0682 / 0.1345 | Pass |
| diamond64 | Symmetrix-XL spline FP32 | 0.01809 | 0.0002827 | 0.002581 / 0.01065 | 0.01204 / 0.02374 | Pass |
| diamond64 | Symmetrix-XL spline FP64 | 1.137e-10 | 1.832e-12 | 7.094e-08 / 2.637e-07 | 3.936e-07 / 5.221e-07 | Pass |
| diamond64 | PFW FP64 on the FP32 knots | -0.008698 | 0.0001359 | 0.01196 / 0.0353 | 0.1145 / 0.2163 | Pass |
| water0000 | PFW direct FP32 | -0.5545 | 2.305e-05 | 0.001218 / 0.00497 | 0.9537 / 2.216 | Pass |
| water0000 | PFW spline FP64 | -1.364e-09 | 2.009e-12 | 1.391e-08 / 6.343e-08 | 4.414e-07 / 1.112e-06 | Pass |
| water0000 | PFW spline FP32 from FP64 | -0.5545 | 2.88e-05 | 0.003419 / 0.02156 | 1.043 / 2.475 | Pass |
| water0000 | Torch-MACE direct FP32 | -6.658 | 5.176e-05 | 0.003596 / 0.04141 | 0.1094 / 0.2808 | Pass |
| water0000 | Symmetrix-XL spline FP32 | -0.03196 | 4.821e-05 | 0.001118 / 0.00378 | 0.1584 / 0.279 | Pass |
| water0000 | Symmetrix-XL spline FP64 | 9.095e-10 | 1.179e-12 | 1.071e-08 / 4.216e-08 | 1.285e-06 / 2.32e-06 | Pass |
| water0000 | PFW FP64 on the FP32 knots | -0.01373 | 2.071e-05 | 0.003246 / 0.02074 | 0.1097 / 0.1835 | Pass |
| cu_compressed | PFW direct FP32 | -0.1952 | 0.0005132 | 0.0003891 / 0.002027 | 11 / 19.09 | Fail |
| cu_compressed | PFW spline FP64 | 2.274e-10 | 9.576e-13 | 1.168e-12 / 3.753e-12 | 4.113e-06 / 7.124e-06 | Pass |
| cu_compressed | PFW spline FP32 from FP64 | 0.04891 | 0.0004702 | 0.0002552 / 0.0008598 | 1.782 / 3.246 | Pass |
| cu_compressed | Torch-MACE direct FP32 | -0.8666 | 0.001071 | 0.0003308 / 0.001364 | 11.63 / 20.97 | Fail |
| cu_compressed | Symmetrix-XL spline FP32 | 0.128 | 0.0004998 | 0.0001641 / 0.0006099 | 0.3019 / 0.5236 | Pass |
| cu_compressed | Symmetrix-XL spline FP64 | -6.821e-10 | 2.512e-12 | 1.26e-12 / 4.77e-12 | 4.149e-06 / 7.187e-06 | Pass |
| cu_compressed | MP-0b3 direct FP32 | -0.2478 | 0.0008392 | 0.0003456 / 0.001252 | 96.7 / 167.6 | Fail |
| cu_compressed | MP-0b3 spline FP32 | 0.4236 | 0.001783 | 0.0004294 / 0.001587 | 96.56 / 167.3 | Fail |
| cu_compressed | PFW FP64 on the FP32 knots | 0.09421 | 0.000368 | 1.39e-12 / 5.176e-12 | 0.4338 / 0.7514 | Pass |
| water0000_displaced | PFW direct FP32 | -0.6394 | 1.878e-05 | 0.001217 / 0.005216 | 0.9793 / 2.465 | Pass |
| water0000_displaced | PFW spline FP64 | -1.364e-09 | 1.865e-12 | 3.936e-08 / 9.224e-07 | 7.263e-07 / 1.29e-06 | Pass |
| water0000_displaced | PFW spline FP32 from FP64 | -0.6394 | 2.454e-05 | 0.003419 / 0.02096 | 1.038 / 2.603 | Pass |
| water0000_displaced | Torch-MACE direct FP32 | -6.743 | 4.91e-05 | 0.003779 / 0.04172 | 0.05031 / 0.09801 | Pass |
| water0000_displaced | Symmetrix-XL spline FP32 | -0.03513 | 5.299e-05 | 0.001123 / 0.004698 | 0.1585 / 0.2761 | Pass |
| water0000_displaced | Symmetrix-XL spline FP64 | 9.095e-10 | 1.35e-12 | 1.108e-08 / 8.052e-08 | 1.255e-06 / 2.293e-06 | Pass |
| water0000_displaced | PFW FP64 on the FP32 knots | -0.01374 | 2.073e-05 | 0.003245 / 0.02074 | 0.1122 / 0.1933 | Pass |
| dimers2112 | PFW direct FP32 | -2.521 | 0.001095 | 0.0001047 / 0.0001814 | 88.57 / 265.7 | Fail |
| dimers2112 | PFW spline FP64 | -2.437e-07 | 1.154e-10 | 3.327e-06 / 5.762e-06 | 0.003143 / 0.009429 | Pass |
| dimers2112 | PFW spline FP32 from FP64 | -2.521 | 0.001095 | 0.007538 / 0.01306 | 88.25 / 264.7 | Fail |
| dimers2112 | PFW FP64 on the FP32 knots | -0.01483 | 7.023e-06 | 0.006971 / 0.01207 | 6.588 / 19.76 | Fail |

| Water displacement configuration | Total Δ error (meV) | Interaction Δ error (meV) |
|---|---:|---:|
| PFW direct FP32 | 0.08491 | 0.002829 |
| PFW spline FP64 | 0 | 9.592e-11 |
| PFW spline FP32 from FP64 | 0.08491 | 0.002829 |
| Torch-MACE direct FP32 | 0.08491 | 0.001764 |
| Symmetrix-XL spline FP32 | 0.00317 | 0.00317 |
| Symmetrix-XL spline FP64 | 0 | 1.137e-10 |
| PFW FP64 on the FP32 knots | 1.403e-05 | 1.403e-05 |

## Virial accumulation diagnostic

Both variants form the products in FP32 on the same prepared image graph. Torch uses the optional edge-force outputs for both diagnostic variants. These rows have a different request boundary from the primary public timings.

| Fixture | Configuration | Accumulator | RMS / max (meV) | Prepared seconds |
|---|---|---|---:|---:|
| cu_compressed | PFW direct FP32 | Float32 | 11 / 19.09 | 1.391 [1.384–1.396] |
| cu_compressed | PFW direct FP32 | Float64 | 0.4077 / 0.707 | 1.393 [1.387–1.397] |
| dimers2112 | PFW direct FP32 | Float32 | 88.57 / 265.7 | 4.395 [4.342–4.431] |
| dimers2112 | PFW direct FP32 | Float64 | 0.4011 / 1.203 | 4.374 [4.337–4.528] |
| dimers2112 | PFW spline FP32 from FP64 | Float32 | 88.25 / 264.7 | 4.214 [4.200–4.286] |
| dimers2112 | PFW spline FP32 from FP64 | Float64 | 7.367 / 22.1 | 4.254 [4.202–4.310] |
| cu_compressed | MP-0b3 direct FP32 | Float32 | 96.7 / 167.6 | 1.401 [1.401–1.414] |
| cu_compressed | MP-0b3 direct FP32 | Float64 | 1.359 / 2.357 | 1.403 [1.403–1.407] |
| cu_compressed | MP-0b3 spline FP32 | Float32 | 96.56 / 167.3 | 1.150 [1.150–1.155] |
| cu_compressed | MP-0b3 spline FP32 | Float64 | 0.5745 / 0.9986 | 1.145 [1.143–1.149] |
| cu_compressed | Torch-MACE direct FP32 | Float32 | 0.6057 / 1.049 | 5.124 [5.121–5.198] |
| cu_compressed | Torch-MACE direct FP32 | Float64 | 0.6563 / 1.141 | 5.199 [5.194–5.204] |

## Table payload and setup

The Medium FP32 fit recorded 2.12 GB of cumulative Julia allocations and a 1.40 GiB process RSS high-water mark with 21.02 MiB retained in tables. The FP64 fit reached 2.10 GiB process RSS with 806.08 MiB retained in tables. The retained-byte difference includes both the smaller scalar type and the looser FP32 radial construction gates. The raw PFW rows include setup, first evaluation and warm allocation counts.

| Configuration | Intervals by layer | Runtime table MiB | Setup seconds | Julia compile seconds |
|---|---|---:|---:|---:|
| PFW spline FP64 | 12710 / 15539 | 806.08 | 35.059 | 1.183 |
| PFW spline FP32 from FP64 | 674 / 803 | 21.02 | 7.308 | 5.094 |
| MP-0b3 spline FP32 | 224 / 157 | 4.88 | 3.082 | 0.139 |
| Symmetrix-XL spline FP32 | 2047 uniform | 57.97 / 189.91 / 57.97 | 17.385 export + 21.069 load and specialize | — |
| Symmetrix-XL spline FP64 | 65535 uniform | 3711.94 / 12159.81 / 3711.94 | 17.387 export + 21.619 load and specialize | — |

| Fixture | PFW configuration | Workspace MiB | Public allocation MiB / count | Prepared allocation MiB / count |
|---|---|---:|---:|---:|
| diamond64 | PFW direct FP64 | 1.76 | 1.38 / 6119 | 1.24 / 3554 |
| diamond64 | PFW direct FP32 | 1.44 | 0.84 / 5969 | 0.70 / 3404 |
| diamond64 | PFW spline FP64 | 1.76 | 1.37 / 6111 | 1.23 / 3546 |
| diamond64 | PFW spline FP32 from FP64 | 1.44 | 0.83 / 5961 | 0.70 / 3396 |
| water0000 | PFW direct FP64 | 10.78 | 8.95 / 41482 | 7.70 / 27396 |
| water0000 | PFW direct FP32 | 7.82 | 5.72 / 40134 | 4.47 / 26048 |
| water0000 | PFW spline FP64 | 10.78 | 8.95 / 41526 | 7.69 / 27440 |
| water0000 | PFW spline FP32 from FP64 | 7.82 | 5.72 / 40178 | 4.47 / 26092 |
| cu_compressed | PFW direct FP64 | 4.38 | 3.73 / 16368 | 3.30 / 11139 |
| cu_compressed | PFW direct FP32 | 3.21 | 2.33 / 15829 | 1.90 / 10600 |
| cu_compressed | PFW spline FP64 | 4.38 | 3.73 / 16374 | 3.30 / 11145 |
| cu_compressed | PFW spline FP32 from FP64 | 3.21 | 2.33 / 15835 | 1.90 / 10606 |
