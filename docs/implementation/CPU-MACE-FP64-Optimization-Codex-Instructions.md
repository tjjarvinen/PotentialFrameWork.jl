# CPU MACE FP64 optimization milestone

Implement and benchmark four CPU MACE optimizations in PotentialFrameWork.jl. Work in the local VS Code checkout. Read the repository's `AGENTS.md` before editing, record the starting commit and worktree state, and preserve existing local changes. Use `68283c3` (initial MACE CPU benchmark, PR #27) as the historical reference. Collect a fresh baseline from the starting checkout on the machine used for the new measurements.

Keep the supported calculator entry points and the exact FP64 Bessel + radial MLP evaluation as the default. Make spline evaluation an explicit choice for a frozen checkpoint. FP32, GPU work, and training changes are outside this milestone.

## Starting points

- `src/submodules/MACE/layers.jl`, `pullbacks.jl`, and `calculator.jl` contain the forward pass, reverse pass, and workspace.
- `benchmark/cpu_mace/README.md`, `suite.toml`, and `results/2026-12-10-9950x/` document the fixtures, benchmark boundaries, parity tolerances, and stage profiles.
- Reuse the published HDF5 models and the existing Torch references and validators. Keep generated spline tables and bulky temporary data local. Use the existing benchmark tooling and fixture files where practical.

## 1. Reuse SiLU derivative factors

In the exact radial edge pullback, compute each activated dense stage's derivative factor during the edge's forward recomputation. For preactivation `z`, sigmoid `s = σ(z)`, and stage scale `a`, the factor is `a*s*(1 + z*(1 - s))`. The pullback multiplies its incoming adjoint by the factor and applies the transposed weights. Reuse the sigmoid already computed for the forward activation.

Use worker-local scratch scoped to the current edge. Size it from the activated stage widths and omit storage for identity stages. For three 64-unit SiLU stages the payload is 1.5 KiB in FP64. Avoid graph-sized activation storage and allocations in the edge loop. Preserve energy-only and diagnostic behavior. If readout pullbacks share the dense helper, preserve their behavior and keep changes focused on radial evaluation.

## 2. Reuse sender projections

Precompute the existing linear lift once per species in the first interaction layer, where atoms of a species share the embedding. Reuse the projected values in forward aggregation and the pullback. In the second layer, compute the lift once per atom from its input features. Publish it for read-only access by the outgoing edges. Follow the existing sorted atom and periodic-image indexing conventions.

Use a reusable layer-2 buffer. It may be overwritten after forward aggregation and rebuilt once per atom when the pullback enters that layer. Invalidate or refill projection data when its input features or weights change. Retain the current adjoint accumulation for this milestone. Test the first- and second-layer changes independently. The layer-2 projected payload for MP-0 Medium is 4 KiB per atom, so measure the effect of working-set size on the gain.

## 3. Cache site densities under a hard byte cap

Allow the force and virial evaluator to retain selected layers' per-atom densities from the forward pass and reuse them in reverse, skipping the corresponding aggregation replay. Check which normalization state the pullback needs. MP-0b3 requires the normalization denominator. If a supported interaction needs pre-selector values as well, reuse the stored density where it represents the same values. Otherwise account for the additional state or use replay for that interaction.

Use a configurable hard cap **per workspace**, shared across layers and workers. Start with **64 MiB when enabled** and support a zero-byte budget for recomputation. Keep recomputation as the baseline policy while gathering timing data. Plan the allocation before the forward pass, using the actual shape and allocated buffer capacity, and include all retained density and normalization buffers in the cap. Workspace reuse across calls, changed atom counts, or a smaller budget must not leave the density cache above the cap. Energy-only requests should neither populate nor require the density cache.

Support measuring no cache, layer 1 only, layer 2 only, and both layers. If the budget permits only one layer, base any automatic priority on measured pullback time saved per byte. Recompute any uncached layer. The three published MP-0 checkpoints use 16 KiB per atom per layer for density values alone, plus a normalization scalar where needed. At 64 MiB, the expected boundaries for MP-0 are 2,048 atoms for both layers and 4,096 for one. Exercise the cap boundaries with the appropriate byte counts for the selected checkpoint.

## 4. Add opt-in radial network splines

Build FP64 cubic spline tables for the **trained radial network outputs**. Use PFW's exact evaluator as the reference for the basis, distance transform, network, and cutoff conventions. Ensure the cutoff is applied exactly once and keep any separately evaluated density-normalization or repulsion terms consistent with the checkpoint. Evaluate the analytic derivative of the same spline used for the value. Preserve the existing force and virial conventions.

Start with uniform grids and tolerance-driven refinement. Compare values and analytic distance derivatives to the exact FP64 path at independent off-knot points, including short distances and the cutoff region. Use the checkpoint's supported inputs and account for layer and directed species-pair dependence where it exists. Support a declared species and distance domain so conversion can be bounded. Share tables only when the corresponding maps are identical. Bounds and pair coverage must be checked at use. Reject unsupported inputs clearly or route the whole evaluation to exact mode through a documented explicit fallback policy. Avoid extrapolation and per-edge switching between radial models at the validity boundary.

Accept a candidate grid only after the requested radial tolerances and end-to-end energy, force, and virial checks pass. Use the established FP64 benchmark tolerances for the milestone parity cases and allow callers to choose application tolerances. Supply a finite table-size or refinement limit, including a check before allocating a candidate. If the limits are reached, report which check failed and leave exact mode usable. Record checkpoint identity, species and distance coverage, grid sizes, tolerances, measured errors, and table bytes. The recorded validation applies to the tested domain and structures. Document how to select the mode and how to rebuild and revalidate the tables after weights change.

## Correctness and benchmark deliverables

1. Run the existing MACE tests and available foundation and periodic validation scripts. Compare optimized exact FP64 against the starting exact FP64 path and use the existing Torch references for parity. Check public calculator calls for energy, forces, and virial. Include a focused force and strain finite-difference regression for the spline path and exercise its documented domain boundaries. Exercise repeated workspace calls with cache policies and sizes that cross the memory cap. Test conversion failure when the requested tolerance cannot be met within the configured limit.
2. Use the existing single-core benchmark settings as the primary comparison. Keep affinity, thread settings, weights, fixtures, topology policy, and warmup matched. Record energy-only, energy–force, and energy–force–virial latencies at comparable boundaries. Use existing diamond, water, and Cu or Ti–Al–V fixtures to cover edge density and multiple species. Add a larger reproducible case to exercise the density cap and working-set effects. A small-budget case can also exercise policy transitions cheaply.
3. Record an ablation from the starting FP64 baseline through SiLU reuse, layer-1 and layer-2 projection reuse, and density caching. Time the density replay within each layer's pullback. Compare exact and spline evaluation with the same other optimizations enabled. Repeat the density-cache comparison with splines because the cost of replay changes. A focused fixture subset is sufficient for intermediate ablations. Run the existing suite for the final configurations where practicable.
4. Report warm latency and spread, added cache and table bytes, peak process memory using a consistent method, and spline conversion time. Keep conversion and compilation outside steady-state timings and report them separately where measured. Record the selected density layers and spline grids for each relevant run. Save the reproducible commands, machine-readable measurements, and a short results summary under the existing benchmark tree. Include unsuccessful performance experiments and any validation or benchmark cases that could not be run, with the reason.

The milestone is complete when the four implementations have been evaluated independently, exact FP64 passes the existing correctness checks, spline mode reports and meets its validation targets for the tested configurations, and measured time and memory support the recommendation for which options to use. Treat speedups as measured outcomes.
