# CPU ACE threaded pullbacks and ACE closeout

Work in the local VS Code checkout of PotentialFrameWork.jl. Run Julia, tests and benchmarks on the local workstation. Read the applicable AGENTS.md files, record the starting commit and working-tree state, and preserve local changes, model fixtures and historical results. PR #21 merged at `b7fd3e0` and is the reference for the prior force-merge and rebuild measurements. Use the current local source for the new comparisons and record its identity.

The main deliverable is a threaded CPU implementation of the existing equivariant ACE forward and pullback paths. Complete the force-merge decision and establish a final CPU and scalar GPU ACE baseline for MACE.

## 1. Thread the existing ACE paths

Start with `src/submodules/NeighbourList/pullbacks.jl`, `src/submodules/ACE/site_pullbacks.jl`, `src/submodules/ACE/feature_energy.jl`, `ext/PotentialFrameWorkChainRulesCoreExt.jl` and the existing chunk executor. Trace how executor and worker settings travel through the numerical entry points and their rules before editing.

- Extend the existing numerical `site_evaluate` and `site_pullback` paths through the current chunk executor. Make threaded execution opt-in. Preserve the existing serial entry points and their defaults. Wire the choice through `ace_features_chunks`, `feature_energy_evaluate` and their ChainRules rules. Verify that a threaded differentiated call truly runs the pullback on multiple worker slots. Where the scalar chunk path uses the same driver, verify its compatibility. Document the actual public options and derivative support.
- Reuse `site_vjp!`, existing feature and mixed-derivative mathematics, and the current recomputation approach. Keep displacement and periodic-image conventions, original atom order, selected-center behavior, and fixed-cell differentiation. Retain the current feature precision behavior. Keep the existing feature output layout `(m, channel, atom)`. Where possible, read incoming atom slices from the block arrays and avoid building a matrix per atom. Preserve the supported structured cotangent and absent/zero cotangent behavior.
- Keep numerical scratch, mutable angular work buffers, site outputs and displacement cotangents exclusive to a worker slot. Reuse them across sites and compatible passes where ownership permits. With requested parameter derivatives, accumulate into one reusable parameter buffer per worker slot and reduce in a fixed order after completion. Reset the buffers on entry to each pass, including after a failed pass. Use existing bounded scatter routes for position cotangents. Ensure different worker counts agree to the existing numerical tolerances. Check reproducibility for repeated calls at fixed worker and layout settings.
- Preserve the existing saved-input semantics of the ChainRules boundary. The pullback must see the positions, cell, directed graph and image shifts, species mapping, parameters, and selection of the original forward call. Use stable storage for these values. Keep worker pools, mutable inference state and per-site basis intermediates outside the tape. Recompute the local intermediates in reverse. Measure what the existing snapshot actually retains, including scratch copied by the current neighbor snapshot if applicable. Two outstanding pullbacks must remain independent. Handle errors without exposing partial results or leaving workers unable to accept the next pass.
- Treat shared-neighbor position revision as a separate interface follow-up. For this patch retain the existing pullback lifetime guarantees. MACE interaction layers, layer checkpoints and cross-layer feature cotangents belong to the MACE phase.

### Focused thread and derivative validation

Use the existing serial execution and independent derivative references. Extend the existing site-chunk and pullback tests with focused regressions as needed.

- Compare serial and threaded forward readouts and the invariant feature-energy E/F/V path with a mixed-irrep fixture, a nontrivial atom permutation, and a subset of centers. Exercise arbitrary feature cotangents, a single nonzero block, and zero/thunk cotangents. Retain rotation and parity checks appropriate to the existing irrep conventions.
- Compare geometry and parameter VJPs for feature readouts. Use dot-product or directional finite-difference checks with the graph held fixed, covering readout mixing and trainable basis parameters where present. Exercise the existing force- and virial-loss VJPs through the threaded feature-energy path, including the supported parameter and geometry derivatives. Validate the numeric and differentiated public entry points where they expose these capabilities.
- Create a pullback, refresh positions or rebuild the original mutable preparation, and verify that the outstanding pullback still differentiates its own original call. Exercise two outstanding pullbacks in reverse creation order, parameter changes, repeat calls, and a recovery after a failed worker pass. Include directed periodic images in the validation and preserve owning outputs across later calls.
- Run the focused suites and the full repository suite on the workstation. Record the Julia versions, thread counts, commands and outcomes.

## 2. Finalize force merging on the updated source

Use `benchmark/cpu_chunks/merge_rebuild.jl` and the PR #21 raw data and report as starting points. Compare inline and worker-dispatched policies on identical routes and inputs, preserving per-destination addition order and the completion boundary before scatter slots are reused. Keep the site evaluation threaded. Verify numerical parity before timing.

| Dimension | Cases |
| --- | --- |
| System | BCC Ti and Ti–Al–V with 3,456 and 27,648 atoms, using the existing fixture family and cutoff |
| Public ACE operation | Warmed owning E/F/V with fixed-topology position refresh and three force components per atom |
| Synthetic scatter | Replay the same route planning and merge machinery with 3, 16 and 64 Float64 values per destination. Use a contiguous feature layout suitable for mixed-irrep cotangents. The 64 case represents `16×0e + 16×1o`. |
| Placement | Eight physical cores within one CCD, eight split across CCDs, and all 16 physical cores |
| Layout | Start with one logical group and the prior scatter capacity of 4,096. Record actual capacity, route counts, wave counts, and bytes merged per wave. |

Keep synthetic site/scatter input generation outside the timed merge and verify identical merged values for both policies. Measure synchronized merge-phase wall time including dispatch and completion, plus public ACE latency in separately timed uninstrumented calls. Report peak scatter workspace, paired differences and spread. Warm both policies, alternate order, and aim for at least ten paired observations per case. Record CPU masks, CCD mapping, Julia and dependency versions, BLAS threads and model settings.

Use real E/F/V results on the tested path to decide the production force default. Adopt inline if it retains the observed 16-core benefit without a material regression at the larger size or the measured eight-core placements. Otherwise keep worker dispatch and document the limiting cases. Retain both implementations internally. Use the synthetic widths to inform MACE and report any observed crossover with its size and placement.

## 3. Record the final CPU ACE baseline

Reuse the existing benchmark harnesses and fixtures. Measure representative scalar and mixed-irrep configurations at 1, 2, 4, 8 and 16 physical cores. Include both agreed system sizes where the workload is practical. Use the one-worker chunk result as the scaling reference and identify the existing serial reference explicitly. Record absolute latency, time per atom, speedup and efficiency, host allocation bytes, retained forward state and peak reverse workspace. Report omissions with their workload and reason.

- Cover scalar E/F/V, equivariant forward readouts, feature VJPs and force/virial-loss VJPs. Measure forward, reverse and parameter reduction costs. Record whether a case requests geometry derivatives, parameter derivatives or both. Include a readout-weight-only loss on the existing parameter interface and label whether that path actually omits the other parameter derivatives.
- Retain matched fresh-rebuild and fixed-topology refresh measurements for applicable entry points. Report the exact public and numerical timing boundaries. Distinguish retained inputs, worker scratch, parameter buffers and temporary allocations when reporting memory.
- Rerun comparable scalar ACEpotentials.jl and ETACE cases as supported by the existing reference models and harness. Match model, precision and requested properties, and state preparation and ownership boundaries. Use serial PFW as the equivariant reference.

## 4. Rerun scalar GPU ACE on the RX 6800 XT

Use the existing `benchmark/gpu_ace/amd` application environment or a local equivalent with the checkout developed into it. Confirm the selected GPU and record the Julia, AMDGPU, KernelAbstractions and ROCm/HIP versions. Run the existing actual-device tests in separate Julia processes. The public model check uses the verified Ti and Ti–Al–V exports described in the GPU benchmark README.

```bash
julia --project=benchmark/gpu_ace/amd test/gpu_ace.jl --amdgpu
julia --project=benchmark/gpu_ace/amd test/gpu_pairs.jl --amdgpu
julia --project=benchmark/gpu_ace/amd test/gpu_ace_public.jl "$ACE_PUBLIC_DATA" --amdgpu
```

Record scalar Float64 and Float32 results and rerun synchronized benchmarks for 3,456 and 27,648 atoms with `--sizes 12,24`, using the existing GPU harness. Report prepared device execution and complete public-call latency, with model and chosen strategy, CPU reference precision, errors, transfer boundaries and device workspace payload. Preserve both the independent reference checks and the comparison against the same rounded model/input for Float32. Use the real-device run to close out scalar inference. The portable KernelAbstractions CPU run remains a separate CI result.

Keep the setup, fixtures, numeric comparisons, rebuild sequences and timing protocol usable for later MACE GPU tests. Record actual hardware coverage. GPU equivariant readouts, training and vendor expansion belong to their corresponding implementation milestones.

## Deliverables

Deliver source and focused tests in the local checkout, exact reproduction commands, raw measurements alongside the existing results, and a short report describing derivative coverage, memory and thread scaling, the force-merge decision, and the scalar GPU baseline. Include revision and harness identities, software versions, hardware placement and any unverified configurations. The threaded ACE phase is complete when the supported forward and pullback paths agree with their references, outstanding pullbacks survive later state changes, the merge decision is backed by matched data, and the local GPU results are recorded.
