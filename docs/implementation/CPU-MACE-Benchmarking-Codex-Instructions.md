# CPU MACE benchmarking and profiling

## Goal

Extend the existing PotentialFrameWork.jl (PFW) CPU MACE benchmarks into a reproducible baseline for comparing hardware and choosing the first performance optimization. Implement and run the suite in the local VS Code checkout. Read the repo instructions, record the starting revision and working-tree state, and preserve local foundation-model work and the existing fixtures. Use the existing calculator, checkpoint loader, Python reference environment, benchmark helpers, and parity checks wherever they fit. This milestone delivers measurements and an analysis of bottlenecks. Evaluator optimizations are a follow-up.

## 1. Fix the benchmark inputs

Use the following nine static periodic fixtures. Resolve the names of the existing files from the checkout. All backends must read the same ext-XYZ inputs with identical atom order, coordinates, species, cell, and PBC flags.

| Fixture | Cases | Purpose |
|---|---|---|
| Diamond | Existing 64-, 216-, and 512-atom cells | Atom-count scaling at similar coordination |
| Liquid water | Two existing snapshots in `data/structures/` | Disordered molecular environments and fixed cross-hardware inputs |
| Ti–Al–V | One 250-atom synthetic HCP cell | Dense multielement bulk and a force-parity case |
| FCC Cu | One 256-atom supercell at three volumes | Directed edge-count scaling at fixed atom count and composition |

- Use AtomsBuilder and AtomsSystems to generate the alloy and Cu fixtures once. Add the four ext-XYZ files to `data/structures/` and include the reproducible generation recipe. Keep the existing water snapshots and diamond fixtures intact. Use the stored files in all timed runs.
- For the alloy, make a 250-atom HCP Ti supercell and substitute sites to obtain 216 Ti, 25 Al, and 9 V. Use a fixed seed for the species assignment and small positional displacements. Record the lattice, seed, displacement recipe, and composition. Describe this as a synthetic structure and confirm it gives finite, nonzero forces.
- For Cu, use a 256-atom FCC supercell and scale the cell and coordinates together from the same parent. Choose three volumes that give clearly distinct directed edge counts at the MP-0 Medium cutoff. Record the final cell volumes and edge counts. Avoid placing perfect neighbor shells at the cutoff, where rounding differences could change the graph.
- Validate the input files after reading them. Confirm positive cell volume, valid species and PBC flags, the intended atom counts, and identical inputs across backends. Record fixture SHA-256 values with the benchmark data. Keep ethanol and the skew-cell regression cases in the correctness suite. The full water trajectory is an optional local input and stays outside Git.

## 2. Establish the baseline and check parity

- Run MP-0 Medium on all nine static cases with PFW and Torch-MACE using CPU Float64 and one physical core. Use the same upstream checkpoint across implementations. Record its hash and the hashes of converted artifacts where applicable. Record and control Julia, BLAS, Torch, and OpenMP thread counts, plus CPU affinity where available.
- Run MP-0 Small on selected diamond and Cu cases, including at least one of each on the same fixtures profiled with Medium. Use the Small-versus-Medium comparison to locate changes in stage cost. Run MP-0b3 Medium on selected dense cases, such as Ti–Al–V and the higher-coordination Cu case, once checkpoint parity is established.
- Include a matched Symmetrix CPU subset, preferably one diamond, one water, and one dense bulk case with MP-0 Medium. Record the Symmetrix revision, build and backend settings, export options, precision, and graph policy. Check the actual work its chosen entry point performs. If a capability or model conversion is unavailable, state the specific gap and complete the available comparisons.
- Check numerical agreement before timing comparisons. Compare total energies, forces in input atom order, and virials after mapping the sign, units, and any stress-to-virial conversion to the established PFW convention. Reuse existing tolerances and report maximum discrepancies. Use energy differences or interaction energies where available so atomic reference terms cannot mask a mismatch. Include displaced or disordered cases with measurable forces, and report graph discrepancies before treating rows as equivalent. Where graph access permits, compare directed edges with periodic image shifts represented consistently. Keep FP64 validation and the initial serial baseline as the common reference.

## 3. Measure three timing boundaries

| Boundary | Timed work |
|---|---|
| End-to-end calculator | Warm public calculator call, including its graph policy and the requested outputs |
| Prepared graph | Evaluation from a validated, prebuilt graph, including feature evaluation and requested derivatives |
| Optional trajectory replay | Consecutive calculator calls over preloaded water frames, including the actual topology rebuilds |

- For end-to-end timings, measure energy, energy + forces, and energy + forces + virial where the backend genuinely performs the corresponding work. If an entry point always computes extra outputs, label the work it actually does. Calculate speedups only for equivalent outputs and timing boundaries.
- Use `reuse_topology=false` for the PFW static rebuild baseline. Ensure repeated Torch-MACE and Symmetrix calls actually recompute the requested outputs. Avoid stale ASE result-cache hits. Keep model loading, fixture reading, JIT compilation, warm-up, logging, and result writing outside steady-state timings. Keep normal graph construction inside end-to-end timings. Record any backend graph reuse or skin policy with the result, and distinguish different policies in the comparison.
- Time the PFW evaluator separately using an existing prepared-graph path or benchmark-local instrumentation around current internals. Include a reference prepared-graph comparison only where the boundary genuinely matches. Keep normal stage timing overhead out of headline measurements.
- For the optional water replay, accept a local trajectory path and use the exact same consecutive frames. Reset calculator state between independent replay samples. Compare rebuild-every-frame against supported topology reuse only after checking agreement over the replay. Count rebuilds and report amortized time per step. Record the frame range, trajectory hash, and skin settings. If reuse is unavailable or fails parity, report the rebuild-every-frame baseline and document the limitation.

## 4. Profile and report

- Start profiling on a representative diamond and Cu case with both MP-0 Small and Medium. Include one dense or large Medium case to see whether the bottleneck shifts as the working set grows. Break down the graph build, edge geometry and basis, message construction and aggregation, per-atom products and mixing, readout, and force/virial pullback or accumulation where the current code permits. Give absolute timings and fractions of the same evaluation. Check the breakdown against uninstrumented wall time and explain meaningful instrumentation overhead or unaccounted time.
- Report median latency with a spread and sample count, time per atom, atom and directed edge counts, cutoff, mean and upper-tail neighbor degree, and time per directed edge for edge stages. For Julia, report allocated bytes and allocation count per call and GC time. Use CPU sampling profiles and hardware counters on selected cases where available. Treat allocation counts, memory traffic, and time spent in contractions or pullbacks as distinct evidence.
- Save machine-readable timing data and a short Markdown baseline report using the existing benchmark layout. Include runnable commands, the PFW revision and dirty state, checkpoint and fixture hashes, CPU and runtime details, pinned core and thread settings, backend versions/build options, timing boundaries, and topology policy. A local run on one machine is sufficient for this milestone. Preserve the metadata needed to add results from another machine later.
- Rank the first one or two optimization candidates using the measured cost and how it changes across cases. For example, identify where time grows with edge count, where Medium spends more time on the same graph, or where allocations and GC explain a meaningful part of latency. Quantify the stage share so the proposed first patch can be judged against the end-to-end result.

## Completion criteria

The static suite reads all nine fixed fixtures. The report includes a one-core FP64 PFW and Torch-MACE baseline, the matched Symmetrix subset or a concrete explanation of any unavailable measurements, parity results, and enough profiling evidence to choose the next optimization. Provide the exact local commands for rerunning the benchmark and for supplying the optional trajectory. Run the existing relevant MACE correctness checks locally and report their outcomes with the baseline.
