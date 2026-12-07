# CPU MACE milestone 1 — Codex instructions

## Goal and scope

Implement two-layer CPU Float64 MACE inference in PotentialFrameWork.jl. Finish with two local validations. PFW must reproduce torch-MACE energies and intermediate features for the released MACE-OFF23 Small checkpoint on ethanol, and the same Julia layer implementation must propagate a non-scalar feature across two graph hops in a synthetic test.

Work in the local VS Code checkout of [PotentialFrameWork.jl](https://github.com/tjjarvinen/PotentialFrameWork.jl). Start from current main and record the base commit. The design review used `a3c2c89`. Check the current equivalents of `docs/site_chunks.md`, `examples/site_chunks.jl`, `src/submodules/NeighbourList/chunks.jl`, and the existing ACE feature implementation before editing. Run the exporter and validation locally.

Defer forces, virials, training and AD, GPU, performance tuning, periodic checkpoint comparisons, additional checkpoints, general torch-MACE import/export, and Julia Artifacts.

## 1. Prepare the checkpoint and ethanol reference

- Use the official [MACE-OFF23 Small checkpoint](https://github.com/ACEsuit/mace-off/blob/main/mace_off23/MACE-OFF23_small.model). Keep it and the derived weights and traces in a local fixture directory outside version control.
- Write a small Python exporter scoped to this checkpoint. Record its SHA-256, the torch-MACE, PyTorch, and e3nn versions, and the reference dtype. Inventory the actual checkpoint before choosing which blocks to implement. Capture the element ordering, cutoff and radial settings, input, interaction, and output irreps, tensor-product paths and coefficients, symmetric-contraction tables and weights, interaction variants, self-connections, energy readouts, atomic reference energies, and scale and shift where present. Derive the angular channels inside each interaction independently of the scalar hidden features passed between layers.
- Load only the pinned upstream checkpoint in the Python exporter. Export a small manifest and numerical arrays in a local interchange format with explicit dtypes, shapes, and axis order. Include the fixed tables required to reproduce the torch-MACE computations. Julia should load the numerical data directly and validate the supported model structure, required tensors, and dimensions. Keep Python outside the Julia evaluation path.
- Freeze a nonperiodic ethanol geometry with atomic numbers, atom order, and coordinates in Å. Make a second geometry by displacing the hydroxyl hydrogen by a small, documented amount. Use those exact coordinates and atom order in Julia and torch-MACE.
- Generate CPU Float64 reference traces with force and virial evaluation disabled. Record directed sender and receiver indices, displacement convention, edge harmonics, aggregated densities at the contraction input, features after each layer, and per-atom and total energy contributions. Capture radial outputs and intermediate interaction values where useful for diagnosing discrepancies. Record the energy difference between the two ethanol geometries.

## 2. Implement the native CPU forward pass

- Reuse PFW's CPU chunk executor and complete directed neighbor graph. Start from the checkpoint's species embedding. Publish a completed per-atom field from layer one and read it in layer two with `site_inputs`, `neighbor_feature`, and `central_feature` as applicable. Preserve original atom order for diagnostic exports. Recompute the layer fields on each evaluation of changed coordinates, including when topology is reused.
- Use explicit `(L, parity, channels)` metadata for feature blocks. Design the layer around an interaction that consumes previous atom features and edge geometry, followed by a local contraction and update. Keep these operations callable independently so other Multi-ACE architectures can reuse them. Keep model parameters separate from evaluation workspace.
- Implement the checkpoint's edge radial basis, cutoff, radial MLP, tensor-product paths, aggregation, normalization, symmetric contractions, channel mixing, and configured self-connections in the order verified against torch-MACE. Sum edge contributions at the receiving atom before applying the local symmetric contraction. Use the same tensor-product implementation for scalar and non-scalar sender features, driven by the supplied paths.
- Use torch-MACE's numerical convention at the MACE layer boundary. If reusing SpheriCart, verify component ordering, signs, normalization, and edge direction against reference edge harmonics. Use the exported contraction tables and weights in their documented layout. Leave any transformation into PFW's generated ACE basis for later work.
- Implement the scalar energy readouts and checkpoint-specific energy assembly. Expose total energy in eV through PFW's normal energy calculator interface. Provide a diagnostic route for per-atom energies, interaction energies, and intermediate features. Keep the existing ACE path independent of the MACE checkpoint loader.

## 3. Validate locally

| Check | Acceptance |
| --- | --- |
| Ethanol on identical edges | Map the reference edges into Julia's indexing and tensor conventions. Compare edge harmonics, contraction inputs, both layer outputs, and per-atom and total energies. When debugging, locate the first stage that disagrees. |
| Ethanol through the normal calculator | Build the graph through PFW and compare directed edges by sender and receiver with their displacements, allowing different iteration order. Compare interaction and total energies for both geometries and the energy difference after moving the hydroxyl hydrogen. Check that the perturbed geometry evaluated with reused workspace agrees with a fresh evaluation. |
| Synthetic equivariant propagation | Use the same layer and execution code with a three-atom chain whose ends lie beyond each other's cutoff. Configure layer one to produce a nonzero `1o` feature and layer two to couple a neighbor's `1o` feature with a `1o` edge harmonic into `0e`. Under a proper rotation, verify the expected transformation of the intermediate vector features and invariance of the scalar output and energy. Move the far atom while preserving the edge set and verify that the receiving atom's second-layer contribution changes. |
| Existing behavior | Run the standard PFW test suite locally. Include the synthetic case in the regular Julia tests. Make the checkpoint comparison an explicit local run that takes the local fixture path. |

Use explicit absolute and relative tolerances appropriate to the reference dtype and tensor scales. Report maximum errors by stage. Check the interaction energies and the ethanol energy difference on their own scales, since large atomic reference terms can hide a discrepancy in a relative comparison of total energies.

## Completion report

Provide the base revision, checkpoint fingerprint and reference software versions, local reproduction commands, numerical errors for both ethanol geometries, the synthetic test result, and the PFW test results. Note any unsupported checkpoint options encountered and any validation that remains pending.
