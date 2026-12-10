# CPU MACE milestone 4 — foundation models

## Goal and starting point

Use the local VS Code checkout of [PotentialFrameWork.jl](https://github.com/tjjarvinen/PotentialFrameWork.jl). Check the repository instructions, record the starting revision, and preserve local changes and the diamond ext-XYZ files. The reviewed periodic implementation is on main at `41c181f`. Start with serial CPU Float64 inference through the existing AtomsCalculators interface. Deliver one-command loading for validated MIT checkpoints and a reproducible CPU baseline against Python MACE.

Work in this order:

1. Export and validate the original **MP-0 Small and Medium** checkpoints locally. Small exercises a different species table and dimensions. Medium exercises equivariant features between layers.
2. Package the validated HDF5 models for Teemu to upload as GitHub Release assets. Connect the published assets to the named loader.
3. Add **MP-0b3 Medium** through the same export, validation, and release workflow after its radial transform and repulsion pass parity checks. Include it in the CPU benchmark when validated.

Keep the existing OFF23 Small local workflow as a regression. The named release catalogue in this milestone covers the MIT models. Keep OFF23 checkpoints and converted weights local. Multihead support, GPU, threading, training, and a direct Symmetrix comparison are follow-up work.

## 1. Define and implement the HDF5 model format

- Inspect `examples/mace/export_off23_small.py` and `src/submodules/MACE/{checkpoint,layers,calculator,pullbacks}.jl`. Inventory each actual checkpoint with the pinned Python environment before generalizing the evaluator. Record upstream URL, SHA-256, license, checkpoint class and block variants, original tensor dtype, and Python MACE, PyTorch, e3nn, and exporter versions. Verify the pinned input digest before loading the upstream Torch checkpoint.
- Document one versioned, language-independent HDF5 schema. Use named groups, attributes, and typed datasets. Describe species order, units, basis and harmonic conventions, cutoff placement, ordered irreps and paths, contraction tables and weights, interaction normalization, residuals, readouts, atomic reference energies, and energy scale and shift. Include any model-specific transform and repulsion parameters. Define tensor axes, index base, and the semantics of effective coefficients or normalization folded into exported arrays. Persist mathematical model data and reconstruct Julia-specific acceleration layouts and workspace at load time.
- Export one model-only `.h5` per checkpoint with Python and `h5py`. Store validation structures, graphs, and output traces in separate local fixtures. Use ordinary HDF5 numeric datasets and portable options. If evaluating compression, compare size and calculator construction time from an already installed artifact before choosing a storage layout.
- Add a local path API such as `MACE.load_model(path)` that uses HDF5.jl to build the standard calculator. Keep Python confined to conversion and reference generation. Validate the schema version, required datasets, dtype, shapes, species uniqueness, indices, supported variants, and consistency across layers. Reject unsupported operations with an error that identifies the model and operation. Test Python-to-Julia axis mapping with a nonsymmetric tensor of unequal axis lengths and distinct values.
- Drive model dimensions and supported operations from the checkpoint data. Reuse existing evaluator and pullback code. Inspect assumptions about one-to-one irrep maps, multiple paths into matching irreps, scalar-only layer outputs, and channel widths in both passes. Preserve supported legacy OFF23 Small fixtures and their validation entry points.

## 2. Establish numerical parity before publishing

- Compare the public calculator against the same upstream checkpoint on identical coordinates, cell, species order, and PBC flags. Use CPU Float64 on both sides. Check total and interaction energies, all force components in input atom order, and all configurational virial components. For ambiguous failures, compare intermediate tensors. Record tolerances and maximum errors. Check interaction energies or fixed-composition energy differences on their own scale so atomic reference terms cannot mask an error.
- Reuse the diamond fixtures for periodic coverage. Compare directed image graphs on representative skew cells, including nonzero-shift self-images and distinct images of the same pair. Derive expected graph details for each checkpoint's cutoff. Use `reuse_topology=false` for periodic evaluations. Add a perturbed multielement periodic fixture in fixed atom order to exercise the species mapping and obtain nonzero forces. Check standalone versus combined calls and positional and strain finite differences. Use the existing AtomsCalculators interface test on a suitable small case in the regular test suite.
- For MP-0b3 Medium, confirm the distance transform and short-range repulsion against the actual checkpoint. Follow upstream cutoff and energy assembly conventions and propagate derivatives through the force and virial paths. Validate on compressed and strained structures with measurable contributions from these terms.
- Run the existing synthetic and OFF23 Small regressions locally, including ethanol and periodic diamond parity. Keep the regular test suite independent of network downloads and external model files. Run full-checkpoint parity as an explicit local validation.

## 3. Package and connect the release assets

- For each validated MIT checkpoint, prepare one `.tar.gz` containing the model HDF5 file and the original checkpoint license and copyright notice. Keep the tarballs, raw Torch checkpoints, and generated fixture data outside Git history. Provide archive filenames, reproducible packaging commands, archive SHA-256 values, extracted Git tree SHA-1 values, and the suggested release tag such as `mace-models-v1`. Teemu uploads the tarballs to the PFW repository's **GitHub Releases** page.
- Add the confirmed download URLs and computed hashes to `Artifacts.toml`, with one platform-independent entry per model and `lazy = true`. Verify unpacking and the resulting layout locally before upload. After upload, verify the real URLs with a clean artifact cache. Use a new release asset or tag for revised archives so existing pins stay reproducible.
- Add `MACE.foundation_model(model_id)` returning the same calculator as the local path API. Use explicit stable IDs such as `mace-mp-0-small`, `mace-mp-0-medium`, and `mace-mp-0b3-medium`. Resolve and install only the selected artifact inside this call. Include available IDs in unknown-model errors. Verify package installation and import without model downloads, first named use with a clean cache, repeat use offline, and numerical agreement between the named and local loads. Build and verify the loader, archives, and local checks while awaiting the upload. Record the public download check as pending if the asset URLs are still unavailable.

## 4. Benchmark and report

- Compare PFW against upstream Python MACE with the same checkpoint hash, geometry, precision, property request, and CPU thread settings. Warm both implementations and ensure repeated Python calculator calls actually recompute the requested properties. Use separate measurements for energy only and combined energy, forces, and virial. Include normal periodic graph rebuilding in end-to-end timings. Add prepared-graph timings where both implementations expose a comparable boundary.
- Use the 64-, 216-, and 512-atom diamond cells as the size sweep. Record atom and directed edge counts, cutoff, thread settings, hardware, software versions, and timing methodology. Report model load and calculator construction time separately from warmed-up evaluation. Provide runnable commands and results for each validated benchmark checkpoint.
- Report the starting and final revisions, schema version, upstream checkpoint fingerprints, parity and regression results, archive hashes, public download and offline checks, and benchmark results. Call out any pending MP-0b3 variant support or release verification explicitly.

## References

- [ACEsuit foundation-model catalogue and checkpoint licenses](https://github.com/ACEsuit/mace-foundations)
- [Julia HDF5 axis ordering](https://juliaio.github.io/HDF5.jl/stable/#Language-interoperability-with-row--and-column-major-order-arrays)
- [Julia Pkg Artifacts](https://pkgdocs.julialang.org/v1/artifacts/)
- [Uploading GitHub Release assets](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)

