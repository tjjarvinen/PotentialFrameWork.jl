# CPU MACE baseline measurements

See [reproduction and analysis](../../README.md) for run settings and conclusions. The [machine-readable data](baseline.json) include every sample, min/max spread, per-atom latency, fixture hashes and software metadata.

## Static timings

Cells show median seconds in E / EF / EFV order. Sample counts and spread are in the data. Each boundary is warmed before timing. PFW end-to-end invokes AtomsCalculators, and the Torch forward route builds its standard MACE graph from ASE and requests the corresponding work. Stock Torch ASE measurements are listed separately.

| Model | Fixture | Atoms | Directed edges | PFW end-to-end | Torch end-to-end | PFW prepared | Torch prepared |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Small | diamond64 | 64 | 10010 | 0.093 / 0.372 / 0.369 | 0.250 / 0.659 / 0.658 | 0.092 / 0.368 / 0.367 | 0.245 / 0.652 / 0.664 |
| Small | cu_reference | 256 | 19968 | 0.203 / 0.792 / 0.791 | 0.664 / 1.804 / 1.798 | 0.203 / 0.790 / 0.789 | 0.640 / 1.827 / 1.819 |
| Medium | diamond64 | 64 | 10010 | 0.210 / 0.822 / 0.820 | 0.836 / 2.012 / 2.151 | 0.210 / 0.815 / 0.828 | 0.835 / 2.074 / 2.169 |
| Medium | diamond216 | 216 | 33892 | 0.761 / 2.819 / 2.742 | 2.545 / 7.669 / 7.761 | 0.734 / 2.839 / 2.706 | 2.557 / 7.817 / 7.905 |
| Medium | diamond512 | 512 | 80120 | 1.972 / 6.478 / 6.835 | 6.537 / 17.701 / 18.107 | 1.770 / 6.515 / 7.445 | 6.525 / 18.151 / 18.109 |
| Medium | water0000 | 663 | 50006 | 1.254 / 4.750 / 4.718 | 5.669 / 14.285 / 14.095 | 1.254 / 4.742 / 4.735 | 5.687 / 14.295 / 14.206 |
| Medium | water0500 | 663 | 49944 | 1.260 / 5.899 / 4.745 | 5.458 / 14.213 / 14.138 | 1.258 / 5.831 / 4.787 | 5.528 / 14.086 / 14.173 |
| Medium | tialv | 250 | 13990 | 0.395 / 1.463 / 1.463 | 1.504 / 4.412 / 4.559 | 0.394 / 1.455 / 1.470 | 1.501 / 4.501 / 4.517 |
| Medium | cu_expanded | 256 | 13824 | 0.395 / 1.468 / 1.474 | 1.893 / 4.568 / 4.554 | 0.397 / 1.456 / 1.462 | 1.891 / 4.572 / 4.530 |
| Medium | cu_reference | 256 | 19968 | 0.498 / 1.919 / 1.859 | 2.225 / 5.559 / 5.471 | 0.500 / 1.864 / 1.917 | 2.221 / 5.529 / 5.554 |
| Medium | cu_compressed | 256 | 22016 | 0.529 / 1.996 / 2.002 | 2.078 / 5.933 / 5.879 | 0.534 / 1.991 / 2.007 | 2.064 / 5.855 / 5.881 |
| 0b3 Medium | tialv | 250 | 13990 | 0.399 / 1.470 / 1.458 | 1.789 / 4.127 / 4.096 | 0.397 / 1.464 / 1.474 | 1.787 / 4.099 / 4.059 |
| 0b3 Medium | cu_compressed | 256 | 22016 | 0.533 / 2.025 / 2.027 | 2.001 / 5.322 / 5.326 | 0.533 / 2.015 / 2.008 | 1.991 / 5.367 / 5.303 |

### Water0500 timing repeat

The initial PFW run measured EF slower than EFV. The repeat uses the same fixture, model, requests and affinity. Both runs are retained.

| Request | Boundary | Initial median (s) | Repeat median (s) |
| --- | --- | --- | --- |
| EF | end_to_end | 5.899 | 5.121 |
| EF | prepared | 5.831 | 5.852 |
| EFV | end_to_end | 4.745 | 4.698 |
| EFV | prepared | 4.787 | 4.694 |

## Geometry and parity

Each row passed the established milestone tolerances and exact directed image matching. Parity errors are maxima in eV for energies and virials, and eV/Å for forces.

| Model | Fixture | Volume (Å³) | Mean / p95 / max degree | Energy | Interaction | Force | Virial | Reference max force |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Small | diamond64 | 363.994 | 156.41 / 158.85 / 159.00 | 0 | 5.8e-15 | 2.2e-14 | 2.8e-13 | 16 |
| Small | cu_reference | 3023.465 | 78.00 / 78.00 / 78.00 | 3.9e-12 | 1.7e-13 | 1.5e-15 | 3.4e-12 | 6.4e-15 |
| Medium | diamond64 | 363.994 | 156.41 / 158.85 / 159.00 | 0 | 3.6e-15 | 1.6e-14 | 6.8e-13 | 13 |
| Medium | diamond216 | 1228.481 | 156.91 / 159.00 / 161.00 | 9.5e-12 | 2.3e-14 | 2.5e-14 | 4.2e-12 | 27 |
| Medium | diamond512 | 2911.955 | 156.48 / 159.00 / 162.00 | 1.6e-11 | 2.8e-14 | 8.5e-14 | 2.1e-11 | 81 |
| Medium | water0000 | 8000.000 | 75.42 / 86.00 / 94.00 | 0 | 4.3e-14 | 1.2e-14 | 1.5e-12 | 2.3 |
| Medium | water0500 | 8000.000 | 75.33 / 86.00 / 94.00 | 4.5e-13 | 4.3e-14 | 1.2e-14 | 2.7e-12 | 2.3 |
| Medium | tialv | 4408.903 | 55.96 / 56.00 / 56.00 | 6.8e-13 | 1.1e-13 | 3.9e-15 | 5.5e-13 | 0.38 |
| Medium | cu_expanded | 4024.231 | 54.00 / 54.00 / 54.00 | 4.2e-12 | 5.7e-13 | 8.7e-16 | 8.2e-11 | 1.7e-15 |
| Medium | cu_reference | 3023.465 | 78.00 / 78.00 / 78.00 | 4.5e-12 | 6.8e-13 | 1.6e-15 | 1.2e-12 | 5.8e-15 |
| Medium | cu_compressed | 2204.106 | 86.00 / 86.00 / 86.00 | 3.4e-12 | 1.8e-13 | 1e-14 | 1.8e-11 | 2e-14 |
| 0b3 Medium | tialv | 4408.903 | 55.96 / 56.00 / 56.00 | 3.6e-12 | 9.1e-13 | 1.3e-14 | 1.6e-12 | 0.54 |
| 0b3 Medium | cu_compressed | 2204.106 | 86.00 / 86.00 / 86.00 | 4.5e-13 | 6.8e-13 | 2.4e-14 | 2e-10 | 3.8e-14 |

## Matched public calculator subset

Each row uses logical CPU 2. PFW computes energy, forces and virial. Torch ASE and Symmetrix rebuild their graphs and compute energy, forces and stress, then convert the stress tensor to virial. Entries show median (min–max) seconds.

| Fixture | PFW | Torch ASE | Symmetrix ASE |
| --- | --- | --- | --- |
| diamond64 | 0.754 (0.751–0.755) | 2.068 (2.031–2.072) | 0.139 (0.138–0.139) |
| water0000 | 5.155 (4.899–5.449) | 14.311 (13.876–19.137) | 0.744 (0.726–0.754) |
| cu_compressed | 2.330 (2.329–2.333) | 11.592 (11.578–11.597) | 0.149 (0.149–0.149) |

## Sampled PFW stages

Stage time estimates are sampling fractions multiplied by the unprofiled latency of the same workload. Full per-stage distributions and hardware counters appear in the JSON file.

| Model | Fixture | Request | Unprofiled s/call | Profiled / unprofiled | Stacks | Largest stage estimates |
| --- | --- | --- | --- | --- | --- | --- |
| Small | diamond64 | E | 0.090 | 1.03× | 432 | radial_mlp 41.9 ms (46.8%), message_aggregation 34.8 ms (38.9%), products_mix 9.7 ms (10.9%), edge_basis 1.7 ms (1.9%), edge_geometry 0.8 ms (0.9%) |
| Small | diamond64 | EFV | 0.354 | 1.04× | 1713 | reverse_radial_mlp_recompute 90.4 ms (25.5%), radial_mlp_adjoint 63.9 ms (18.0%), reverse_message_recompute 46.8 ms (13.2%), radial_mlp 42.4 ms (12.0%), message_aggregation 31.9 ms (9.0%) |
| Small | cu_reference | E | 0.201 | 1.03× | 977 | radial_mlp 88.1 ms (43.9%), message_aggregation 63.5 ms (31.6%), products_mix 42.1 ms (21.0%), edge_basis 3.5 ms (1.7%), edge_geometry 2.3 ms (1.1%) |
| Small | cu_reference | EFV | 0.775 | 1.03× | 3720 | reverse_radial_mlp_recompute 171.8 ms (22.2%), radial_mlp_adjoint 130.6 ms (16.9%), reverse_message_recompute 102.3 ms (13.2%), radial_mlp 95.6 ms (12.3%), products_adjoint 82.7 ms (10.7%) |
| Medium | diamond64 | E | 0.231 | 1.00× | 1094 | message_aggregation 79.7 ms (34.6%), products_mix 73.2 ms (31.7%), radial_mlp 72.3 ms (31.4%), edge_basis 3.0 ms (1.3%), edge_geometry 1.9 ms (0.8%) |
| Medium | diamond64 | EFV | 0.795 | 0.99× | 3708 | reverse_radial_mlp_recompute 139.2 ms (17.5%), reverse_message_recompute 122.9 ms (15.5%), message_adjoint 93.3 ms (11.7%), radial_mlp_adjoint 92.7 ms (11.7%), products_adjoint 92.2 ms (11.6%) |
| Medium | cu_reference | E | 0.465 | 1.02× | 2254 | message_aggregation 159.0 ms (34.2%), products_mix 150.9 ms (32.4%), radial_mlp 146.8 ms (31.5%), edge_basis 4.3 ms (0.9%), edge_geometry 2.3 ms (0.5%) |
| Medium | cu_reference | EFV | 2.160 | 1.03× | 10529 | products_adjoint 597.9 ms (27.7%), products_mix 312.3 ms (14.5%), reverse_radial_mlp_recompute 283.8 ms (13.1%), reverse_message_recompute 235.9 ms (10.9%), radial_mlp_adjoint 179.7 ms (8.3%) |
| Medium | cu_compressed | E | 0.577 | 0.87× | 2394 | message_aggregation 206.3 ms (35.8%), radial_mlp 180.0 ms (31.2%), products_mix 178.1 ms (30.9%), edge_basis 4.8 ms (0.8%), edge_geometry 4.8 ms (0.8%) |
| Medium | cu_compressed | EFV | 1.862 | 1.03× | 9056 | products_adjoint 327.1 ms (17.6%), reverse_radial_mlp_recompute 303.5 ms (16.3%), reverse_message_recompute 270.2 ms (14.5%), radial_mlp_adjoint 203.4 ms (10.9%), message_adjoint 186.3 ms (10.0%) |

## PFW graph build in isolation

Median warmed graph rebuild includes species mapping and uses the same workspace policy.

| Model | Fixture | Median (ms) | Min–max (ms) | Samples |
| --- | --- | --- | --- | --- |
| mace-mp-0-small | diamond64 | 0.609 | 0.592–3.453 | 25 |
| mace-mp-0-small | cu_reference | 1.884 | 1.135–4.026 | 25 |
| mace-mp-0-medium | diamond64 | 0.610 | 0.602–0.694 | 25 |
| mace-mp-0-medium | cu_reference | 1.161 | 1.154–1.202 | 25 |
| mace-mp-0-medium | cu_compressed | 1.261 | 1.253–1.287 | 25 |

## Symmetrix FP64 parity

Numerical tolerances are the same as the PFW/Torch parity checks. Timing rows are restricted to cases that passed parity on the benchmark core.

| Export trial / route / grid | Fixture | Energy error | Interaction error | Force error | Virial error | Parity | Matched median (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 256-confirmed / direct / 256 | diamond64 | 0.00033 | 0.00033 | 0.023 | 0.048 | fail | — |
| 256-confirmed / direct / 256 | water0000 | 0.0049 | 0.0049 | 0.0034 | 0.26 | fail | — |
| 256-confirmed / direct / 256 | cu_compressed | 7.5e-06 | 7.5e-06 | 9.5e-15 | 0.00088 | fail | — |
| 8192-confirmed / direct / 8192 | diamond64 | 3.1e-07 | 3.1e-07 | 4.1e-07 | 3.8e-06 | fail | — |
| 8192-confirmed / direct / 8192 | water0000 | 5e-06 | 5e-06 | 7.3e-08 | 8.1e-06 | fail | — |
| 8192-confirmed / direct / 8192 | cu_compressed | 6.8e-13 | 6.8e-13 | 9.4e-15 | 1e-08 | pass | — |
| reference-confirmed / generic / 8192 | diamond64 | 3.1e-07 | 3.1e-07 | 4.1e-07 | 3.8e-06 | fail | — |
| reference-confirmed / generic / 8192 | water0000 | 5e-06 | 5e-06 | 7.3e-08 | 8.1e-06 | fail | — |
| reference-confirmed / generic / 8192 | cu_compressed | 6.8e-13 | 6.8e-13 | 9.4e-15 | 1e-08 | pass | — |
| fp64-confirmed / direct / 8192 | diamond64 | 5.6e-11 | 5.6e-11 | 2.8e-07 | 2.9e-07 | fail | — |
| fp64-confirmed / direct / 8192 | water0000 | 2.6e-09 | 2.6e-09 | 7.9e-08 | 6.3e-06 | fail | — |
| fp64-confirmed / direct / 8192 | cu_compressed | 6.8e-13 | 6.8e-13 | 9.4e-15 | 1e-08 | pass | — |
| fp64-65536-confirmed / direct / 65536 | diamond64 | 1.1e-13 | 1.1e-13 | 2.6e-10 | 5.2e-10 | pass | — |
| fp64-65536-confirmed / direct / 65536 | water0000 | 9.1e-13 | 8.2e-13 | 4.2e-11 | 2.3e-09 | pass | — |
| fp64-65536-confirmed / direct / 65536 | cu_compressed | 4.1e-12 | 4.1e-12 | 1.1e-14 | 7.2e-09 | pass | — |
| matched / direct / 65536 | diamond64 | 1.1e-13 | 1.1e-13 | 2.6e-10 | 5.2e-10 | pass | 0.139 |
| matched / direct / 65536 | water0000 | 9.1e-13 | 8.2e-13 | 4.2e-11 | 2.3e-09 | pass | 0.744 |
| matched / direct / 65536 | cu_compressed | 4.1e-12 | 4.1e-12 | 1.1e-14 | 7.2e-09 | pass | 0.149 |
