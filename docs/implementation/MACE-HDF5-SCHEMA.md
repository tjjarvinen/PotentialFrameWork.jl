# PFW MACE HDF5 schema v1

The file holds one mathematical model. It uses ordinary HDF5 groups, attributes
and uncompressed numeric datasets. Text attributes are UTF-8. Integer datasets
and attributes use signed 64-bit integers. Numerical datasets and scalar
coefficients use IEEE binary64. The exporter writes little-endian numeric
datasets. The source checkpoint dtype is recorded separately.

All axes below are in HDF5 file order as seen by h5py. Every dataset has an
`axes` attribute with its comma-separated axis names. HDF5.jl reads file
dimensions in reverse order. The Julia loader reverses them back before building
the native model. All stored indices, path offsets and numbered names start at
1.

Distances and displacements are in Å. Atomic reference energies, model output
and virial are in eV. Energy derivatives give forces in eV/Å. The real spherical
harmonics are e3nn's component-normalized Cartesian polynomials evaluated on
the unit receiver-minus-sender vector for each directed image. They are ordered
by ascending angular degree from zero and use e3nn component order within each irrep.

## Root and radial basis

Root attributes are `schema="pfw-mace"`, `schema_version=1`, `model_id`,
`model_class="ScaleShiftMACE"`, `checkpoint_url`, `checkpoint_sha256`, `license`,
`original_dtype`, `mace_torch`, `pytorch`, `e3nn`, `exporter_version`,
`scale` and `shift`. Version 1 covers two interaction layers and one head.

| Dataset | File axes | Data |
| --- | --- | --- |
| `/species` | species | Ordered unique atomic numbers. Every species axis uses this order. |
| `/atomic_energies` | species | Atomic reference energy of each species. |
| `/embedding` | feature,species | Effective linear embedding of one-hot species. |
| `/harmonics` | block,L_parity_channels | Rows are `(L, parity, channels)`, one channel per harmonic irrep. |
| `/radial/frequencies` | radial | Frequencies of the Bessel basis. |
| `/radial/radii` | species | Checkpoint radii for the optional Agnesi transform. |

The `/radial` attributes are `basis="bessel"`, `prefactor`, `cutoff`,
`cutoff_kind="polynomial"`, `cutoff_power`, `cutoff_placement` and
`transform`. A basis coefficient is `prefactor * sin(frequency * s) / s`.
For `transform="identity"`, `s=r`. For `transform="agnesi"`, attributes
`a,p,q` and the radii give `x=2r/(radius_sender+radius_receiver)` and
`s=1/(1+a*x^q/(1+x^(q-p)))`.

The order-`p` polynomial is
`1-(p+1)(p+2)/2*q^p + p*(p+2)*q^(p+1) - p*(p+1)/2*q^(p+2)`
with `q=r/cutoff` using the physical distance. It is zero at and above the cutoff.
If `cutoff_placement="basis"`, multiply the Bessel coefficients by the
envelope before the radial MLP and optional density function.
If `cutoff_placement="message"`, apply it to the final MLP weights and
edge density before summation.

## Layer groups

The groups `/layers/1` and `/layers/2` each have an `interaction` attribute
and an `average_neighbors` attribute. The interaction variant names are
`RealAgnosticInteractionBlock`, `RealAgnosticResidualInteractionBlock`,
`RealAgnosticDensityInteractionBlock`, and
`RealAgnosticDensityResidualInteractionBlock`.

| Dataset | File axes | Data |
| --- | --- | --- |
| `input,up,edge,message,density,symmetric,output` | block,L_parity_channels | Ordered irrep layouts. Only the message layout may repeat a matching irrep. |
| `lift<B>,post<B>,mix<B>` | out_channel,in_channel,species | Component-shared linear coefficients with a singleton species axis. Lift and mix follow the input and output block order respectively. Each post map is indexed by its source message block and contributes to the matching density block. |
| `skip<B>` | out_channel,in_channel,species | Nonresidual variants apply a species-dependent selector to the corresponding normalized density block. Residual variants add a species-dependent map from the matching center input irrep to each output block after mixing. An unmatched residual has zero input width. |
| `paths` | path,input_edge_output_radial_start | Each row indexes a lifted input block, harmonic block, message destination and first radial coefficient. Each channel consumes one consecutive radial coefficient. |
| `cg<P>` | out_component,input_component,edge_component | Effective real tensor-product coefficients for path P. |
| `radial<J>,readout<J>` | out_channel,in_channel | Effective dense matrices, no bias. The first readout stage sees only the layer's even scalar block, and the final stage has one channel. |
| `radial_activations,readout_activations` | stage | Zero indicates identity. Positive coefficients multiply SiLU. |
| `density_weights` | radial | Required for density variants. Effective linear weights projecting one radial vector to a scalar. |
| `orders` | block | Highest correlation order (1–3) of each output of the symmetric contraction. |
| `U<B>_<D>` | out_component,angular1,…,angularD,path | Degree-D real contraction table for block B. Each angular axis concatenates the density components in irrep order. |
| `W<B>_<D>` | path,channel,species | Species-specific contraction weights. |

An irrep row stores `L=0..3`, parity `±1` and number of channels. A block
contains `2L+1` components per channel, with components varying fastest when
flattened. The exporter probes upstream linear and tensor-product primitives
to fold e3nn instruction normalization into linear maps and CG coefficients.
It divides each radial linear matrix by the e3nn input-width normalization.
The contraction tables and weights multiply directly without extra factorials.

The receiver sums edge messages and applies the post maps. Constant
normalization divides by `average_neighbors`. Density variants divide by
`1 + sum(tanh(dot(density_weights,radial)^2) * envelope_factor)`, where the
factor is the physical cutoff envelope for message placement and 1 for basis
placement. With this normalization the stored average is provenance.
The contraction sums all degrees, paths and angular indices independently in
each channel. Its outputs are linearly mixed and any center residual is added.

## Repulsion and energy assembly

The `/repulsion` attribute `kind` is `none` or `zbl`. ZBL stores attributes
`cutoff_power`, `exponent`, `screening_prefactor` (includes the Bohr radius
factor) and `coulomb`. Datasets `coefficients` and `decays` both have axis
`term` and four entries. The `radii` dataset has axis `species`. For each
directed graph image, the screening length is
`screening_prefactor / (Z_sender^exponent + Z_receiver^exponent)`.
The edge term is `0.5*coulomb*Z_sender*Z_receiver/r` times the sum of screened
exponentials `coefficient*exp(-decay*r/screening_length)` and the same polynomial
cutoff formula, using the sum of the two radii as its cutoff. Sum incoming
edge terms at the receiver. The graph itself uses the model's radial cutoff.

Per atom, the interaction term is `scale * (readout1 + readout2 + repulsion)
+ shift`. The total adds the reference energy of every atom. The force is
the negative positional derivative. The configurational virial sums
`-displacement ⊗ energy_gradient` over the directed edges, including self-images.

Validation structures, graphs, reference observables and timings use separate
local files. Julia reconstructs sparse contraction and tensor-product terms,
element-pair coefficients and runtime workspace from model data.
