const OFF23_SMALL_SHA256 = "165cce4cfec5a34b9c64d4ebf95de15d71106bb584b7291c8470f0749977c46f"

struct MACEFixture
    directory::String
    metadata::Dict{String,Any}
end
MACEFixture(directory) = MACEFixture(directory, TOML.parsefile(joinpath(directory, "manifest.toml")))

require_fixture(condition, detail) = condition || throw(ArgumentError("OFF23 Small fixture: $detail"))

function read_array(fixture, name, ::Type{T}, axes, shape=nothing) where {T<:Union{Float64,Int64}}
    manifest = get(fixture.metadata, "arrays", Dict{String,Any}())
    require_fixture(haskey(manifest, name), "missing array $name")
    spec = manifest[name]
    filename = name * ".bin"
    require_fixture(spec["file"] == filename, "unexpected filename for $name")
    require_fixture(spec["dtype"] == (T === Float64 ? "<f8" : "<i8"), "dtype of $name")
    require_fixture(Tuple(spec["axes"]) == axes, "axis order of $name")
    dimensions = Tuple(spec["shape"])
    require_fixture(length(dimensions) == length(axes) &&
                    all(n -> n isa Int && n >= 0, dimensions), "dimensions of $name")
    require_fixture(isnothing(shape) || dimensions == shape, "shape of $name must be $shape")
    path = joinpath(fixture.directory, filename)
    require_fixture(isfile(path) && filesize(path) == sizeof(T)*prod(big, dimensions), "byte size of $name")
    values = reshape(reinterpret(T, ltoh.(reinterpret(UInt64, read(path)))), dimensions)
    require_fixture(all(isfinite, values), "nonfinite values in $name")
    Array(values)
end

function check_irreps(fixture, name, expected)
    ir = read_array(fixture, name, Int64, ("block", "L_parity_channels"), (length(expected), 3))
    require_fixture(all(Tuple(ir[b,:]) == (x.L,x.parity,x.channels) for (b,x) in enumerate(expected)),
                    "irreps of $name")
    expected
end

const CHANNEL_AXES = ("out_channel", "in_channel")
const SPECIES_MAP_AXES = ("out_channel", "in_channel", "species")

function checkpoint_layer(f, i, edge, nz, norm)
    prefix = "layer$(i)_"
    load(name, type, axes, dims) = read_array(f, prefix * name, type, axes, dims)
    c = 96
    scalar = [Irrep(0, 1, c)]
    angular = [Irrep(h.L, h.parity, c) for h in edge]
    input = check_irreps(f, prefix * "input", scalar)
    up = check_irreps(f, prefix * "up", scalar)
    check_irreps(f, prefix * "edge", edge)
    message = check_irreps(f, prefix * "message", angular)
    density = check_irreps(f, prefix * "density", angular)
    output = check_irreps(f, prefix * "output", scalar)
    contracted = check_irreps(f, prefix * "symmetric", scalar)

    channel_map(name, b, species) = load(name * string(b), Float64, SPECIES_MAP_AXES, (c,c,species))
    lift = [dropdims(channel_map("lift", 1, 1); dims=3)]
    post = [dropdims(channel_map("post", b, 1); dims=3) for b in eachindex(density)]
    skip = [channel_map("skip", b, nz) for b in 1:(i == 1 ? length(density) : 1)]
    mix = [dropdims(channel_map("mix", 1, 1); dims=3)]

    instructions = load("paths", Int64, ("path", "input_edge_output_radial_start"), (length(edge), 4))
    paths = map(eachindex(edge)) do p
        a, b, o, start = instructions[p,:]
        require_fixture((a,b,o,start) == (1,p,p,1+(p-1)*c), "tensor-product path $i/$p")
        C = load("cg$p", Float64, ("out_component", "input_component", "edge_component"),
                 (components(message[o]), components(up[a]), components(edge[b])))
        TPPath(a,b,o,start,C)
    end

    widths = (8,64,64,64,c*length(paths))
    activations = load("radial_activations", Float64, ("stage",), (length(widths)-1,))
    require_fixture(all(>(0), activations[1:end-1]) && iszero(last(activations)), "radial activations")
    radial = [DenseStage(load("radial$j", Float64, CHANNEL_AXES, (widths[j+1], widths[j])),
                         activations[j]) for j in eachindex(activations)]
    require_fixture(load("orders", Int64, ("block",), (1,)) == [3], "contraction order")
    nangular = sum(components, density)
    orders = SupportedOrder{Float64}[]
    for (degree, npaths) in enumerate((1,4,23))
        axes = ("out_component", ntuple(k -> "angular$k", degree)..., "path")
        shape = (1, ntuple(_ -> nangular, degree)..., npaths)
        U = load("U1_$degree", Float64, axes, shape)
        W = load("W1_$degree", Float64, ("path", "channel", "species"), (npaths,c,nz))
        push!(orders, ContractionOrder(U, W))
    end
    selector = i == 1 ? skip : nothing
    residual = i == 2 ? skip : nothing
    interaction = Interaction(input, up, edge, message, density, lift, paths, radial, post, norm, selector)
    MACELayer(interaction, LocalUpdate(contracted, output, [orders], mix, residual))
end

"""
    load_off23_small(directory) -> MACECalculator

Load the numerical fixture written by `examples/mace/export_off23_small.py`.
The loader checks the pinned checkpoint identity and the supported two-layer
structure, including the dimensions and layout of all required arrays.
"""
function load_off23_small(directory)
    f = MACEFixture(directory)
    meta = f.metadata
    require_fixture(get(meta, "format", "") == "pfw-mace-off23-small-1", "unknown format")
    require_fixture(get(meta, "checkpoint_sha256", "") == OFF23_SMALL_SHA256, "checkpoint fingerprint")
    require_fixture(meta["reference_dtype"] == "float64" && meta["order"] == "column-major",
                    "expected column-major Float64 reference")
    require_fixture(meta["interaction_variants"] ==
                    ["RealAgnosticInteractionBlock", "RealAgnosticResidualInteractionBlock"] &&
                    meta["product_residual"] == [false,true], "interaction or product variant")
    require_fixture(meta["cutoff"] == 4.5 && meta["cutoff_power"] == 5 &&
                    meta["apply_cutoff_at_basis"] === true, "radial cutoff settings")
    norms = meta["average_neighbors"]
    require_fixture(length(norms) == 2 && all(x -> isfinite(x) && x > 0, norms), "neighbor normalization")
    require_fixture(isfinite(meta["bessel_prefactor"]) && meta["bessel_prefactor"] > 0 &&
                    isfinite(meta["readout_activation"]) && meta["readout_activation"] > 0 &&
                    isfinite(meta["scale"]) && isfinite(meta["shift"]), "scalar parameters")
    edges = check_irreps(f, "harmonics", [Irrep(L, (-1)^L, 1) for L in 0:3])
    species = read_array(f, "species", Int64, ("species",), (10,))
    require_fixture(species == [1,6,7,8,9,15,16,17,35,53], "element ordering")
    nz = length(species)
    freq = read_array(f, "bessel_frequencies", Float64, ("radial",), (8,))
    basis = RadialBasis(meta["cutoff"], freq, meta["bessel_prefactor"], meta["cutoff_power"], true)
    embed = read_array(f, "embedding", Float64, ("feature", "species"), (96,nz))
    atomic = read_array(f, "atomic_energies", Float64, ("species",), (nz,))
    layers = ntuple(i -> checkpoint_layer(f, i, edges, nz, norms[i]), 2)
    stage(name, shape, act=0.0) = DenseStage(read_array(f, name, Float64, CHANNEL_AXES, shape), act)
    readouts = ([stage("readout1", (1,96))],
                [stage("readout2_in", (16,96), meta["readout_activation"]), stage("readout2_out", (1,16))])
    MACECalculator(MACEModel(species, basis, layers, embed, readouts, atomic, meta["scale"], meta["shift"]))
end
