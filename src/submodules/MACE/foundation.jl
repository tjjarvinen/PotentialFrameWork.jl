struct ModelFile
    file::HDF5.File
    id::String
end

function check_model(f, condition, detail)
    condition || throw(ArgumentError("MACE model $(f.id): $detail"))
end

function model_attribute(f, object, name, ::Type{T}) where T
    check_model(f, haskey(HDF5.attributes(object), name), "missing attribute $name")
    value = HDF5.read_attribute(object, name)
    check_model(f, value isa T && (!(value isa AbstractFloat) || isfinite(value)),
                "invalid attribute $name")
    value
end

function model_group(f, name)
    check_model(f, haskey(f.file, name), "missing group $name")
    group = f.file[name]
    if !(group isa HDF5.Group)
        close(group)
        check_model(f, false, "expected group $name")
    end
    group
end

function model_array(f, name, ::Type{T}, axes, shape=nothing) where T
    check_model(f, haskey(f.file, name), "missing dataset $name")
    data = f.file[name]
    try
        check_model(f, data isa HDF5.Dataset && eltype(data) === T && ndims(data) == length(axes),
                    "dtype or rank of $name")
        check_model(f, model_attribute(f, data, "axes", String) == join(axes, ","), "axes of $name")
        dims = reverse(size(data))
        check_model(f, isnothing(shape) || dims == shape, "shape of $name must be $shape, got $dims")
        raw = read(data)
        check_model(f, all(isfinite, raw), "nonfinite values in $name")
        # HDF5.jl presents the C-order file axes in reverse order.
        length(axes) == 1 ? raw : permutedims(raw, reverse(1:length(axes)))
    finally
        close(data)
    end
end

function model_irreps(f, name; unique_blocks=true)
    layout = model_array(f, name, Int64, ("block", "L_parity_channels"))
    check_model(f, size(layout, 2) == 3 && size(layout, 1) > 0, "irrep layout $name")
    check_model(f, all(L -> 0 <= L <= 3, view(layout,:,1)) && all(in((-1,1)), view(layout,:,2)) &&
                   all(>(0), view(layout,:,3)), "unsupported irreps in $name")
    check_model(f, !unique_blocks || allunique(zip(layout[:,1], layout[:,2])), "repeated irreps in $name")
    [Irrep(row...) for row in eachrow(layout)]
end

function irrep_source(f, layout, ir; optional=false)
    b = findfirst(src -> same_irrep(src, ir), layout)
    check_model(f, optional || !isnothing(b), "missing source irrep ($(ir.L), $(ir.parity))")
    isnothing(b) ? 0 : b
end

function model_stages(f, prefix, in_width; out_width=nothing)
    acts = model_array(f, prefix * "_activations", Float64, ("stage",))
    check_model(f, !isempty(acts) && iszero(last(acts)) && all(>=(0), acts), "activations of $prefix")
    stages = DenseStage{Float64}[]
    for (j, act) in enumerate(acts)
        W = model_array(f, prefix * string(j), Float64, CHANNEL_AXES)
        check_model(f, size(W, 2) == in_width && size(W, 1) > 0, "widths of $prefix/$j")
        push!(stages, DenseStage(W, act))
        in_width = size(W, 1)
    end
    check_model(f, isnothing(out_width) || in_width == out_width, "output width of $prefix")
    stages
end

function model_paths(f, prefix, up, edge, message)
    indices = model_array(f, prefix * "paths", Int64, ("path", "input_edge_output_radial_start"))
    check_model(f, size(indices, 2) == 4 && size(indices, 1) > 0, "tensor-product paths in $prefix")
    paths = TPPath{Float64}[]
    offset = 1
    for (p, row) in enumerate(eachrow(indices))
        a, b, o, start = row
        check_model(f, checkbounds(Bool, up, a) && checkbounds(Bool, edge, b) &&
                       checkbounds(Bool, message, o) && start == offset, "indices of $prefix path $p")
        src, h, dst = up[a], edge[b], message[o]
        check_model(f, src.channels == dst.channels && h.channels == 1 &&
                       abs(src.L-h.L) <= dst.L <= src.L+h.L && src.parity*h.parity == dst.parity,
                    "unsupported tensor-product path $prefix/$p")
        C = model_array(f, prefix * "cg$p", Float64, ("out_component", "input_component", "edge_component"),
                        (components(dst), components(src), components(h)))
        push!(paths, TPPath(a,b,o,start,C))
        offset += src.channels
    end
    check_model(f, Set(path.output for path in paths) == Set(eachindex(message)), "message path coverage in $prefix")
    paths, offset - 1
end

function model_orders(f, prefix, density, contracted, species)
    degrees = model_array(f, prefix * "orders", Int64, ("block",), (length(contracted),))
    angular = sum(components, density)
    channels = first(density).channels
    map(eachindex(degrees)) do b
        degree = degrees[b]
        check_model(f, 1 <= degree <= 3 && contracted[b].channels == channels,
                    "contraction order or channels in $prefix block $b")
        orders = SupportedOrder{Float64}[]
        for d in 1:degree
            axes = ("out_component", ntuple(k -> "angular$k", d)..., "path")
            U = model_array(f, prefix * "U$(b)_$d", Float64, axes)
            shape = (components(contracted[b]), ntuple(_ -> angular, d)...)
            check_model(f, size(U)[1:end-1] == shape && size(U, d+2) > 0,
                        "contraction table in $prefix block $b degree $d")
            W = model_array(f, prefix * "W$(b)_$d", Float64, ("path", "channel", "species"),
                            (size(U, d+2), channels, species))
            push!(orders, ContractionOrder(U, W))
        end
        orders
    end
end

function model_layer(f, i, edge, width, nz)
    prefix = "layers/$i/"
    variant, average = model_group(f, "layers/$i") do group
        model_attribute(f, group, "interaction", String),
        model_attribute(f, group, "average_neighbors", Float64)
    end
    density_norm = variant in ("RealAgnosticDensityInteractionBlock", "RealAgnosticDensityResidualInteractionBlock")
    residual = variant in ("RealAgnosticResidualInteractionBlock", "RealAgnosticDensityResidualInteractionBlock")
    check_model(f, density_norm || variant in ("RealAgnosticInteractionBlock", "RealAgnosticResidualInteractionBlock"),
                "unsupported interaction $variant at layer $i")
    check_model(f, average > 0, "nonpositive neighbor normalization in layer $i")
    input = model_irreps(f, prefix * "input")
    up = model_irreps(f, prefix * "up")
    check_model(f, model_irreps(f, prefix * "edge") == edge, "harmonics in layer $i")
    message = model_irreps(f, prefix * "message"; unique_blocks=false)
    density = model_irreps(f, prefix * "density")
    output = model_irreps(f, prefix * "output")
    contracted = model_irreps(f, prefix * "symmetric")
    check_model(f, length(input) == length(up) && all(same_irrep(a,b) for (a,b) in zip(input,up)) &&
                   length(output) == length(contracted) && all(same_irrep(a,b) for (a,b) in zip(output,contracted)) &&
                   all(ir -> ir.channels == first(density).channels, density), "incompatible layouts in layer $i")

    map3(name, b, co, ci, ns) = model_array(f, prefix * name * string(b), Float64, SPECIES_MAP_AXES, (co,ci,ns))
    linear(name, b, dst, src) = dropdims(map3(name, b, dst.channels, src.channels, 1); dims=3)
    lift = [linear("lift", b, up[b], ir) for (b,ir) in enumerate(input)]
    targets = [irrep_source(f, density, ir) for ir in message]
    check_model(f, Set(targets) == Set(eachindex(density)), "density coverage in layer $i")
    post = [linear("post", b, density[targets[b]], ir) for (b,ir) in enumerate(message)]
    mix = [linear("mix", b, output[b], ir) for (b,ir) in enumerate(contracted)]
    sources = residual ? [irrep_source(f, input, ir; optional=true) for ir in output] : Int[]
    skip = residual ? [map3("skip", b, ir.channels, s == 0 ? 0 : input[s].channels, nz)
                       for (b, (ir, s)) in enumerate(zip(output, sources))] : nothing
    selector = residual ? nothing :
        [map3("skip", b, ir.channels, ir.channels, nz) for (b,ir) in enumerate(density)]
    paths, radial_width = model_paths(f, prefix, up, edge, message)
    radial = model_stages(f, prefix * "radial", width; out_width=radial_width)
    weights = density_norm ? model_array(f, prefix * "density_weights", Float64, ("radial",), (width,)) : nothing
    orders = model_orders(f, prefix, density, contracted, nz)
    interaction = Interaction(input, up, edge, message, density, lift, paths, radial, post, average,
                              selector, targets, weights)
    MACELayer(interaction, LocalUpdate(contracted, output, orders, mix, skip, sources))
end

function model_group(action::Function, f, name)
    group = model_group(f, name)
    try
        action(group)
    finally
        close(group)
    end
end

function model_basis(f, nz)
    model_group(f, "radial") do group
        attr(name, type) = model_attribute(f, group, name, type)
        check_model(f, attr("basis", String) == "bessel" && attr("cutoff_kind", String) == "polynomial",
                    "unsupported radial basis or cutoff")
        cutoff, power, prefactor = attr("cutoff", Float64), attr("cutoff_power", Int64), attr("prefactor", Float64)
        placement = attr("cutoff_placement", String)
        check_model(f, cutoff > 0 && 1 <= power <= 32 && prefactor > 0 && placement in ("basis", "message"),
                    "invalid radial cutoff settings")
        frequencies = model_array(f, "radial/frequencies", Float64, ("radial",))
        check_model(f, !isempty(frequencies) && all(>(0), frequencies), "invalid Bessel frequencies")
        kind = attr("transform", String)
        check_model(f, kind in ("identity", "agnesi"), "unsupported distance transform $kind")
        transform = if kind == "agnesi"
            p, q, a = attr("p", Float64), attr("q", Float64), attr("a", Float64)
            radii = model_array(f, "radial/radii", Float64, ("species",), (nz,))
            check_model(f, p > q > 0 && a > 0 && all(>(0), radii), "invalid Agnesi parameters")
            AgnesiTransform(a, p, q, radii)
        else
            nothing
        end
        RadialBasis(cutoff, frequencies, prefactor, power, placement == "basis", transform)
    end
end

function model_repulsion(f, species)
    model_group(f, "repulsion") do group
        attr(name, type) = model_attribute(f, group, name, type)
        kind = attr("kind", String)
        kind == "none" && return nothing
        check_model(f, kind == "zbl", "unsupported repulsion $kind")
        power = attr("cutoff_power", Int64)
        exponent, screening = attr("exponent", Float64), attr("screening_prefactor", Float64)
        coulomb = attr("coulomb", Float64)
        c = model_array(f, "repulsion/coefficients", Float64, ("term",), (4,))
        d = model_array(f, "repulsion/decays", Float64, ("term",), (4,))
        radii = model_array(f, "repulsion/radii", Float64, ("species",), (length(species),))
        check_model(f, 1 <= power <= 32 && exponent > 0 && screening > 0 && coulomb > 0 &&
                       all(>(0), radii) && all(>(0), d) && all(>=(0), c), "invalid ZBL parameters")
        zpow = species .^ exponent
        inverse_screening = [(a+b)/screening for a in zpow, b in zpow]
        prefactors = [0.5*coulomb*a*b for a in species, b in species]
        ZBLRepulsion(power, c, d, radii, inverse_screening, prefactors)
    end
end

function read_model(f)
    h = f.file
    attr(name, type) = model_attribute(f, h, name, type)
    version = attr("schema_version", Int64)
    check_model(f, attr("schema", String) == "pfw-mace" && version == 1, "unsupported HDF5 schema version $version")
    check_model(f, attr("model_class", String) == "ScaleShiftMACE", "unsupported model class")
    check_model(f, attr("original_dtype", String) in ("float32","float64"), "unsupported original dtype")
    for key in ("checkpoint_url", "license", "mace_torch", "pytorch", "e3nn", "exporter_version")
        check_model(f, !isempty(attr(key, String)), "empty $key")
    end
    fingerprint = attr("checkpoint_sha256", String)
    check_model(f, occursin(r"^[0-9a-f]{64}$", fingerprint), "invalid checkpoint fingerprint")
    model_group(f, "layers") do group
        check_model(f, Set(keys(group)) == Set(("1","2")), "expected two layers")
    end
    species = model_array(f, "species", Int64, ("species",))
    check_model(f, !isempty(species) && allunique(species) && all(z -> 1 <= z <= 118, species), "invalid species table")
    nz = length(species)
    basis = model_basis(f, nz)
    edge = model_irreps(f, "harmonics")
    check_model(f, edge == [Irrep(L, (-1)^L, 1) for L in 0:length(edge)-1], "unsupported harmonic layout")
    layers = ntuple(i -> model_layer(f, i, edge, length(basis.frequencies), nz), 2)
    first, second = layers
    check_model(f, length(first.interaction.input) == 1 && same_irrep(only(first.interaction.input), Irrep(0,1,1)) &&
                   first.update.output == second.interaction.input, "embedding or layer connectivity")
    embedding = model_array(f, "embedding", Float64, ("feature", "species"), (only(first.interaction.input).channels,nz))
    atomic = model_array(f, "atomic_energies", Float64, ("species",), (nz,))
    readouts = ntuple(2) do i
        ir = layers[i].update.output
        scalar = irrep_source(f, ir, Irrep(0,1,1))
        model_stages(f, "layers/$i/readout", ir[scalar].channels; out_width=1)
    end
    repulsion = model_repulsion(f, species)
    MACECalculator(MACEModel(Int.(species), basis, layers, embedding, readouts, atomic,
                             attr("scale", Float64), attr("shift", Float64), repulsion), nothing, fingerprint)
end

"""
    load_model(path::AbstractString) -> MACECalculator

Load a model-only PFW MACE HDF5 v1 file into a serial CPU Float64 calculator.
"""
function load_model(path::AbstractString)
    HDF5.h5open(path, "r") do h
        f = ModelFile(h, String(path))
        id = model_attribute(f, h, "model_id", String)
        check_model(f, !isempty(id), "empty model ID")
        read_model(ModelFile(h, id))
    end
end

const FOUNDATION_IDS = ("mace-mp-0-small", "mace-mp-0-medium", "mace-mp-0b3-medium")
const FOUNDATION_ARTIFACTS = normpath(joinpath(@__DIR__, "..", "..", "..", "Artifacts.toml"))

"""
    foundation_model(model_id::AbstractString) -> MACECalculator

Load a named MIT MACE checkpoint, installing its artifact on the first call.
"""
function foundation_model(model_id::AbstractString)
    model_id in FOUNDATION_IDS ||
        throw(ArgumentError("Unknown MACE foundation model $(repr(model_id)). Available IDs: $(join(FOUNDATION_IDS, ", "))"))
    id = String(model_id)
    meta = Artifacts.artifact_meta(id, FOUNDATION_ARTIFACTS)
    isnothing(meta) && throw(ArgumentError("MACE foundation model $id has no artifact binding"))
    hash = Base.SHA1(meta["git-tree-sha1"])
    if !Artifacts.artifact_exists(hash) && !haskey(meta, "download")
        throw(ArgumentError("MACE foundation model $id is awaiting publication. Use load_model with the local HDF5 file."))
    end
    directory = Artifacts.ensure_artifact_installed(id, meta, FOUNDATION_ARTIFACTS)
    load_model(joinpath(directory, "model.h5"))
end
