convert_optional_array(::Type{T}, values) where {T} = isnothing(values) ? nothing : T.(values)
convert_species_maps(::Type{T}, maps) where {T} = isnothing(maps) ? nothing : [T.(x) for x in maps]

function convert_transform(::Type{T}, transform) where {T}
    isnothing(transform) && return nothing
    AgnesiTransform(T(transform.a), T(transform.p), T(transform.q), T.(transform.radii))
end

function convert_repulsion(::Type{T}, repulsion) where {T}
    isnothing(repulsion) && return nothing
    # Screening and prefactors are the stored ZBL coefficients. The checkpoint
    # derives them from atomic numbers and constants independent of the radii.
    ZBLRepulsion(repulsion.power, T.(repulsion.coefficients), T.(repulsion.decays),
                 T.(repulsion.radii), T.(repulsion.inverse_screening), T.(repulsion.prefactors))
end

convert_stages(::Type{T}, stages) where {T} =
    [DenseStage(T.(stage.weights), T(stage.silu_scale)) for stage in stages]

function convert_path(::Type{T}, path) where {T}
    terms = [TPTerm(term.output, term.input, term.harmonic, T(term.coefficient)) for term in path.terms]
    TPPath(path.input, path.harmonic, path.output, path.radial_start, terms)
end

function convert_order(::Type{T}, order::ContractionOrder{D,N}) where {T,D,N}
    terms = [ContractionTerm(term.output, term.angular, term.path, T(term.coefficient)) for term in order.terms]
    ContractionOrder(order.table_shape, terms, T.(order.weights))
end

function convert_layer(::Type{T}, layer) where {T}
    i, u = layer.interaction, layer.update
    interaction = Interaction(copy(i.input), copy(i.lifted), copy(i.edge), copy(i.message), copy(i.density),
        [T.(x) for x in i.lift], [convert_path(T, path) for path in i.paths],
        convert_stages(T, i.radial), [T.(x) for x in i.post], T(i.average_neighbors),
        convert_species_maps(T, i.selector), copy(i.post_targets), convert_optional_array(T, i.density_weights))
    orders = [SupportedOrder{T}[convert_order(T, order) for order in block] for block in u.orders]
    update = LocalUpdate(copy(u.contracted), copy(u.output), orders, [T.(x) for x in u.mix],
                         convert_species_maps(T, u.residual), copy(u.residual_input))
    MACELayer(interaction, update)
end

"""
    convert_precision(T, model::MACEModel)
    convert_precision(T, calculator::MACECalculator)

Copy a direct-radial CPU MACE model or calculator into scalar type `Float32`
or `Float64`. Geometry and periodic images are built in FP64. Each complete
image displacement is rounded to `T` before radial and angular evaluation.
Energy, force and virial reductions use `T`. Checkpoints load in FP64.

Spline-backed calculators require conversion from their direct-radial model.
"""
function convert_precision(::Type{T}, model::MACEModel) where {T}
    check_precision(T)
    b = model.basis
    basis = RadialBasis(T(b.cutoff), T.(b.frequencies), T(b.prefactor), b.cutoff_power,
                        b.envelope_at_basis, convert_transform(T, b.transform))
    MACEModel(copy(model.species), basis, map(layer -> convert_layer(T, layer), model.layers),
              T.(model.embedding), map(stages -> convert_stages(T, stages), model.readouts),
              T.(model.atomic_energies), T(model.scale), T(model.shift), convert_repulsion(T, model.repulsion))
end

function convert_precision(::Type{T}, calc::MACECalculator) where {T}
    isnothing(calc.radial_mode) ||
        throw(ArgumentError("MACE precision conversion requires the direct-radial model; use spline_calculator(T, direct) for typed splines"))
    MACECalculator(convert_precision(T, mace_model(calc)), nothing, calc.checkpoint_sha256)
end
