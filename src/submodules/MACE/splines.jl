struct RadialSplineTable
    coefficients::Array{Float64,3} # polynomial power × network output × interval
    knots::Vector{Float64}
    inverse_steps::Vector{Float64}
end

struct RadialSplineLayer
    tables::Vector{RadialSplineTable}
    pair_index::Matrix{Int}
end

struct RadialSplines{R}
    layers::NTuple{2,RadialSplineLayer}
    lower::Float64
    upper::Float64
    covered::BitVector
    report::R
end

# Keep ordinary model inspection from mutating a checkpoint backing a spline.
function Base.getproperty(calc::MACECalculator{<:RadialSplines}, name::Symbol)
    name === :model ? deepcopy(mace_model(calc)) : getfield(calc, name)
end

layer_radial_mode(mode::RadialSplines, layer) = mode.layers[layer]
spline_report(calc::MACECalculator) = isnothing(calc.radial_mode) ? nothing : calc.radial_mode.report

@inline function interval(table, r)
    k = min(searchsortedlast(table.knots, r), length(table.inverse_steps))
    inverse_step = table.inverse_steps[k]
    k, clamp((r - table.knots[k]) * inverse_step, 0.0, 1.0), inverse_step
end

function spline_value!(out, table, r)
    k, t, _ = interval(table, r)
    c = table.coefficients
    @inbounds for i in eachindex(out)
        out[i] = muladd(t, muladd(t, muladd(t, c[4,i,k], c[3,i,k]), c[2,i,k]), c[1,i,k])
    end
    out
end

@inline spline_slope(c, i, k, t) = muladd(t, muladd(t, 3c[4,i,k], 2c[3,i,k]), c[2,i,k])

function edge_radial!(scratch, interaction, basis, r, sender, receiver, mode::RadialSplineLayer, factors)
    envelope = if isnothing(interaction.density_weights)
        basis.envelope_at_basis ? 1.0 : cutoff_envelope(basis, r)
    else
        radial_basis!(scratch.radial, basis, r, sender, receiver)
    end
    table = mode.tables[mode.pair_index[sender, receiver]]
    envelope, spline_value!(last(scratch.mlp), table, r)
end

function radial_network_pullback!(scratch, interaction, basis, r, envelope, envelope_bar,
                                  radial_bar, sender, receiver, denominator_bar, mode::RadialSplineLayer)
    table = mode.tables[mode.pair_index[sender, receiver]]
    k, t, inverse_step = interval(table, r)
    c = table.coefficients
    derivative = 0.0
    @inbounds for i in eachindex(radial_bar)
        derivative += radial_bar[i] * spline_slope(c, i, k, t)
    end
    gradient = derivative * inverse_step
    if isnothing(interaction.density_weights)
        gradient + envelope_bar * cutoff_derivative(basis, r)
    else
        basis_bar = fill!(first(scratch.radial.bars), 0)
        gradient + density_radial_pullback!(basis_bar, scratch.forward, interaction, basis, r, envelope,
                                            envelope_bar, sender, receiver, denominator_bar)
    end
end

function check_radial_domain(mode::RadialSplines, workgroups, channels, distances=nothing)
    for channel in channels
        mode.covered[channel] || throw(ArgumentError("MACE spline domain excludes species channel $channel"))
    end
    neighbors = workgroups.neighbours
    env = neighbors.environment
    for i in eachindex(channels)
        for k in env.offsets[1,i]:env.offsets[end,i]-1
            env.active[k] || continue
            r = norm(NL.edge_displacement(neighbors.positions, neighbors.cell, env, i, k))
            mode.lower <= r <= mode.upper ||
                throw(DomainError(r, "active MACE edge is outside spline distance domain [$(mode.lower), $(mode.upper)] Å"))
            if !isnothing(distances)
                pair = mode.layers[1].pair_index[channels[env.neighbours[k]], channels[i]]
                push!(distances[pair], r)
            end
        end
    end
    nothing
end

# Seed the MLP tangent with the physical-distance derivative of the exact basis.
function radial_value_slope!(scratch, tangents, factors, interaction, basis, r, sender, receiver)
    envelope, value = radial_network!(scratch, interaction, basis, r, sender, receiver, factors)
    envelope_slope = cutoff_derivative(basis, r)
    distance, distance_slope = transform_distance(basis.transform, r, sender, receiver)
    input = first(tangents)
    for k in eachindex(input)
        input[k] = basis_channel_derivative(basis, basis.frequencies[k], distance, distance_slope,
                                           envelope, envelope_slope)
    end
    # Retain exact preactivation factors on the same radial forward pass.
    for (k, stage) in enumerate(interaction.radial)
        out = tangents[k+1]
        mul!(out, stage.weights, input)
        isnothing(factors[k]) || (out .*= factors[k])
        input = out
    end
    envelope, envelope_slope, value, input
end

function fill_spline!(table, scratch, tangents, factors, interaction, basis, sender, receiver)
    c, knots = table.coefficients, table.knots
    for k in eachindex(knots)
        _, _, y, dy = radial_value_slope!(scratch, tangents, factors, interaction, basis,
                                         knots[k], sender, receiver)
        for i in eachindex(y, dy)
            if k > 1
                j = k-1
                slope = (knots[k] - knots[j])*dy[i]
                delta = y[i] - c[1,i,j]
                left = c[2,i,j]
                c[3,i,j] = 3delta - 2left - slope
                c[4,i,j] = -2delta + left + slope
            end
            if k < length(knots)
                c[1,i,k] = y[i]
                c[2,i,k] = (knots[k+1] - knots[k])*dy[i]
            end
        end
    end
    table
end

function spline_radial_errors(table, scratch, tangents, factors, interaction, basis,
                              sender, receiver, radial_atol, derivative_atol)
    c, knots = table.coefficients, table.knots
    failures = falses(length(table.inverse_steps))
    out = similar(last(scratch.mlp))
    value_error = slope_error = 0.0
    # Interleave independent off-knot probes, including the first and last intervals.
    for k in axes(c, 3), fraction in (0.21132486540518713, 0.5, 0.7886751345948129)
        r = knots[k] + fraction*(knots[k+1] - knots[k])
        envelope, de, exact, slope = radial_value_slope!(scratch, tangents, factors, interaction, basis,
                                                        r, sender, receiver)
        spline_value!(out, table, r)
        interval_index, t, inverse_step = interval(table, r)
        for i in eachindex(out, exact)
            dv = out[i] - exact[i]
            dd = spline_slope(c, i, interval_index, t)*inverse_step - slope[i]
            if !basis.envelope_at_basis
                dd = envelope*dd + de*dv
                dv *= envelope
            end
            value_error = max(value_error, abs(dv))
            slope_error = max(slope_error, abs(dd))
            failures[k] |= !(abs(dv) <= radial_atol && abs(dd) <= derivative_atol)
        end
    end
    value_error, slope_error, failures
end

function spline_pairs(model, channels)
    basis = model.basis
    ids = Dict{Float64,Int}()
    pair_index = zeros(Int, length(model.species), length(model.species))
    representatives = Tuple{Int,Int}[]
    for receiver in channels, sender in channels
        key = isnothing(basis.transform) ? 0.0 : basis.transform.radii[sender] + basis.transform.radii[receiver]
        pair_index[sender, receiver] = get!(ids, key) do
            push!(representatives, (sender, receiver))
            length(representatives)
        end
    end
    pair_index, representatives
end

function spline_layer(interaction, basis, grids, pair_index, representatives, radial_atol, derivative_atol)
    scratch = InteractionScratch(interaction, basis)
    tangents = [similar(scratch.radial), map(similar, scratch.mlp)...]
    factors = activation_factors(interaction.radial)
    value_error = slope_error = 0.0
    failures = BitVector[]
    tables = map(grids, representatives) do knots, (sender, receiver)
        n = length(knots)-1
        coefficients = Array{Float64,3}(undef, 4, length(last(scratch.mlp)), n)
        table = RadialSplineTable(coefficients, knots, inv.(diff(knots)))
        fill_spline!(table, scratch, tangents, factors, interaction, basis, sender, receiver)
        v, d, failed = spline_radial_errors(table, scratch, tangents, factors, interaction, basis,
                                             sender, receiver, radial_atol, derivative_atol)
        value_error = max(value_error, v)
        slope_error = max(slope_error, d)
        push!(failures, failed)
        table
    end
    RadialSplineLayer(tables, pair_index), value_error, slope_error, failures
end

function spline_structure_errors(calculator, sys, expected, tolerances)
    result = spline_validation_result(sys, calculator)
    force_values(x) = Iterators.flatten(x.forces)
    actual = (result.energy, result.interaction, force_values(result), result.virial)
    reference = (expected.energy, expected.interaction, force_values(expected), expected.virial)
    units = (u"eV", u"eV", u"eV/Å", u"eV")
    names = (:energy, :interaction, :force, :virial)
    errors = ntuple(4) do i
        maximum((abs(ustrip(units[i], x-y)) for (x,y) in zip(actual[i], reference[i])); init=0.0)
    end
    passed = all(1:4) do i
        atol, rtol = getproperty(tolerances, names[i])
        all(zip(actual[i], reference[i])) do (x, y)
            abs(ustrip(units[i], x-y)) <= atol + rtol*abs(ustrip(units[i], y))
        end
    end
    passed, NamedTuple{names}(errors)
end

function spline_validation_result(sys, calc)
    workspace = MACEWorkspace()
    result = AC.energy_forces_virial(sys, calc; workspace)
    model = mace_model(calc)
    channels = species_channels(sys, model)
    terms = energy_terms(model, workspace.workgroups, channels)
    merge(result, (; interaction=terms.interaction_energy * u"eV"))
end

function radial_fingerprint(model)
    ctx = SHA.SHA2_256_CTX()
    add(values) = SHA.update!(ctx, reinterpret(UInt8, vec(values)))
    basis = model.basis
    add(Int64[length(model.species), length(basis.frequencies), basis.cutoff_power,
              basis.envelope_at_basis, !isnothing(basis.transform)])
    add(Int64.(model.species))
    add([basis.cutoff, basis.prefactor])
    add(basis.frequencies)
    if !isnothing(basis.transform)
        t = basis.transform
        add([t.a, t.p, t.q])
        add(t.radii)
    end
    for layer in model.layers
        add(Int64[length(layer.interaction.radial)])
        for stage in layer.interaction.radial
            add(Int64[size(stage.weights)...])
            add([stage.silu_scale])
            add(stage.weights)
        end
    end
    bytes2hex(SHA.digest!(ctx))
end

const SPLINE_STRUCTURE_TOLERANCES =
    (energy=(2e-8, 0.0), interaction=(3e-9, 2e-11), force=(3e-9, 2e-11), virial=(3e-9, 2e-11))

"""
    spline_calculator(exact; species, distance_domain, validation_systems, kwargs...)

Build a frozen FP64 calculator from an exact MACE calculator. Supply atomic
numbers, inclusive active-edge bounds in Å, and one or more structures to
validate. Unsupported species or active distances cause a whole-call error.
`radial_atol` and `derivative_atol` bound sampled absolute errors in the
effective radial outputs and their distance derivatives. Set
`structure_tolerances` with `(atol, rtol)` pairs for energy, interaction,
force and virial in Å/eV units. Grid and coefficient storage are limited by
`max_intervals` per table and `max_bytes` in total. Refinement bisects failed
intervals. Set `adaptive=false` to refine on uniform grids and
`max_refinements` to bound the number of refinement passes. Use
`spline_report` for the tested errors.
Build a new spline calculator after editing the original checkpoint weights.
"""
function spline_calculator(exact::MACECalculator; species, distance_domain, validation_systems,
                           radial_atol=1e-9, derivative_atol=2e-6,
                           structure_tolerances=SPLINE_STRUCTURE_TOLERANCES,
                           initial_intervals::Int=64, max_intervals::Int=32768, max_bytes::Int=512*1024^2,
                           adaptive::Bool=true, max_refinements::Int=20)
    isnothing(exact.radial_mode) || throw(ArgumentError("build MACE splines from an exact calculator"))
    model = mace_model(exact)
    model_precision(model) === Float64 || throw(ArgumentError("MACE splines require an FP64 direct-radial calculator"))
    lower, upper = Float64.(distance_domain)
    0 < lower < upper <= model.basis.cutoff || throw(ArgumentError("invalid MACE spline distance domain"))
    2 <= initial_intervals <= max_intervals && max_bytes >= 0 && max_refinements >= 0 ||
        throw(ArgumentError("invalid MACE spline refinement or byte limit"))
    valid_tolerance(x) = isfinite(x) && x >= 0
    all(valid_tolerance, (radial_atol, derivative_atol)) &&
        length(structure_tolerances) == length(SPLINE_STRUCTURE_TOLERANCES) &&
        all(k -> haskey(structure_tolerances, k), keys(SPLINE_STRUCTURE_TOLERANCES)) &&
        all(t -> length(t) == 2 && all(valid_tolerance, t), structure_tolerances) ||
        throw(ArgumentError("invalid MACE spline tolerances"))
    elements = sort!(unique(Int.(collect(species))))
    !isempty(elements) && all(z -> z in model.species, elements) || throw(ArgumentError("invalid MACE spline species domain"))
    channels = [findfirst(==(z), model.species)::Int for z in elements]
    covered = falses(length(model.species))
    covered[channels] .= true
    systems = collect(validation_systems)
    isempty(systems) && throw(ArgumentError("MACE spline conversion requires validation systems"))
    pair_index, representatives = spline_pairs(model, channels)
    widths = map(layer -> size(last(layer.interaction.radial).weights, 1), model.layers)
    lookup_bytes = sizeof(pair_index) + sizeof(covered.chunks)
    counts = ntuple(_ -> fill(initial_intervals, length(representatives)), 2)
    spline_candidate_bytes(widths, counts, lookup_bytes) <= max_bytes ||
        throw(ArgumentError("initial MACE spline candidate exceeds the byte limit"))
    knots = collect(range(lower, upper; length=initial_intervals+1))
    all(i -> knots[i] < knots[i+1], 1:initial_intervals) ||
        throw(ArgumentError("initial MACE spline intervals are below FP64 spacing"))
    grids = map(layer_counts -> [copy(knots) for _ in layer_counts], counts)
    frozen = MACECalculator(deepcopy(model), nothing, exact.checkpoint_sha256)
    # Check validation coverage before evaluating or building candidate tables.
    empty_layers = ntuple(_ -> RadialSplineLayer(RadialSplineTable[], pair_index), 2)
    domain = RadialSplines(empty_layers, lower, upper, covered, nothing)
    validation_distances = [[Float64[] for _ in representatives] for _ in systems]
    expected = map(systems, validation_distances) do sys, distances
        with_mace_execution(sys, frozen) do _, workgroups, channels, _, _
            check_radial_domain(domain, workgroups, channels, distances)
        end
        for r in distances
            sort!(unique!(r))
        end
        spline_validation_result(sys, frozen)
    end
    for refinement in 0:max_refinements
        bytes = Int(spline_candidate_bytes(widths, counts, lookup_bytes))
        result, failure, masks, failed_cases = try_spline_grid(frozen, systems, expected, elements, lower, upper,
                                                  covered, grids, pair_index, representatives,
                                                  radial_atol, derivative_atol, structure_tolerances, bytes)
        isnothing(result) || return result
        if adaptive
            # Refine the intervals exercised by structures that failed the
            # end-to-end gate after passing the radial checks.
            for i in failed_cases, (layer_grids, layer_masks) in zip(grids, masks)
                for (knots, mask, distances) in zip(layer_grids, layer_masks, validation_distances[i])
                    for r in distances
                        mask[min(searchsortedlast(knots, r), length(mask))] = true
                    end
                end
            end
        end
        split_all = !adaptive
        counts = map(masks) do layer
            [length(mask) + (split_all ? length(mask) : count(mask)) for mask in layer]
        end
        if refinement == max_refinements || any(c -> maximum(c) > max_intervals, counts) ||
                spline_candidate_bytes(widths, counts, lookup_bytes) > max_bytes
            throw(ArgumentError("MACE spline refinement exhausted after failing $failure (interval limit $max_intervals, byte limit $max_bytes, refinement limit $max_refinements)"))
        end
        grids = map(grids, masks) do layer_grids, layer_masks
            map((knots, mask) -> refine_spline_grid(knots, mask, split_all), layer_grids, layer_masks)
        end
    end
end

function spline_candidate_bytes(widths, counts, lookup_bytes)
    lookup_bytes + sizeof(Float64) * sum(1:2) do i
        sum(Int128(n)*(4widths[i]+2)+1 for n in counts[i])
    end
end

function refine_spline_grid(knots, mask, split_all)
    refined = Float64[]
    sizehint!(refined, length(knots) + (split_all ? length(mask) : count(mask)))
    for k in eachindex(mask)
        push!(refined, knots[k])
        if split_all || mask[k]
            mid = knots[k] + (knots[k+1]-knots[k])/2
            knots[k] < mid < knots[k+1] || throw(ArgumentError("MACE spline refinement reached FP64 spacing"))
            push!(refined, mid)
        end
    end
    push!(refined, last(knots))
end

function try_spline_grid(frozen, systems, expected, elements, lower, upper, covered, grids,
                         pair_index, representatives, radial_atol, derivative_atol, tolerances, bytes)
    model = frozen.model
    candidates = map(model.layers, grids) do layer, layer_grids
        spline_layer(layer.interaction, model.basis, layer_grids, pair_index, representatives,
                     radial_atol, derivative_atol)
    end
    values, slopes = map(x -> x[2], candidates), map(x -> x[3], candidates)
    masks = map(last, candidates)
    intervals = map(layer -> Tuple(length(mask) for mask in layer), masks)
    if any(layer -> any(any, layer), masks)
        return nothing, "radial checks on grids $intervals: value errors $values, derivative errors $slopes", masks, Int[]
    end
    layers = map(first, candidates)
    candidate = MACECalculator(model, RadialSplines(layers, lower, upper, covered, nothing), frozen.checkpoint_sha256)
    checks = map((sys, ref) -> spline_structure_errors(candidate, sys, ref, tolerances), systems, expected)
    structure_errors = map(last, checks)
    failed_cases = findall(c -> !first(c), checks)
    isempty(failed_cases) || return nothing, "structure checks on grids $intervals: $structure_errors", masks, failed_cases
    species_pairs = Tuple((model.species[i], model.species[j]) for (i,j) in representatives)
    report = (; checkpoint_sha256=frozen.checkpoint_sha256, radial_sha256=radial_fingerprint(model),
              species=Tuple(elements), distance_domain=(lower, upper),
              intervals, table_representatives=species_pairs, tables_per_layer=length(representatives), table_bytes=bytes,
              radial_atol, derivative_atol, structure_tolerances=tolerances,
              value_errors=values, derivative_errors=slopes, structure_errors=Tuple(structure_errors))
    calculator = MACECalculator(model, RadialSplines(layers, lower, upper, covered, report), frozen.checkpoint_sha256)
    calculator, "", masks, Int[]
end
