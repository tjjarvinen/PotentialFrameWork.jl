struct DensePullbackScratch{T}
    activations::Vector{Vector{T}}
    bars::Vector{Vector{T}}
    preactivation::Vector{T}
end

function DensePullbackScratch(stages::Vector{DenseStage{T}},
                              activations=[zeros(T, size(stage.weights, 1)) for stage in stages];
                              recompute=true) where {T}
    widths = [size(stage.weights, 1) for stage in stages]
    width = recompute ? maximum((widths[k] for k in eachindex(stages) if !iszero(stages[k].silu_scale)); init=0) : 0
    DensePullbackScratch(activations,
        [zeros(T, n) for n in (size(first(stages).weights, 2), widths...)], zeros(T, width))
end

# Readouts use the recomputation path. Radial pullbacks can supply SiLU slopes.
function dense_pullback!(scratch, stages, input, factors=nothing)
    for k in reverse(eachindex(stages))
        stage = stages[k]
        source = k == 1 ? input : scratch.activations[k-1]
        bar = scratch.bars[k+1]
        if !isnothing(factors)
            factor = factors[k]
            isnothing(factor) || (bar .*= factor)
        elseif !iszero(stage.silu_scale)
            pre = view(scratch.preactivation, 1:length(bar))
            mul!(pre, stage.weights, source)
            for i in eachindex(bar)
                x = pre[i]
                s = inv(1 + exp(-x))
                bar[i] *= stage.silu_scale * s * (1 + x*(1-s))
            end
        end
        mul!(scratch.bars[k], transpose(stage.weights), bar)
    end
    first(scratch.bars)
end

function seed_readout!(bar, scratch, stages, scalar, seed)
    iszero(seed) && return
    input = vec(scalar)
    value = input
    for (out, stage) in zip(scratch.activations, stages)
        value = dense_stage!(out, stage, value)
    end
    last(scratch.bars)[1] = seed
    bar .+= reshape(dense_pullback!(scratch, stages, input), size(bar))
    nothing
end

@inline function contract_term_pullback!(density_bar, term, density, weights, species, c, seed)
    weight = seed * term.coefficient * weights[term.path,c,species]
    # One contribution per occurrence. Products excluding that occurrence are
    # valid for repeated angular indices and for zero-valued factors.
    for i in eachindex(term.angular)
        value = weight
        for j in eachindex(term.angular)
            i == j || (value *= density[term.angular[j],c])
        end
        density_bar[term.angular[i],c] += value
    end
end

function contract_pullback!(density_bar, orders, density, species, bar)
    for order in orders, term in order.terms, c in axes(bar, 2)
        contract_term_pullback!(density_bar, term, density, order.weights, species, c, bar[term.output,c])
    end
end

function update_pullback!(density_bar, contracted_bar, center_bar, update::LocalUpdate{T}, density, species, out_bar) where {T}
    fill!(density_bar, 0)
    for b in eachindex(out_bar)
        mul!(contracted_bar[b], out_bar[b], update.mix[b])
        contract_pullback!(density_bar, update.orders[b], density, species, contracted_bar[b])
        if !isnothing(center_bar) && !isnothing(update.residual) && update.residual_input[b] != 0
            mul!(center_bar[update.residual_input[b]], out_bar[b], view(update.residual[b], :, :, species), one(T), one(T))
        end
    end
end

function interaction_pullback!(scratch, interaction, density_bar, species, cached_density=nothing)
    offset = 0
    denominator_bar = zero(scratch.denominator)
    for b in eachindex(interaction.density)
        p = scratch.post[b]
        q = view(density_bar, offset+1:offset+size(p, 1), :)
        if !isnothing(interaction.selector)
            mul!(scratch.selected[b], q, view(interaction.selector[b], :, :, species))
            q = scratch.selected[b]
        end
        if !isnothing(interaction.density_weights)
            normalized = isnothing(cached_density) ? p :
                         view(cached_density, offset+1:offset+size(p, 1), :)
            denominator_bar -= dot(normalized, q) / scratch.denominator
        end
        for (m, target) in enumerate(interaction.post_targets)
            target == b || continue
            mul!(scratch.message[m], q, interaction.post[m], inv(scratch.denominator), zero(scratch.denominator))
        end
        offset += size(p, 1)
    end
    denominator_bar
end

cutoff_derivative(basis, r) = cutoff_derivative(basis.cutoff, basis.cutoff_power, r)

function cutoff_derivative(cutoff, p, r::T) where {T}
    r >= cutoff && return zero(r)
    q = r / cutoff
    T(-p*(p+1)*(p+2))/2 * q^(p-1) * (1-q)^2 / cutoff
end

@inline function basis_channel_derivative(basis, frequency, distance, distance_derivative,
                                          envelope, envelope_derivative)
    s, c = sincos(frequency*distance)
    value = basis.prefactor * s / distance
    derivative = (basis.prefactor * frequency * c - value) / distance * distance_derivative
    basis.envelope_at_basis ? envelope*derivative + envelope_derivative*value : derivative
end

function radial_pullback(basis, r, envelope, envelope_bar, radial_bar, sender, receiver)
    envelope_derivative = cutoff_derivative(basis, r)
    distance, distance_derivative = transform_distance(basis.transform, r, sender, receiver)
    result = envelope_bar * envelope_derivative
    for k in eachindex(radial_bar)
        derivative = basis_channel_derivative(basis, basis.frequencies[k], distance, distance_derivative,
                                              envelope, envelope_derivative)
        result += radial_bar[k] * derivative
    end
    result
end

# Differentiate the Cartesian polynomials in harmonics! on the unit sphere,
# then apply the Jacobian of d / norm(d).
function harmonic_pullback(bar, unit, r::T) where {T}
    length(bar) == 1 && return zero(unit)
    x, y, z = unit
    dx = SVector(one(T), zero(T), zero(T))
    dy = SVector(zero(T), one(T), zero(T))
    dz = SVector(zero(T), zero(T), one(T))
    s1 = sqrt(T(3))
    g = s1 * SVector(bar[2], bar[3], bar[4])
    if length(bar) >= 9
        s2 = sqrt(T(5))
        da = s1*(z*dx + x*dz)
        db = s1*(z*dz - x*dx)
        dy2 = 2y*dy
        dx2z2 = 2x*dx + 2z*dz
        g += s2 * (bar[5]*da + bar[6]*s1*(y*dx + x*dy) +
                   bar[7]*(dy2 - dx2z2/2) + bar[8]*s1*(z*dy + y*dz) + bar[9]*db)
        if length(bar) >= 16
            s3 = sqrt(T(7))
            a = s1*x*z
            b = s1*(z*z-x*x)/2
            y2 = y*y
            x2z2 = x*x + z*z
            t = 4y2 - x2z2
            dt = 4dy2 - dx2z2
            g += s3 * (
                bar[10]*sqrt(T(5)/6)*(z*da + a*dz + x*db + b*dx) +
                bar[11]*sqrt(T(5))*(y*da + a*dy) +
                bar[12]*sqrt(T(3)/8)*(t*dx + x*dt) +
                bar[13]*((2y2 - 3x2z2)*dy + y*(2dy2 - 3dx2z2))/2 +
                bar[14]*sqrt(T(3)/8)*(t*dz + z*dt) +
                bar[15]*sqrt(T(5))*(y*db + b*dy) +
                bar[16]*sqrt(T(5)/6)*(z*db + b*dz - x*da - a*dx))
        end
    end
    (g - unit*dot(unit, g)) / r
end

struct LayerPullbackScratch{T,F}
    forward::InteractionScratch{T}
    density_bar::Matrix{T}
    contracted_bar::Features{T}
    lifted_bar::Features{T}
    harmonic_bar::Vector{T}
    radial::DensePullbackScratch{T}
    readout::DensePullbackScratch{T}
    site_bar::Features{T}
    factors::F
end

activation_factors(stages::Vector{DenseStage{T}}) where {T} = Union{Nothing,Vector{T}}[
    iszero(stage.silu_scale) ? nothing : zeros(T, size(stage.weights, 1)) for stage in stages
]

function LayerPullbackScratch(layer::MACELayer{T}, basis, readout, reuse_silu=true, exact=true) where {T}
    interaction, update = layer.interaction, layer.update
    forward = InteractionScratch(interaction, basis)
    radial = DensePullbackScratch(interaction.radial, forward.mlp; recompute=exact && !reuse_silu)
    factors = exact && reuse_silu ? activation_factors(interaction.radial) : nothing
    LayerPullbackScratch(forward, similar(forward.density), features(update.contracted, T),
        features(interaction.lifted, T), similar(forward.harmonic), radial,
        DensePullbackScratch(readout), features(update.output, T), factors)
end

function tensor_product_pullback!(scratch, interaction, lifted, radial, envelope)
    forward = scratch.forward
    harmonic_bar = fill!(scratch.harmonic_bar, 0)
    radial_bar = fill!(last(scratch.radial.bars), 0)
    foreach(x -> fill!(x, 0), scratch.lifted_bar)
    for path in interaction.paths
        input = lifted[path.input]
        input_bar = scratch.lifted_bar[path.input]
        message_bar = forward.message[path.output]
        start = interaction.edge[path.harmonic].L^2
        @inbounds for term in path.terms
            o, a = term.output, term.input
            j = start+term.harmonic
            h = forward.harmonic[j]
            harmonic_seed = zero(h)
            for c in axes(input, 2)
                k = path.radial_start+c-1
                weight = term.coefficient * message_bar[o,c]
                w = radial[k] * envelope
                input_bar[a,c] += weight * h * w
                harmonic_seed += weight * input[a,c] * w
                radial_bar[k] += weight * input[a,c] * h
            end
            harmonic_bar[j] += harmonic_seed
        end
    end
    radial_bar
end

"""Accumulate a sender feature cotangent and return the e3nn displacement cotangent."""
function edge_pullback!(scratch, interaction, basis, sender, sender_bar, displacement::SVector{3,T},
                        sender_z, receiver_z, denominator_bar, projected=nothing, mode=nothing) where {T}
    forward = scratch.forward
    r, envelope, radial = edge_intermediates!(forward, interaction, basis, displacement, sender_z, receiver_z, mode, scratch.factors)
    lifted = sender_projection!(forward, interaction, sender, projected)
    radial_bar = tensor_product_pullback!(scratch, interaction, lifted, radial, basis.envelope_at_basis ? one(T) : envelope)
    envelope_bar = zero(T)
    if !basis.envelope_at_basis
        envelope_bar = dot(radial_bar, radial)
        radial_bar .*= envelope
    end
    if !isnothing(sender_bar)
        for b in eachindex(sender_bar)
            mul!(sender_bar[b], scratch.lifted_bar[b], interaction.lift[b], one(T), one(T))
        end
    end
    gradient = radial_network_pullback!(scratch, interaction, basis, r, envelope, envelope_bar,
                                        radial_bar, sender_z, receiver_z, denominator_bar, mode)
    unit = displacement / r
    gradient * unit + harmonic_pullback(scratch.harmonic_bar, unit, r)
end

function radial_network_pullback!(scratch, interaction, basis, r, envelope, envelope_bar,
                                  radial_bar, sender, receiver, denominator_bar, ::Nothing)
    basis_bar = dense_pullback!(scratch.radial, interaction.radial, scratch.forward.radial, scratch.factors)
    density_radial_pullback!(basis_bar, scratch.forward, interaction, basis, r, envelope,
                             envelope_bar, sender, receiver, denominator_bar)
end

function density_radial_pullback!(basis_bar, forward, interaction, basis, r, envelope,
                                  envelope_bar, sender, receiver, denominator_bar)
    if !isnothing(interaction.density_weights)
        x = dot(interaction.density_weights, forward.radial)
        density = tanh(x*x)
        factor = denominator_bar * 2x * (1-density^2)
        if !basis.envelope_at_basis
            envelope_bar += denominator_bar * density
            factor *= envelope
        end
        basis_bar .+= factor .* interaction.density_weights
    end
    radial_pullback(basis, r, envelope, envelope_bar, basis_bar, sender, receiver)
end
