"""A block of real irreducible features, with component × channel storage."""
struct Irrep
    L::Int
    parity::Int
    channels::Int
    function Irrep(L, parity, channels)
        L >= 0 && parity in (-1, 1) && channels > 0 ||
            throw(ArgumentError("invalid MACE irrep ($L, $parity, $channels)"))
        new(L, parity, channels)
    end
end
components(ir::Irrep) = 2ir.L + 1
same_irrep(a::Irrep, b::Irrep) = a.L == b.L && a.parity == b.parity

const Features{T} = Vector{Matrix{T}}
features(layout, ::Type{T}=Float64) where {T} = [zeros(T, components(ir), ir.channels) for ir in layout]

struct TPTerm{T}
    output::Int
    input::Int
    harmonic::Int
    coefficient::T
end

struct TPPath{T}
    input::Int
    harmonic::Int
    output::Int
    radial_start::Int
    terms::Vector{TPTerm{T}}
end

function TPPath(input, harmonic, output, radial_start, coefficients::Array{T,3}) where {T}
    terms = TPTerm{T}[TPTerm(Tuple(i)..., coefficients[i]) for i in findall(!iszero, coefficients)]
    TPPath(input, harmonic, output, radial_start, terms)
end

struct AgnesiTransform{T}
    a::T
    p::T
    q::T
    radii::Vector{T}
end

struct ZBLRepulsion{T}
    power::Int
    coefficients::Vector{T}
    decays::Vector{T}
    radii::Vector{T}
    inverse_screening::Matrix{T}
    prefactors::Matrix{T}
end

struct RadialBasis{T}
    cutoff::T
    frequencies::Vector{T}
    prefactor::T
    cutoff_power::Int
    envelope_at_basis::Bool
    transform::Union{Nothing,AgnesiTransform{T}}
end
RadialBasis(cutoff, frequencies, prefactor, power, at_basis) =
    RadialBasis(cutoff, frequencies, prefactor, power, at_basis, nothing)

transform_distance(::Nothing, r, sender, receiver) = (r, one(r))

function transform_distance(transform::AgnesiTransform, r, sender, receiver)
    x = 2r / (transform.radii[sender] + transform.radii[receiver])
    p, q = transform.p, transform.q
    u = x^(q-p)
    v = transform.a * x^q / (1 + u)
    distance = inv(1 + v)
    derivative = -distance^2 * v * (q - (q-p)*u/(1+u)) / r
    distance, derivative
end

struct DenseStage{T}
    weights::Matrix{T}
    silu_scale::T # zero denotes the identity activation
end

DenseStage(weights::Matrix{T}, scale::Real) where {T} = DenseStage{T}(weights, T(scale))

struct Interaction{T}
    input::Vector{Irrep}
    lifted::Vector{Irrep}
    edge::Vector{Irrep}
    message::Vector{Irrep}
    density::Vector{Irrep}
    lift::Vector{Matrix{T}}
    paths::Vector{TPPath{T}}
    radial::Vector{DenseStage{T}}
    post::Vector{Matrix{T}}
    average_neighbors::T
    selector::Union{Nothing,Vector{Array{T,3}}}
    post_targets::Vector{Int}
    density_weights::Union{Nothing,Vector{T}}
end

Interaction(input, lifted, edge, message, density, lift::Vector{Matrix{T}}, paths, radial,
            post, average, selector, targets, weights) where {T} =
    Interaction{T}(input, lifted, edge, message, density, lift, paths, radial,
                   post, average, selector, targets, weights)

Interaction(input, lifted, edge, message, density, lift, paths, radial, post, average, selector) =
    Interaction(input, lifted, edge, message, density, lift, paths, radial, post, average,
                selector, collect(eachindex(post)), nothing)

struct ContractionTerm{D,T}
    output::Int
    angular::NTuple{D,Int}
    path::Int
    coefficient::T
end

struct ContractionOrder{D,N,T}
    table_shape::NTuple{D,Int} # output, path and D-2 angular dimensions
    terms::Vector{ContractionTerm{N,T}}
    weights::Array{T,3} # path × channel × species
end

function ContractionOrder(table::Array{T,N}, weights::Array{T,3}) where {T,N}
    terms = ContractionTerm{N-2,T}[]
    for index in findall(!iszero, table)
        indices = Tuple(index)
        push!(terms, ContractionTerm(first(indices), indices[2:end-1], last(indices), table[index]))
    end
    ContractionOrder(size(table), terms, weights)
end

const SupportedOrder{T} = Union{ContractionOrder{3,1,T},ContractionOrder{4,2,T},ContractionOrder{5,3,T}}

struct LocalUpdate{T}
    contracted::Vector{Irrep}
    output::Vector{Irrep}
    orders::Vector{Vector{SupportedOrder{T}}}
    mix::Vector{Matrix{T}}
    residual::Union{Nothing,Vector{Array{T,3}}}
    residual_input::Vector{Int}
end

LocalUpdate(contracted, output, orders, mix::Vector{Matrix{T}}, residual, residual_input) where {T} =
    LocalUpdate{T}(contracted, output, orders, mix, residual, residual_input)

LocalUpdate(contracted, output, orders, mix, residual) =
    LocalUpdate(contracted, output, orders, mix, residual, collect(eachindex(output)))

struct MACELayer{T}
    interaction::Interaction{T}
    update::LocalUpdate{T}
end

cutoff_envelope(basis, r) = cutoff_envelope(basis.cutoff, basis.cutoff_power, r)

function cutoff_envelope(cutoff, p, r::T) where {T}
    r >= cutoff && return zero(r)
    q = r / cutoff
    1 - (T((p+1)*(p+2))/2)*q^p + p*(p+2)*q^(p+1) - (T(p*(p+1))/2)*q^(p+2)
end

function radial_basis!(out, basis, r, sender=0, receiver=0)
    envelope = cutoff_envelope(basis, r)
    distance, _ = transform_distance(basis.transform, r, sender, receiver)
    for k in eachindex(out)
        value = basis.prefactor * (sin(basis.frequencies[k]*distance) / distance)
        out[k] = basis.envelope_at_basis ? envelope * value : value
    end
    envelope
end

silu(x) = x / (1 + exp(-x))
function dense_stage!(out, stage, input)
    mul!(out, stage.weights, input)
    iszero(stage.silu_scale) || (out .= stage.silu_scale .* silu.(out))
    out
end

# Real, component-normalized e3nn harmonics in Cartesian x,y,z convention.
# These polynomials are evaluated group by group in e3nn component order.
function harmonics!(out, d, r::T) where {T}
    x, y, z = d / r
    out[1] = one(T)
    length(out) == 1 && return out
    out[2], out[3], out[4] = sqrt(T(3))*x, sqrt(T(3))*y, sqrt(T(3))*z
    length(out) == 4 && return out
    y2 = y*y
    x2z2 = x*x + z*z
    a = sqrt(T(3))*x*z
    b = sqrt(T(3))*(z*z - x*x)/2
    s2 = sqrt(T(5))
    out[5], out[6], out[7], out[8], out[9] =
        s2*a, s2*sqrt(T(3))*x*y, s2*(y2 - x2z2/2), s2*sqrt(T(3))*y*z, s2*b
    length(out) == 9 && return out
    s3 = sqrt(T(7))
    out[10], out[11], out[12], out[13], out[14], out[15], out[16] =
        s3*sqrt(T(5)/6)*(a*z + b*x), s3*sqrt(T(5))*a*y,
        s3*sqrt(T(3)/8)*(4y2 - x2z2)*x, s3*y*(2y2 - 3x2z2)/2,
        s3*sqrt(T(3)/8)*z*(4y2 - x2z2), s3*sqrt(T(5))*b*y,
        s3*sqrt(T(5)/6)*(b*z - a*x)
    out
end

mutable struct InteractionScratch{T}
    radial::Vector{T}
    harmonic::Vector{T}
    mlp::Vector{Vector{T}}
    lifted::Features{T}
    message::Features{T}
    post::Features{T}
    selected::Features{T}
    density::Matrix{T} # angular component (all blocks) × channel
    denominator::T
end

function InteractionScratch(interaction::Interaction{T}, basis) where {T}
    ir = interaction.density
    InteractionScratch(zeros(T, length(basis.frequencies)), zeros(T, sum(components, interaction.edge)),
        [zeros(T, size(stage.weights, 1)) for stage in interaction.radial],
        features(interaction.lifted, T), features(interaction.message, T), features(ir, T), features(ir, T),
        zeros(T, sum(components, ir), first(ir).channels), interaction.average_neighbors)
end

function radial_network!(scratch, interaction, basis, r, sender, receiver, factors)
    envelope = radial_basis!(scratch.radial, basis, r, sender, receiver)
    input = scratch.radial
    for (k, stage) in enumerate(interaction.radial)
        out = scratch.mlp[k]
        factor = isnothing(factors) ? nothing : factors[k]
        if isnothing(factor)
            dense_stage!(out, stage, input)
        else
            mul!(out, stage.weights, input)
            for i in eachindex(out, factor)
                z = out[i]
                sigmoid = inv(1 + exp(-z))
                out[i] = stage.silu_scale * (z * sigmoid)
                factor[i] = stage.silu_scale * sigmoid * (1 + z*(1-sigmoid))
            end
        end
        input = out
    end
    envelope, input
end

function edge_intermediates!(scratch, interaction, basis, displacement, sender, receiver,
                             mode=nothing, factors=nothing)
    r = norm(displacement)
    r > 0 || throw(DomainError(r, "MACE requires distinct positions on active edges"))
    envelope, radial = edge_radial!(scratch, interaction, basis, r, sender, receiver, mode, factors)
    harmonics!(scratch.harmonic, displacement, r)
    r, envelope, radial
end

edge_radial!(scratch, interaction, basis, r, sender, receiver, ::Nothing, factors) =
    radial_network!(scratch, interaction, basis, r, sender, receiver, factors)

function project_sender!(lifted, interaction, sender)
    for b in eachindex(sender)
        mul!(lifted[b], sender[b], transpose(interaction.lift[b]))
    end
    lifted
end

sender_projection!(scratch, interaction, sender, ::Nothing) =
    project_sender!(scratch.lifted, interaction, sender)
sender_projection!(scratch, interaction, sender, projected::Features) = projected

"""Accumulate one sender's message into the receiving atom's interaction."""
function accumulate_edge!(scratch, interaction, basis, sender, displacement, sender_z, receiver_z,
                          projected=nothing, mode=nothing)
    _, envelope, radial = edge_intermediates!(scratch, interaction, basis, displacement, sender_z, receiver_z, mode)
    if !isnothing(interaction.density_weights)
        x = dot(interaction.density_weights, scratch.radial)
        scratch.denominator += tanh(x*x) * (basis.envelope_at_basis ? one(envelope) : envelope)
    end
    basis.envelope_at_basis || (radial .*= envelope)
    lifted = sender_projection!(scratch, interaction, sender, projected)
    for path in interaction.paths
        input = lifted[path.input]
        output = scratch.message[path.output]
        # Harmonics use one channel per L and an L² prefix.
        start = interaction.edge[path.harmonic].L^2
        @inbounds for term in path.terms
            o, a, e = term.output, term.input, term.harmonic
            weight = term.coefficient * scratch.harmonic[start+e]
            for c in axes(input, 2)
                output[o,c] += weight * input[a,c] * radial[path.radial_start+c-1]
            end
        end
    end
    nothing
end

"""Normalize the summed messages and pack the angular axis for the contraction."""
function interaction_density!(scratch, interaction, species)
    foreach(x -> fill!(x, 0), scratch.post)
    normalization = inv(scratch.denominator)
    for (b, target) in enumerate(interaction.post_targets)
        mul!(scratch.post[target], scratch.message[b], transpose(interaction.post[b]), normalization, one(normalization))
    end
    offset = 0
    for b in eachindex(interaction.density)
        p = scratch.post[b]
        if !isnothing(interaction.selector)
            q = scratch.selected[b]
            mul!(q, p, transpose(view(interaction.selector[b], :, :, species)))
            p = q
        end
        for c in axes(p, 2), m in axes(p, 1)
            scratch.density[offset+m,c] = p[m,c]
        end
        offset += size(p, 1)
    end
    scratch.density
end

@inline function add_term!(out, term::ContractionTerm, density, weights, species, c)
    value = term.coefficient * weights[term.path,c,species]
    for angular in term.angular
        value *= density[angular,c]
    end
    out[term.output,c] += value
end

function contract!(out, orders, density, species)
    fill!(out, 0)
    for order in orders, term in order.terms, c in axes(out, 2)
        add_term!(out, term, density, order.weights, species, c)
    end
    out
end

"""Apply local symmetric contractions, channel mixing and the optional center residual."""
function update_features!(out, contracted, update::LocalUpdate{T}, density, center, species) where {T}
    for b in eachindex(out)
        contract!(contracted[b], update.orders[b], density, species)
        mul!(out[b], contracted[b], transpose(update.mix[b]))
        if !isnothing(update.residual) && update.residual_input[b] != 0
            mul!(out[b], center[update.residual_input[b]], transpose(view(update.residual[b], :, :, species)), one(T), one(T))
        end
    end
    out
end

# Each directed image carries half the pair energy. The model scale is
# applied alongside the learned readouts, before adding atomic references.
function repulsion_edge(repulsion, r, sender, receiver)
    cutoff = repulsion.radii[sender] + repulsion.radii[receiver]
    r >= cutoff && return (zero(r), zero(r))
    inv_a = repulsion.inverse_screening[sender, receiver]
    phi = dphi = zero(r)
    for (coefficient, decay) in zip(repulsion.coefficients, repulsion.decays)
        slope = -decay * inv_a
        value = coefficient * exp(slope*r)
        phi += value
        dphi += slope * value
    end
    envelope = cutoff_envelope(cutoff, repulsion.power, r)
    envelope_derivative = cutoff_derivative(cutoff, repulsion.power, r)
    prefactor = repulsion.prefactors[sender, receiver] / r
    energy = prefactor * phi * envelope
    derivative = prefactor * (dphi * envelope + phi * envelope_derivative) - energy/r
    energy, derivative
end
