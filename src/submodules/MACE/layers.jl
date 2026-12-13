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

const Features = Vector{Matrix{Float64}}
features(layout) = [zeros(components(ir), ir.channels) for ir in layout]

struct TPTerm
    output::Int
    input::Int
    harmonic::Int
    coefficient::Float64
end

struct TPPath
    input::Int
    harmonic::Int
    output::Int
    radial_start::Int
    terms::Vector{TPTerm}
end

function TPPath(input, harmonic, output, radial_start, coefficients::Array{Float64,3})
    terms = [TPTerm(Tuple(i)..., coefficients[i]) for i in findall(!iszero, coefficients)]
    TPPath(input, harmonic, output, radial_start, terms)
end

struct AgnesiTransform
    a::Float64
    p::Float64
    q::Float64
    radii::Vector{Float64}
end

struct ZBLRepulsion
    power::Int
    coefficients::Vector{Float64}
    decays::Vector{Float64}
    radii::Vector{Float64}
    inverse_screening::Matrix{Float64}
    prefactors::Matrix{Float64}
end

struct RadialBasis
    cutoff::Float64
    frequencies::Vector{Float64}
    prefactor::Float64
    cutoff_power::Int
    envelope_at_basis::Bool
    transform::Union{Nothing,AgnesiTransform}
end
RadialBasis(cutoff, frequencies, prefactor, power, at_basis) =
    RadialBasis(cutoff, frequencies, prefactor, power, at_basis, nothing)

transform_distance(::Nothing, r, sender, receiver) = (r, 1.0)

function transform_distance(transform::AgnesiTransform, r, sender, receiver)
    x = 2r / (transform.radii[sender] + transform.radii[receiver])
    p, q = transform.p, transform.q
    u = x^(q-p)
    v = transform.a * x^q / (1 + u)
    distance = inv(1 + v)
    derivative = -distance^2 * v * (q - (q-p)*u/(1+u)) / r
    distance, derivative
end

struct DenseStage
    weights::Matrix{Float64}
    silu_scale::Float64 # zero denotes the identity activation
end

struct Interaction
    input::Vector{Irrep}
    lifted::Vector{Irrep}
    edge::Vector{Irrep}
    message::Vector{Irrep}
    density::Vector{Irrep}
    lift::Vector{Matrix{Float64}}
    paths::Vector{TPPath}
    radial::Vector{DenseStage}
    post::Vector{Matrix{Float64}}
    average_neighbors::Float64
    selector::Union{Nothing,Vector{Array{Float64,3}}}
    post_targets::Vector{Int}
    density_weights::Union{Nothing,Vector{Float64}}
end

Interaction(input, lifted, edge, message, density, lift, paths, radial, post, average, selector) =
    Interaction(input, lifted, edge, message, density, lift, paths, radial, post, average,
                selector, collect(eachindex(post)), nothing)

struct ContractionTerm{D}
    output::Int
    angular::NTuple{D,Int}
    path::Int
    coefficient::Float64
end

struct ContractionOrder{D,N}
    table_shape::NTuple{D,Int} # output, path and D-2 angular dimensions
    terms::Vector{ContractionTerm{N}}
    weights::Array{Float64,3} # path × channel × species
end

function ContractionOrder(table::Array{Float64,N}, weights::Array{Float64,3}) where N
    terms = ContractionTerm{N-2}[]
    for index in findall(!iszero, table)
        indices = Tuple(index)
        push!(terms, ContractionTerm(first(indices), indices[2:end-1], last(indices), table[index]))
    end
    ContractionOrder(size(table), terms, weights)
end

const SupportedOrder = Union{ContractionOrder{3,1},ContractionOrder{4,2},ContractionOrder{5,3}}

struct LocalUpdate
    contracted::Vector{Irrep}
    output::Vector{Irrep}
    orders::Vector{Vector{SupportedOrder}}
    mix::Vector{Matrix{Float64}}
    residual::Union{Nothing,Vector{Array{Float64,3}}}
    residual_input::Vector{Int}
end

LocalUpdate(contracted, output, orders, mix, residual) =
    LocalUpdate(contracted, output, orders, mix, residual, collect(eachindex(output)))

struct MACELayer
    interaction::Interaction
    update::LocalUpdate
end

cutoff_envelope(basis, r) = cutoff_envelope(basis.cutoff, basis.cutoff_power, r)

function cutoff_envelope(cutoff, p, r)
    r >= cutoff && return 0.0
    q = r / cutoff
    1 - ((p+1)*(p+2)/2)*q^p + p*(p+2)*q^(p+1) - (p*(p+1)/2)*q^(p+2)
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
function harmonics!(out, d, r)
    x, y, z = d / r
    out[1] = 1.0
    length(out) == 1 && return out
    out[2], out[3], out[4] = sqrt(3.0)*x, sqrt(3.0)*y, sqrt(3.0)*z
    length(out) == 4 && return out
    y2 = y*y
    x2z2 = x*x + z*z
    a = sqrt(3.0)*x*z
    b = sqrt(3.0)*(z*z - x*x)/2
    s2 = sqrt(5.0)
    out[5], out[6], out[7], out[8], out[9] =
        s2*a, s2*sqrt(3.0)*x*y, s2*(y2 - x2z2/2), s2*sqrt(3.0)*y*z, s2*b
    length(out) == 9 && return out
    s3 = sqrt(7.0)
    out[10], out[11], out[12], out[13], out[14], out[15], out[16] =
        s3*sqrt(5/6)*(a*z + b*x), s3*sqrt(5.0)*a*y,
        s3*sqrt(3/8)*(4y2 - x2z2)*x, s3*y*(2y2 - 3x2z2)/2,
        s3*sqrt(3/8)*z*(4y2 - x2z2), s3*sqrt(5.0)*b*y,
        s3*sqrt(5/6)*(b*z - a*x)
    out
end

mutable struct InteractionScratch
    radial::Vector{Float64}
    harmonic::Vector{Float64}
    mlp::Vector{Vector{Float64}}
    lifted::Features
    message::Features
    post::Features
    selected::Features
    density::Matrix{Float64} # angular component (all blocks) × channel
    denominator::Float64
end

function InteractionScratch(interaction, basis)
    ir = interaction.density
    InteractionScratch(zeros(length(basis.frequencies)), zeros(sum(components, interaction.edge)),
        [zeros(size(stage.weights, 1)) for stage in interaction.radial],
        features(interaction.lifted), features(interaction.message), features(ir), features(ir),
        zeros(sum(components, ir), first(ir).channels), interaction.average_neighbors)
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
        scratch.denominator += tanh(x*x) * (basis.envelope_at_basis ? 1.0 : envelope)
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
        mul!(scratch.post[target], scratch.message[b], transpose(interaction.post[b]), normalization, 1.0)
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
function update_features!(out, contracted, update, density, center, species)
    for b in eachindex(out)
        contract!(contracted[b], update.orders[b], density, species)
        mul!(out[b], contracted[b], transpose(update.mix[b]))
        if !isnothing(update.residual) && update.residual_input[b] != 0
            mul!(out[b], center[update.residual_input[b]], transpose(view(update.residual[b], :, :, species)), 1.0, 1.0)
        end
    end
    out
end

# Each directed image carries half the pair energy. The model scale is
# applied alongside the learned readouts, before adding atomic references.
function repulsion_edge(repulsion, r, sender, receiver)
    cutoff = repulsion.radii[sender] + repulsion.radii[receiver]
    r >= cutoff && return (0.0, 0.0)
    inv_a = repulsion.inverse_screening[sender, receiver]
    phi = dphi = 0.0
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
