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

struct TPPath
    input::Int
    harmonic::Int
    output::Int
    radial_start::Int
    coefficients::Array{Float64,3} # output × input × edge components
end

struct RadialBasis
    cutoff::Float64
    frequencies::Vector{Float64}
    prefactor::Float64
    cutoff_power::Int
    envelope_at_basis::Bool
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
end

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
end

struct MACELayer
    interaction::Interaction
    update::LocalUpdate
end

function cutoff_envelope(basis, r)
    r >= basis.cutoff && return 0.0
    q = r / basis.cutoff
    p = basis.cutoff_power
    1 - ((p+1)*(p+2)/2)*q^p + p*(p+2)*q^(p+1) - (p*(p+1)/2)*q^(p+2)
end

function radial_basis!(out, basis, r)
    envelope = cutoff_envelope(basis, r)
    for k in eachindex(out)
        value = basis.prefactor * (sin(basis.frequencies[k]*r) / r)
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

struct InteractionScratch
    radial::Vector{Float64}
    harmonic::Vector{Float64}
    mlp::Vector{Vector{Float64}}
    lifted::Features
    message::Features
    post::Features
    selected::Features
    density::Matrix{Float64} # angular component (all blocks) × channel
end

function InteractionScratch(interaction, basis)
    ir = interaction.density
    InteractionScratch(zeros(length(basis.frequencies)), zeros(sum(components, interaction.edge)),
        [zeros(size(stage.weights, 1)) for stage in interaction.radial],
        features(interaction.lifted), features(interaction.message), features(ir), features(ir),
        zeros(sum(components, ir), first(ir).channels))
end

function edge_intermediates!(scratch, interaction, basis, displacement)
    r = norm(displacement)
    r > 0 || throw(DomainError(r, "MACE requires distinct positions on active edges"))
    envelope = radial_basis!(scratch.radial, basis, r)
    harmonics!(scratch.harmonic, displacement, r)
    input = scratch.radial
    for (out, stage) in zip(scratch.mlp, interaction.radial)
        input = dense_stage!(out, stage, input)
    end
    r, envelope, input
end

function lift_sender!(scratch, interaction, sender)
    for b in eachindex(sender)
        mul!(scratch.lifted[b], sender[b], transpose(interaction.lift[b]))
    end
end

"""Accumulate one sender's message into the receiving atom's interaction."""
function accumulate_edge!(scratch, interaction, basis, sender, displacement)
    _, envelope, radial = edge_intermediates!(scratch, interaction, basis, displacement)
    basis.envelope_at_basis || (radial .*= envelope)
    lift_sender!(scratch, interaction, sender)
    for path in interaction.paths
        input = scratch.lifted[path.input]
        output = scratch.message[path.output]
        # Harmonics use one channel per L and an L² prefix.
        start = interaction.edge[path.harmonic].L^2
        C = path.coefficients
        for c in axes(input, 2), e in axes(C, 3), a in axes(C, 2), o in axes(C, 1)
            output[o,c] += C[o,a,e] * input[a,c] * scratch.harmonic[start+e] *
                           radial[path.radial_start+c-1]
        end
    end
    nothing
end

"""Normalize the summed messages and pack the angular axis for the contraction."""
function interaction_density!(scratch, interaction, species)
    offset = 0
    for b in eachindex(interaction.density)
        p = scratch.post[b]
        mul!(p, scratch.message[b], transpose(interaction.post[b]),
             inv(interaction.average_neighbors), 0.0)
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
        if !isnothing(update.residual)
            mul!(out[b], center[b], transpose(view(update.residual[b], :, :, species)), 1.0, 1.0)
        end
    end
    out
end
