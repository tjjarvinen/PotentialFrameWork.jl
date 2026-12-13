struct SiteDensityCache{T}
    values::Array{T,3}
    denominators::Vector{T}
end

density_cache_bytes(cache::SiteDensityCache) = sizeof(cache.values) + sizeof(cache.denominators)
density_cache_bytes(::Nothing) = 0

const ProjectionBuffer = Union{Vector{Features{Float32}},Vector{Features{Float64}}}

"""Exclusive caller-owned geometry and scratch for repeated MACE evaluation.

By default each evaluation rebuilds the graph using the current system.
Topology reuse is supported only between nonperiodic evaluations.
"""
mutable struct MACEWorkspace
    workgroups::Union{Nothing,NL.ChunkWorkgroups}
    guard::ReentrantLock
    species_projections::ProjectionBuffer
    atom_projections::ProjectionBuffer
    densities::NTuple{2,Union{Nothing,SiteDensityCache}}
    reuse_silu::Bool
    reuse_projections::NTuple{2,Bool}
end

MACEWorkspace(workgroups, guard) =
    MACEWorkspace(workgroups, guard, Features{Float64}[], Features{Float64}[], (nothing, nothing), true, (true, true))
MACEWorkspace(; reuse_silu=true, reuse_projections=(true, true)) =
    MACEWorkspace(nothing, ReentrantLock(), Features{Float64}[], Features{Float64}[], (nothing, nothing),
                  reuse_silu, reuse_projections)

"""Return retained density and normalization buffer bytes in a MACE workspace."""
density_cache_bytes(ws::MACEWorkspace) = sum(density_cache_bytes, ws.densities)

function plan_density_cache!(ws, model, n, layers::Tuple, budget::Integer)
    T = model_precision(model)
    budget >= 0 || throw(ArgumentError("MACE density budget must be nonnegative"))
    length(layers) <= 2 && all(i -> i isa Integer && !(i isa Bool) && i in (1, 2), layers) && allunique(layers) ||
        throw(ArgumentError("MACE density layers must be distinct layer indices (1 or 2)"))
    if isempty(layers) || iszero(budget)
        ws.densities = (nothing, nothing)
        return nothing
    end
    shapes = map(model.layers) do layer
        ir = layer.interaction.density
        (sum(components, ir), first(ir).channels, n)
    end
    normalized = map(l -> !isnothing(l.interaction.density_weights), model.layers)
    selected = (false, false)
    for layer in layers
        i = Int(layer)
        interaction = model.layers[i].interaction
        # The normalization adjoint needs the pre-selector density in this case.
        normalized[i] && !isnothing(interaction.selector) && continue
        bytes = sizeof(T) * (prod(Int128.(shapes[i])) + (normalized[i] ? n : 0))
        bytes <= budget || continue
        budget -= bytes
        selected = Base.setindex(selected, true, i)
    end
    # Drop incompatible allocations before making any new ones. These arrays
    # have exact dimensions and are never resized to a hidden retained capacity.
    ws.densities = ntuple(2) do i
        old = ws.densities[i]
        if selected[i] && old isa SiteDensityCache{T} && size(old.values) == shapes[i] &&
                length(old.denominators) == (normalized[i] ? n : 0)
            old
        end
    end
    for i in 1:2
        if selected[i] && isnothing(ws.densities[i])
            cache = SiteDensityCache(Array{T,3}(undef, shapes[i]),
                                     Vector{T}(undef, normalized[i] ? n : 0))
            ws.densities = Base.setindex(ws.densities, cache, i)
        end
    end
    nothing
end

retain_density!(::Nothing, scratch, receiver) = nothing
function retain_density!(cache::SiteDensityCache, scratch, receiver)
    width = length(scratch.density)
    copyto!(cache.values, (receiver-1)*width+1, scratch.density, 1, width)
    isempty(cache.denominators) || (cache.denominators[receiver] = scratch.denominator)
    nothing
end

function restore_density!(cache::SiteDensityCache, scratch, interaction, receiver)
    scratch.denominator = isempty(cache.denominators) ? interaction.average_neighbors : cache.denominators[receiver]
    # Keep the same contiguous matrix kernel for replayed and retained densities.
    width = length(scratch.density)
    copyto!(scratch.density, 1, cache.values, (receiver-1)*width+1, width)
end

function resize_projections!(buffer::Vector{Features{T}}, layout, n) where {T}
    if !isempty(buffer) && (length(first(buffer)) != length(layout) ||
            any(size(b) != (components(ir), ir.channels) for (b, ir) in zip(first(buffer), layout)))
        empty!(buffer)
    end
    old = length(buffer)
    resize!(buffer, n)
    for i in old+1:n
        buffer[i] = features(layout, T)
    end
    buffer
end

struct SpeciesProjections{T}
    values::Vector{Features{T}}
end
struct AtomProjections{T}
    values::Vector{Features{T}}
end

edge_projection(::Nothing, site, k, species) = nothing
edge_projection(p::SpeciesProjections, site, k, species) = p.values[species]
edge_projection(p::AtomProjections, site, k, species) = p.values[NL.neighbor_sorted_index(site, k)]
