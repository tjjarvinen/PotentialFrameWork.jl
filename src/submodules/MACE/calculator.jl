struct MACEModel
    species::Vector{Int}
    basis::RadialBasis
    layers::NTuple{2,MACELayer}
    embedding::Matrix{Float64}
    readouts::NTuple{2,Vector{DenseStage}}
    atomic_energies::Vector{Float64}
    scale::Float64
    shift::Float64
end

"""CPU Float64 two-layer MACE energy calculator."""
struct MACECalculator
    model::MACEModel
end

"""Exclusive caller-owned geometry and chunk state for repeated MACE evaluation."""
mutable struct MACEWorkspace
    workgroups::Union{Nothing,NL.ChunkWorkgroups}
    guard::ReentrantLock
end
MACEWorkspace() = MACEWorkspace(nothing, ReentrantLock())

function species_channels(sys, model)
    map(1:length(sys)) do i
        z = AtomsBase.atomic_number(AtomsBase.species(sys, i))
        channel = findfirst(==(z), model.species)
        isnothing(channel) && throw(ArgumentError("MACE checkpoint has no element with atomic number $z"))
        channel
    end
end

function prepare_mace!(workspace, sys, model, channels, reuse_topology)
    any(AtomsBase.periodicity(sys)) && throw(ArgumentError("MACE milestone 1 requires a nonperiodic system"))
    workgroups = workspace.workgroups
    rc = model.basis.cutoff
    if reuse_topology
        isnothing(workgroups) && throw(ArgumentError("MACE topology reuse requires a prepared workspace"))
        env = workgroups.neighbours.environment
        channels == env.species && rc == env.cutoff ||
            throw(ArgumentError("MACE topology reuse requires unchanged atom count, species channels and cutoff"))
        X = Matrix{Float64}(undef, 3, length(sys))
        for i in eachindex(channels)
            r = AtomsBase.position(sys, i)
            for a in 1:3
                X[a,i] = NL.length_value(Float64, r[a])
            end
        end
        NL.refresh_positions!(workgroups, X)
    elseif isnothing(workgroups)
        n = NL.prepare_neighbors(sys, rc; channels, species_count=length(model.species), coloring=false)
        workspace.workgroups = NL.form_numa_workers(n, 1)
    else
        n = workgroups.neighbours
        NL.prepare_neighbors!(n, sys, rc; channels, species_count=length(model.species), coloring=false)
        NL.form_numa_workers!(workgroups, n, 1)
    end
    workspace.workgroups
end

function publish_embedding!(workgroups, model)
    ir = model.layers[1].interaction.input
    # Embed each chemical element once per forward pass. Published inputs are
    # read-only throughout the pass, so all atoms of one element can share them.
    embedding = map(eachindex(model.species)) do z
        blocks = features(ir)
        offset = 0
        for block in blocks
            copyto!(block, view(model.embedding, offset+1:offset+length(block), z))
            offset += length(block)
        end
        blocks
    end
    NL.foreach_worker!(workgroups, 1; per_site=(embedding=Features,)) do worker
        field = NL.get_buffers(worker).per_site.embedding
        for site in worker
            field[NL.site_ordinal(site)] = embedding[NI.central_species(site)]
        end
    end
end

struct EdgeTrace
    sender::Int
    receiver::Int
    displacement::SVector{3,Float64}
    harmonics::Vector{Float64}
    radial::Vector{Float64}
    radial_weights::Vector{Float64}
end

struct SiteTrace
    density::Matrix{Float64}
    edges::Vector{EdgeTrace}
end

function record_edge!(edges, site, k, displacement, scratch)
    sender = site.site.environment.neighbours[NL.edge_index(site.site, k)]
    push!(edges, EdgeTrace(sender, NI.central_index(site), displacement,
                          copy(scratch.harmonic), copy(scratch.radial), copy(last(scratch.mlp))))
end

function run_layer!(workgroups, layer, basis, input::Val{I}, ::Val{O}, ::Val{D}, diagnostics::Bool) where {I,O,D}
    interaction = layer.interaction
    update = layer.update
    buffers = diagnostics ? NamedTuple{(O,D)}((Features, SiteTrace)) : NamedTuple{(O,)}((Features,))
    init_scratch() = (InteractionScratch(interaction, basis), features(update.contracted))
    NL.foreach_worker!(workgroups, 1; site_inputs=(I,), per_site=buffers, init_scratch) do worker
        scratch, contracted = NL.get_scratch(worker)
        fields = NL.get_buffers(worker).per_site
        run_layer_sites!(worker, fields, scratch, contracted, interaction, update, basis, input,
                         Val(O), Val(D), Val(diagnostics))
    end
end

function run_layer_sites!(worker, fields, scratch, contracted, interaction, update, basis,
                          input, ::Val{O}, ::Val{D}, ::Val{Trace}) where {O,D,Trace}
    for site in worker
        foreach(x -> fill!(x, 0), scratch.message)
        edges = Trace ? EdgeTrace[] : nothing
        for k in 1:NI.neighbour_count(site)
            NI.active(site, k) || continue
            # PFW stores sender - receiver. e3nn sees receiver - sender.
            d = -NI.displacement(site, k)
            accumulate_edge!(scratch, interaction, basis, NL.neighbor_feature(site, k, input), d)
            Trace && record_edge!(edges, site, k, d, scratch)
        end
        z = NI.central_species(site)
        density = interaction_density!(scratch, interaction, z)
        center = NL.central_feature(site, input)
        out = features(update.output)
        update_features!(out, contracted, update, density, center, z)
        ordinal = NL.site_ordinal(site)
        getproperty(fields, O)[ordinal] = out
        Trace && (getproperty(fields, D)[ordinal] = SiteTrace(copy(density), edges))
    end
end

function readout(stages, scalar_features)
    input = vec(scalar_features)
    for stage in stages
        out = Vector{Float64}(undef, size(stage.weights, 1))
        input = dense_stage!(out, stage, input)
    end
    only(input)
end

function evaluate_mace(model, workgroups, channels, diagnostics)
    publish_embedding!(workgroups, model)
    run_layer!(workgroups, model.layers[1], model.basis, Val(:embedding), Val(:layer1), Val(:trace1), diagnostics)
    run_layer!(workgroups, model.layers[2], model.basis, Val(:layer1), Val(:layer2), Val(:trace2), diagnostics)
    layer1 = NL.export_field(workgroups, :layer1)
    layer2 = NL.export_field(workgroups, :layer2)
    scalar1, scalar2 = map(model.layers) do layer
        only(findall(ir -> ir.L == 0 && ir.parity == 1, layer.update.output))
    end
    raw1 = [readout(model.readouts[1], f[scalar1]) for f in layer1]
    raw2 = [readout(model.readouts[2], f[scalar2]) for f in layer2]
    node_reference = model.atomic_energies[channels]
    node_interaction = model.scale .* (raw1 .+ raw2) .+ model.shift
    interaction_energy = sum(node_interaction)
    energy = sum(node_reference) + interaction_energy
    diagnostics || return energy
    (; energy, interaction_energy, node_energy=node_reference .+ node_interaction,
       node_reference, node_interaction, readouts=(raw1, raw2),
       features=deepcopy((layer1, layer2)),
       embedding=deepcopy.(NL.export_field(workgroups, :embedding)),
       traces=deepcopy((NL.export_field(workgroups, :trace1), NL.export_field(workgroups, :trace2))))
end

function mace_forward(sys, calc, diagnostics; workspace=MACEWorkspace(), reuse_topology=false)
    trylock(workspace.guard) || throw(ArgumentError("MACE workspace is active"))
    try
        channels = species_channels(sys, calc.model)
        workgroups = prepare_mace!(workspace, sys, calc.model, channels, reuse_topology)
        evaluate_mace(calc.model, workgroups, channels, diagnostics)
    finally
        unlock(workspace.guard)
    end
end

"""
    mace_diagnostics(system, calculator; workspace=MACEWorkspace(), reuse_topology=false)

Return owning numerical eV energies, original-order atom features and contraction
inputs, and directed edge traces. Edge indices are one-based; displacements in Å
point from sender to receiver. Feature matrices use component × channel order.

With topology reuse, the caller guarantees the same atom identities, cell-list
mapping and active cutoff edges. Both layers are recomputed from refreshed positions.
"""
mace_diagnostics(sys, calc::MACECalculator; kwargs...) = mace_forward(sys, calc, true; kwargs...)

AC.energy_unit(::MACECalculator) = u"eV"
AC.length_unit(::MACECalculator) = u"Å"
AC.potential_energy(sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    mace_forward(sys, calc, false; kwargs...) * AC.energy_unit(calc)
AC.calculate(::Union{AC.Energy,Tuple{AC.Energy}}, sys::AtomsBase.AbstractSystem{3},
             calc::MACECalculator; kwargs...) = (; energy=AC.potential_energy(sys, calc; kwargs...))
