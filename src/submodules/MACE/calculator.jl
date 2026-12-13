struct MACEModel{T}
    species::Vector{Int}
    basis::RadialBasis{T}
    layers::NTuple{2,MACELayer{T}}
    embedding::Matrix{T}
    readouts::NTuple{2,Vector{DenseStage{T}}}
    atomic_energies::Vector{T}
    scale::T
    shift::T
    repulsion::Union{Nothing,ZBLRepulsion{T}}
end

MACEModel(species, basis, layers, embedding, readouts, atomic, scale, shift) =
    MACEModel(species, basis, layers, embedding, readouts, atomic, scale, shift, nothing)

MACEModel(species, basis::RadialBasis{T}, layers, embedding, readouts, atomic, scale, shift,
          repulsion) where {T} =
    MACEModel{T}(species, basis, layers, embedding, readouts, atomic, scale, shift, repulsion)

model_precision(::MACEModel{T}) where {T} = T

function check_precision(::Type{T}) where {T}
    T in (Float32, Float64) || throw(ArgumentError("unsupported CPU MACE precision $T; use Float32 or Float64"))
    T
end

"""Serial CPU two-layer MACE calculator for 3D AtomsBase systems.

Periodic axes use the complete directed image graph from the system cell.
Energy and configurational virial are in eV, and forces are in eV/Å.
"""
struct MACECalculator{R,T}
    model::MACEModel{T}
    radial_mode::R
    checkpoint_sha256::Union{Nothing,String}

    function MACECalculator(model::MACEModel{T}, radial_mode::R, checkpoint_sha256) where {R,T}
        check_precision(T)
        new{R,T}(model, radial_mode, checkpoint_sha256)
    end
end

MACECalculator(model::MACEModel) = MACECalculator(model, nothing, nothing)
mace_model(calc::MACECalculator) = getfield(calc, :model)

function species_channels(sys, model)
    map(1:length(sys)) do i
        z = AtomsBase.atomic_number(AtomsBase.species(sys, i))
        channel = findfirst(==(z), model.species)
        isnothing(channel) && throw(ArgumentError("MACE checkpoint has no element with atomic number $z"))
        channel
    end
end

function prepare_mace!(workspace, sys, model, channels, reuse_topology)
    workgroups = workspace.workgroups
    rc = model.basis.cutoff
    if reuse_topology
        any(AtomsBase.periodicity(sys)) &&
            throw(ArgumentError("MACE topology reuse requires a nonperiodic system"))
        isnothing(workgroups) && throw(ArgumentError("MACE topology reuse requires a prepared workspace"))
        any(workgroups.neighbours.build.cells.periodic) &&
            throw(ArgumentError("MACE topology reuse requires a nonperiodic prepared graph; rebuild the workspace"))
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

function species_embeddings(model::MACEModel{T}) where {T}
    ir = model.layers[1].interaction.input
    # Published inputs are read-only, so all atoms of one element can share them.
    map(eachindex(model.species)) do z
        blocks = features(ir, T)
        offset = 0
        for block in blocks
            copyto!(block, view(model.embedding, offset+1:offset+length(block), z))
            offset += length(block)
        end
        blocks
    end
end

function publish_embedding!(workgroups, embedding::Vector{Features{T}}) where {T}
    NL.foreach_worker!(workgroups, 1; per_site=(embedding=Features{T},)) do worker
        field = NL.get_buffers(worker).per_site.embedding
        for site in worker
            field[NL.site_ordinal(site)] = embedding[NI.central_species(site)]
        end
    end
end

function project_species!(ws, layer::MACELayer{T}, embedding) where {T}
    interaction = layer.interaction
    buffer = ws.species_projections
    if !(buffer isa Vector{Features{T}})
        buffer = ws.species_projections = Features{T}[]
    end
    resize_projections!(buffer, interaction.lifted, length(embedding))
    for z in eachindex(buffer, embedding)
        project_sender!(buffer[z], interaction, embedding[z])
    end
    SpeciesProjections(buffer)
end

function project_atoms!(ws, workgroups, layer::MACELayer{T}) where {T}
    interaction = layer.interaction
    n = length(workgroups.neighbours.p)
    buffer = ws.atom_projections
    if !(buffer isa Vector{Features{T}})
        buffer = ws.atom_projections = Features{T}[]
    end
    resize_projections!(buffer, interaction.lifted, n)
    NL.foreach_worker!(workgroups, 1; site_inputs=(:layer1,)) do worker
        for site in worker
            project_sender!(buffer[NL.central_sorted_index(site)], interaction, NL.central_feature(site, Val(:layer1)))
        end
    end
    AtomProjections(buffer)
end

struct EdgeTrace{T}
    sender::Int
    receiver::Int
    displacement::SVector{3,T}
    harmonics::Vector{T}
    radial::Vector{T}
    radial_weights::Vector{T}
end

struct SiteTrace{T}
    density::Matrix{T}
    edges::Vector{EdgeTrace{T}}
end

function record_edge!(edges, site, k, displacement, scratch)
    sender = site.site.environment.neighbours[NL.edge_index(site.site, k)]
    push!(edges, EdgeTrace(sender, NI.central_index(site), displacement,
                          copy(scratch.harmonic), copy(scratch.radial), copy(last(scratch.mlp))))
end

function run_layer!(workgroups, layer::MACELayer{T}, basis, input::Val{I}, ::Val{O}, ::Val{D}, diagnostics::Bool,
                    projections=nothing, cache=nothing, mode=nothing) where {I,O,D,T}
    interaction = layer.interaction
    update = layer.update
    buffers = diagnostics ? NamedTuple{(O,D)}((Features{T}, SiteTrace{T})) : NamedTuple{(O,)}((Features{T},))
    init_scratch() = (InteractionScratch(interaction, basis), features(update.contracted, T))
    NL.foreach_worker!(workgroups, 1; site_inputs=(I,), per_site=buffers, init_scratch) do worker
        scratch, contracted = NL.get_scratch(worker)
        fields = NL.get_buffers(worker).per_site
        run_layer_sites!(worker, fields, scratch, contracted, interaction, update, basis, input,
                         Val(O), Val(D), Val(diagnostics), projections, cache, mode)
    end
end

function run_layer_sites!(worker, fields, scratch, contracted, interaction, update::LocalUpdate{T}, basis,
                          input, ::Val{O}, ::Val{D}, ::Val{Trace}, projections, cache, mode) where {O,D,Trace,T}
    for site in worker
        edges = Trace ? EdgeTrace{T}[] : nothing
        z = NI.central_species(site)
        density = site_density!(scratch, interaction, basis, site, input, edges, projections, mode)
        retain_density!(cache, scratch, NL.central_sorted_index(site))
        center = NL.central_feature(site, input)
        out = features(update.output, T)
        update_features!(out, contracted, update, density, center, z)
        ordinal = NL.site_ordinal(site)
        getproperty(fields, O)[ordinal] = out
        Trace && (getproperty(fields, D)[ordinal] = SiteTrace(copy(density), edges))
    end
end

# The existing FP64 graph supplies the image and displacement. Round the
# already formed displacement once at the model boundary, before taking its norm.
@inline model_displacement(::Type{T}, site, k) where {T} = SVector{3,T}(NI.displacement(site, k))

function site_density!(scratch::InteractionScratch{T}, interaction, basis, site, input,
                       edges=nothing, projections=nothing, mode=nothing) where {T}
    scratch.denominator = isnothing(interaction.density_weights) ? interaction.average_neighbors : one(T)
    z = NI.central_species(site)
    foreach(x -> fill!(x, 0), scratch.message)
    for k in 1:NI.neighbour_count(site)
        NI.active(site, k) || continue
        # PFW stores sender - receiver. e3nn sees receiver - sender.
        d = -model_displacement(T, site, k)
        sender = NI.neighbour_species(site, k)
        projected = edge_projection(projections, site, k, sender)
        sender_input = isnothing(projected) ? NL.neighbor_feature(site, k, input) : nothing
        accumulate_edge!(scratch, interaction, basis, sender_input, d, sender, z, projected, mode)
        isnothing(edges) || record_edge!(edges, site, k, d, scratch)
    end
    interaction_density!(scratch, interaction, z)
end

function readout(stages::Vector{DenseStage{T}}, scalar_features) where {T}
    input = vec(scalar_features)
    for stage in stages
        out = Vector{T}(undef, size(stage.weights, 1))
        input = dense_stage!(out, stage, input)
    end
    only(input)
end

scalar_block(layer) = only(findall(ir -> ir.L == 0 && ir.parity == 1, layer.update.output))

function forward_layers!(model, workgroups, diagnostics; workspace=MACEWorkspace(), radial_mode=nothing)
    first, second = model.layers
    embedding = species_embeddings(model)
    publish_embedding!(workgroups, embedding)
    p1 = workspace.reuse_projections[1] ? project_species!(workspace, first, embedding) : nothing
    run_layer!(workgroups, first, model.basis, Val(:embedding), Val(:layer1), Val(:trace1), diagnostics,
               p1, workspace.densities[1], layer_radial_mode(radial_mode, 1))
    p2 = workspace.reuse_projections[2] ? project_atoms!(workspace, workgroups, second) : nothing
    run_layer!(workgroups, second, model.basis, Val(:layer1), Val(:layer2), Val(:trace2), diagnostics,
               p2, workspace.densities[2], layer_radial_mode(radial_mode, 2))
    nothing
end

layer_radial_mode(::Nothing, layer) = nothing
check_radial_domain(::Nothing, workgroups, channels) = nothing

function repulsion_energy!(workgroups, repulsion::ZBLRepulsion{T}) where {T}
    NL.foreach_worker!(workgroups, 1; per_site=(repulsion=T,)) do worker
        field = NL.get_buffers(worker).per_site.repulsion
        for site in worker
            energy = zero(T)
            z = NI.central_species(site)
            for k in 1:NI.neighbour_count(site)
                NI.active(site, k) || continue
                r = norm(model_displacement(T, site, k))
                energy += first(repulsion_edge(repulsion, r, NI.neighbour_species(site, k), z))
            end
            field[NL.site_ordinal(site)] = energy
        end
    end
    NL.export_field(workgroups, :repulsion)
end

function energy_terms(model, workgroups, channels)
    layer1 = NL.export_field(workgroups, :layer1)
    layer2 = NL.export_field(workgroups, :layer2)
    scalar1, scalar2 = map(scalar_block, model.layers)
    raw1 = [readout(model.readouts[1], f[scalar1]) for f in layer1]
    raw2 = [readout(model.readouts[2], f[scalar2]) for f in layer2]
    node_reference = model.atomic_energies[channels]
    raw = raw1 .+ raw2
    isnothing(model.repulsion) || (raw .+= repulsion_energy!(workgroups, model.repulsion))
    node_interaction = model.scale .* raw .+ model.shift
    interaction_energy = sum(node_interaction)
    energy = sum(node_reference) + interaction_energy
    (; energy, interaction_energy, node_reference, node_interaction, readouts=(raw1, raw2))
end

function evaluate_mace(model, workgroups, channels, diagnostics; kwargs...)
    forward_layers!(model, workgroups, diagnostics; kwargs...)
    terms = energy_terms(model, workgroups, channels)
    diagnostics || return terms.energy
    layer1 = NL.export_field(workgroups, :layer1)
    layer2 = NL.export_field(workgroups, :layer2)
    (; terms.energy, terms.interaction_energy, node_energy=terms.node_reference .+ terms.node_interaction,
       terms.node_reference, terms.node_interaction, terms.readouts,
       features=deepcopy((layer1, layer2)),
       embedding=deepcopy.(NL.export_field(workgroups, :embedding)),
       traces=deepcopy((NL.export_field(workgroups, :trace1), NL.export_field(workgroups, :trace2))))
end

function with_mace_execution(f, sys, calc; workspace=MACEWorkspace(), reuse_topology=false,
                             parameters=nothing, derivatives=false, diagnostics=false,
                             density_layers=(), density_budget=64*1024^2, kwargs...)
    (isnothing(parameters) || parameters === NamedTuple()) ||
        throw(ArgumentError("MACE uses the parameters supplied by its model"))
    (!islocked(workspace.guard) && trylock(workspace.guard)) ||
        throw(ArgumentError("MACE workspace is active"))
    try
        model = mace_model(calc)
        plan_density_cache!(workspace, model, length(sys), derivatives ? density_layers : (), density_budget)
        channels = species_channels(sys, model)
        workgroups = prepare_mace!(workspace, sys, model, channels, reuse_topology)
        radial_mode = diagnostics ? nothing : calc.radial_mode
        check_radial_domain(radial_mode, workgroups, channels)
        f(model, workgroups, channels, workspace, radial_mode)
    finally
        unlock(workspace.guard)
    end
end

function with_mace_workspace(f, sys, calc; kwargs...)
    with_mace_execution(sys, calc; kwargs...) do model, workgroups, channels, _, _
        f(model, workgroups, channels)
    end
end

function mace_forward(sys, calc, diagnostics; kwargs...)
    with_mace_execution(sys, calc; diagnostics, kwargs...) do model, workgroups, channels, workspace, radial_mode
        evaluate_mace(model, workgroups, channels, diagnostics; workspace, radial_mode)
    end
end

function reverse_layer!(workgroups, layer, basis, readout, input::Val{I}, output::Val{O},
                        in_bars, out_bars, seeds, forces, virial, repulsion=nothing, scale=zero(basis.cutoff);
                        projections=nothing, cache=nothing, mode=nothing,
                        reuse_silu=true, replay_ns=nothing) where {I,O}
    scalar = scalar_block(layer)
    init_scratch() = LayerPullbackScratch(layer, basis, readout, reuse_silu, isnothing(mode))
    NL.foreach_worker!(workgroups, 1; site_inputs=(I,O), init_scratch) do worker
        scratch = NL.get_scratch(worker)
        reverse_layer_sites!(worker, layer, basis, readout, input, output, scalar, scratch,
                             in_bars, out_bars, seeds, forces, virial, repulsion, scale, projections, cache, mode, replay_ns)
    end
end

function reverse_layer_sites!(worker, layer, basis, readout, input, output, scalar, scratch::LayerPullbackScratch{T},
                              in_bars, out_bars, seeds, forces, virial, repulsion, scale, projections, cache, mode, replay_ns) where {T}
    interaction, update = layer.interaction, layer.update
    for site in worker
        receiver = NL.central_sorted_index(site)
        out_bar = if isnothing(out_bars)
            foreach(x -> fill!(x, 0), scratch.site_bar)
            scratch.site_bar
        else
            out_bars[receiver]
        end
        seed = seeds isa Real ? seeds : seeds[NI.central_index(site)]
        seed_readout!(out_bar[scalar], scratch.readout, readout,
                      NL.central_feature(site, output)[scalar], seed)
        density = if isnothing(cache)
            start = isnothing(replay_ns) ? UInt64(0) : time_ns()
            values = site_density!(scratch.forward, interaction, basis, site, input, nothing, projections, mode)
            isnothing(replay_ns) || (replay_ns[] += time_ns() - start)
            values
        else
            restore_density!(cache, scratch.forward, interaction, receiver)
        end
        species = NI.central_species(site)
        center_bar = isnothing(in_bars) ? nothing : in_bars[receiver]
        update_pullback!(scratch.density_bar, scratch.contracted_bar, center_bar, update, density, species, out_bar)
        denominator_bar = interaction_pullback!(scratch.forward, interaction, scratch.density_bar, species, isnothing(cache) ? nothing : density)
        for k in 1:NI.neighbour_count(site)
            NI.active(site, k) || continue
            sender = NL.neighbor_sorted_index(site, k)
            sender_bar = isnothing(in_bars) ? nothing : in_bars[sender]
            d = model_displacement(T, site, k)
            sender_z = NI.neighbour_species(site, k)
            projected = edge_projection(projections, site, k, sender_z)
            sender_input = isnothing(projected) ? NL.neighbor_feature(site, k, input) : nothing
            g = -edge_pullback!(scratch, interaction, basis, sender_input, sender_bar, -d,
                                sender_z, species, denominator_bar, projected, mode)
            if !isnothing(repulsion)
                r = norm(d)
                g += (scale * last(repulsion_edge(repulsion, r, sender_z, species)) / r) * d
            end
            # Self-images depend on the cell, with cancelling position derivatives.
            if !isnothing(forces) && receiver != sender
                forces[receiver] += g
                forces[sender] -= g
            end
            isnothing(virial) || (virial[] -= d * transpose(g))
        end
    end
end

# Readout seed arrays, when supplied, are in original atom order. The
# production seeds are the scalar checkpoint energy scale for both layers.
# forward_ready requires the workspace used by the immediately preceding forward pass.
function reverse_mace!(model::MACEModel{T}, workgroups; force=true, strain=true, seeds=(model.scale, model.scale),
                       workspace=MACEWorkspace(), radial_mode=nothing, forward_ready=false,
                       replay_ns=(nothing, nothing)) where {T}
    n = length(workgroups.neighbours.p)
    first, second = model.layers
    layer1_bars = [features(first.update.output, T) for _ in 1:n]
    forces = force ? zeros(SVector{3,T}, n) : nothing
    virial = strain ? Ref(zero(SMatrix{3,3,T,9})) : nothing
    p2 = if workspace.reuse_projections[2]
        forward_ready ? AtomProjections(workspace.atom_projections::Vector{Features{T}}) : project_atoms!(workspace, workgroups, second)
    end
    p1 = if workspace.reuse_projections[1]
        forward_ready ? SpeciesProjections(workspace.species_projections::Vector{Features{T}}) :
                        project_species!(workspace, first, species_embeddings(model))
    end
    caches = forward_ready ? workspace.densities : (nothing, nothing)
    reverse_layer!(workgroups, second, model.basis, model.readouts[2], Val(:layer1), Val(:layer2),
                   layer1_bars, nothing, seeds[2], forces, virial; projections=p2, cache=caches[2],
                   mode=layer_radial_mode(radial_mode, 2), workspace.reuse_silu, replay_ns=replay_ns[2])
    reverse_layer!(workgroups, first, model.basis, model.readouts[1], Val(:embedding), Val(:layer1),
                   nothing, layer1_bars, seeds[1], forces, virial, model.repulsion, model.scale;
                   projections=p1, cache=caches[1], mode=layer_radial_mode(radial_mode, 1),
                   workspace.reuse_silu, replay_ns=replay_ns[1])
    (; forces=force ? forces[workgroups.neighbours.inverse] : nothing, virial=strain ? virial[] : nothing)
end

"""
    mace_diagnostics(system, calculator; workspace=MACEWorkspace(), reuse_topology=false)

Return owning numerical eV energies, original-order atom features and contraction
inputs, and directed edge traces. Edge indices are one-based; displacements in Å
point from sender to receiver. Feature matrices use component × channel order.

The default rebuild uses the current positions, cell vectors and periodicity.
Each active image has its own trace and shares the features of its underlying atom.
Topology reuse requires a nonperiodic system and prepared graph. The caller
guarantees the same atom identities, cell-list mapping and active cutoff edges.
Both layers are recomputed from refreshed positions. Spline calculators trace
the direct radial networks of their frozen runtime model for diagnostics.
"""
mace_diagnostics(sys, calc::MACECalculator; kwargs...) = mace_forward(sys, calc, true; kwargs...)

AC.energy_unit(::MACECalculator) = u"eV"
AC.length_unit(::MACECalculator) = u"Å"
AC.promote_force_type(::AtomsBase.AbstractSystem{3}, ::MACECalculator{R,T}) where {R,T} =
    SVector{3,typeof(zero(T)*u"eV/Å")}
AC.zero_energy(::AtomsBase.AbstractSystem{3}, ::MACECalculator{R,T}) where {R,T} = zero(T)*u"eV"

const MACEProperty = Union{AC.Energy,AC.Forces,AC.Virial}
const ALL_MACE_PROPERTIES = (AC.Energy(), AC.Forces(), AC.Virial())

function mace_properties(sys, calc, properties; kwargs...)
    props = NL.normalize_properties(properties)
    isempty(props) && return (;)
    energy = NL.wants(AC.Energy, props)
    force = NL.wants(AC.Forces, props)
    strain = NL.wants(AC.Virial, props)
    if !force && !strain
        return (; energy=mace_forward(sys, calc, false; kwargs...) * AC.energy_unit(calc))
    end
    with_mace_execution(sys, calc; derivatives=true, kwargs...) do model, workgroups, channels, workspace, radial_mode
        e = if energy
            evaluate_mace(model, workgroups, channels, false; workspace, radial_mode)
        else
            forward_layers!(model, workgroups, false; workspace, radial_mode)
        end
        result = reverse_mace!(model, workgroups; force, strain, workspace, radial_mode, forward_ready=true)
        merge(energy ? (; energy=e * AC.energy_unit(calc)) : (;),
              force ? (; forces=result.forces .* AC.force_unit(calc)) : (;),
              strain ? (; virial=result.virial * AC.energy_unit(calc)) : (;))
    end
end

AC.potential_energy(sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    mace_properties(sys, calc, AC.Energy(); kwargs...).energy
AC.forces(sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    mace_properties(sys, calc, AC.Forces(); kwargs...).forces
AC.virial(sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    mace_properties(sys, calc, AC.Virial(); kwargs...).virial
AC.energy_forces(sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    mace_properties(sys, calc, (AC.Energy(), AC.Forces()); kwargs...)
AC.energy_forces_virial(sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    mace_properties(sys, calc, ALL_MACE_PROPERTIES; kwargs...)

function add_mace_forces!(f, sys, calc, props; kwargs...)
    length(f) == length(sys) || throw(DimensionMismatch("force destination must have one entry per atom"))
    result = mace_properties(sys, calc, props; kwargs...)
    f .+= result.forces
    merge(result, (; forces=f))
end

AC.forces!(f::AbstractVector, sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    add_mace_forces!(f, sys, calc, AC.Forces(); kwargs...).forces
AC.energy_forces!(f::AbstractVector, sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    add_mace_forces!(f, sys, calc, (AC.Energy(), AC.Forces()); kwargs...)
AC.energy_forces_virial!(f::AbstractVector, sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator; kwargs...) =
    add_mace_forces!(f, sys, calc, ALL_MACE_PROPERTIES; kwargs...)

for Properties in (MACEProperty, Tuple)
    @eval begin
        function AC.calculate(props::$Properties, sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator;
                              state=missing, kwargs...)
            result = mace_properties(sys, calc, props; kwargs...)
            ismissing(state) ? result : merge(result, (; state))
        end
        AC.calculate(props::$Properties, sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator,
                     parameters; state=nothing, kwargs...) = AC.calculate(props, sys, calc; parameters, state, kwargs...)
        AC.calculate(props::$Properties, sys::AtomsBase.AbstractSystem{3}, calc::MACECalculator,
                     parameters, state; kwargs...) = AC.calculate(props, sys, calc; parameters, state, kwargs...)
    end
end
