include("optimize_fp64.jl")

const TARGETS = TOML.parsefile(joinpath(@__DIR__, "results", "2026-12-13-fp32-9950x", "targets.toml"))
const TIMED_FIXTURES = ("diamond64", "water0000", "dimers2112")

fixture(name) = name == "dimers2112" ? dimer_grid(2112) : read_fixture(SUITE["fixtures"][name])

function workspace_bytes(ws, model)
    T = M.model_precision(model)
    per_atom(layer) = sum(ir -> M.components(ir)*ir.channels, layer.interaction.density)*sizeof(T)
    (; workspace_bytes=Base.summarysize(ws),
       species_projection_bytes=sum(sizeof, Iterators.flatten(ws.species_projections); init=0),
       atom_projection_bytes=sum(sizeof, Iterators.flatten(ws.atom_projections); init=0),
       retained_density_bytes=M.density_cache_bytes(ws),
       layer_density_bytes_per_atom=collect(map(per_atom, model.layers)),
       atom_projection_bytes_per_atom=isempty(ws.atom_projections) ? 0 : sum(sizeof, first(ws.atom_projections)))
end

function time_precision!(rows, calc, sys, name, count, both; profile=false, ablation=false)
    ws = M.MACEWorkspace(; reuse_projections=(true, both))
    model = M.mace_model(calc)
    channels = M.species_channels(sys, model)
    AC.energy_forces_virial(sys, calc; workspace=ws, density_layers=())
    graph = image_graph(ws)
    fixture_sha256 = name == "dimers2112" ? "" : digest(fixturepath(SUITE["fixtures"][name]))
    info = (; fixture=name, fixture_sha256, atoms=length(sys), edges=length(graph),
              precision=string(M.model_precision(model)), projection_layers=both ? [1,2] : [1],
              cutoff_A=model.basis.cutoff, density_policy="replay", series=ablation ? "projection ablation" : "primary")
    for (request, method, force, strain) in (ablation ? (last(REQUESTS),) : REQUESTS)
        prep() = prepared_optimized(calc, ws, channels, force, strain, (), 0)
        public_call() = method(sys, calc; workspace=ws, reuse_topology=false, density_layers=())
        for (boundary, run) in (("prepared", prep), ("public", public_call))
            stats = samples(run, count)
            push!(rows, (; info..., request, boundary, stats..., workspace_bytes(ws, model)...))
        end
    end
    if profile
        append!(rows, profile_case(sys, calc, ws, channels, info, 1))
        function replay()
            times = (Ref(UInt64(0)), Ref(UInt64(0)))
            prepared_optimized(calc, ws, channels, true, true, (), 0; replay_ns=times)
            [1e-9*t[] for t in times]
        end
        replay()
        push!(rows, (; info..., request="EFV", boundary="density_replay", seconds_by_layer=[replay() for _ in 1:count]))
    end
    @info "benchmark case" info
end

function numerical(model, graph, channels, energy, forces, virial)
    terms = M.energy_terms(model, graph, channels)
    (; total=Float64(energy), reference=Float64(sum(terms.node_reference)),
       interaction=Float64(terms.interaction_energy),
       forces=reduce(hcat, map(x -> Float64.(x), forces)), virial=Float64.(virial))
end

function public_result(sys, calc, ws)
    model = M.mace_model(calc)
    out = AC.energy_forces_virial(sys, calc; workspace=ws, reuse_topology=false)
    numerical(model, ws.workgroups, M.species_channels(sys, model), ustrip(u"eV", out.energy),
              map(f -> ustrip.(u"eV/Å", f), out.forces), ustrip.(u"eV", out.virial))
end

function prepared_result(sys, calc, graph, ws)
    model = M.mace_model(calc)
    channels = M.species_channels(sys, model)
    energy = M.evaluate_mace(model, graph, channels, false; workspace=ws)
    result = M.reverse_mace!(model, graph; workspace=ws, forward_ready=true)
    numerical(model, graph, channels, energy, result.forces, result.virial)
end

function accuracy_row(low, ref, n)
    f = low.forces - ref.forces
    v = low.virial - ref.virial
    metrics = (; interaction_eV_per_atom=abs(low.interaction-ref.interaction)/n,
        force_rms_eV_per_A=sqrt(sum(abs2, f)/length(f)), force_max_eV_per_A=maximum(abs, f),
        virial_rms_eV=sqrt(sum(abs2, v)/length(v)), virial_max_eV=maximum(abs, v))
    terms(x) = (; total_eV=x.total, reference_eV=x.reference, interaction_eV=x.interaction)
    (; metrics..., pass=all(v <= TARGETS[string(k)] for (k,v) in pairs(metrics)),
       total_error_eV=low.total-ref.total, reference_error_eV=low.reference-ref.reference,
       interaction_error_eV=low.interaction-ref.interaction,
       total_addition_rounding_eV=low.total-low.reference-low.interaction,
       fp32=Dict(pairs(terms(low))), fp64=Dict(pairs(terms(ref))))
end

function nearby(sys)
    X = reduce(hcat, [ustrip.(u"Å", AtomsBase.position(sys, i)) for i in 1:length(sys)])
    H = reduce(hcat, map(c -> ustrip.(u"Å", c), AtomsBase.cell_vectors(sys)))
    Z = [AtomsBase.atomic_number(AtomsBase.species(sys, i)) for i in 1:length(sys)]
    X[:,1] .+= [0.005, -0.003, 0.002]
    system(X, H, Z, AtomsBase.periodicity(sys))
end

function accuracy!(rows, calc64, calc32, sys, name)
    ws64, ws32 = M.MACEWorkspace(), M.MACEWorkspace()
    ref, low = public_result(sys, calc64, ws64), public_result(sys, calc32, ws32)
    g64, g32 = Set(first.(image_graph(ws64))), Set(first.(image_graph(ws32)))
    info = (; fixture=name, atoms=length(sys), fp64_edges=length(g64), fp32_edges=length(g32),
             fp32_edges_added=length(setdiff(g32,g64)), fp32_edges_removed=length(setdiff(g64,g32)))
    push!(rows, (; info..., boundary="public", accuracy_row(low, ref, length(sys))...))
    graph = ws64.workgroups
    fixed64 = prepared_result(sys, calc64, graph, M.MACEWorkspace())
    fixed32 = prepared_result(sys, calc32, graph, M.MACEWorkspace())
    @assert fixed64 == ref
    g64 == g32 && @assert fixed32 == low
    push!(rows, (; info..., boundary="shared prepared FP64 graph", accuracy_row(fixed32, fixed64, length(sys))...))
    if name == "water0000"
        moved = nearby(sys)
        moved64, moved32 = public_result(moved, calc64, ws64), public_result(moved, calc32, ws32)
        new64, new32 = Set(first.(image_graph(ws64))), Set(first.(image_graph(ws32)))
        @assert new64 == new32 "nearby-frame precision graphs differ"
        push!(rows, (; fixture="water0000_displaced", boundary="public", atoms=length(sys),
                    fp64_edges=length(new64), fp32_edges=length(new32), fp32_edges_added=0, fp32_edges_removed=0,
                    accuracy_row(moved32, moved64, length(sys))...))
        delta(x, y) = (; total_delta_eV=x.total-y.total, interaction_delta_eV=x.interaction-y.interaction)
        d64, d32 = delta(moved64, ref), delta(moved32, low)
        total_error = abs(d32.total_delta_eV-d64.total_delta_eV)
        interaction_error = abs(d32.interaction_delta_eV-d64.interaction_delta_eV)
        push!(rows, (; fixture=name, boundary="nearby configuration pair", displacement_A=[0.005,-0.003,0.002],
            fp64_edges_added=length(setdiff(new64,g64)), fp64_edges_removed=length(setdiff(g64,new64)),
            fp32=Dict(pairs(d32)), fp64=Dict(pairs(d64)), total_delta_error_eV=total_error, interaction_delta_error_eV=interaction_error,
            pass=max(total_error, interaction_error) <= TARGETS["nearby_delta_eV"]))
    end
end

# Use the production FP32 layers with the same EFV request, widening only the
# accumulator. The edge outer product is still formed in FP32.
function prepared_virial_with_accumulator(::Type{V}, model, graph, channels, ws; radial_mode=nothing) where {V}
    energy = M.evaluate_mace(model, graph, channels, false; workspace=ws, radial_mode)
    first, second = model.layers
    n = length(channels)
    bars = [M.features(first.update.output, Float32) for _ in 1:n]
    forces = zeros(SVector{3,Float32}, n)
    virial = Ref(zero(SMatrix{3,3,V,9}))
    M.reverse_layer!(graph, second, model.basis, model.readouts[2], Val(:layer1), Val(:layer2),
        bars, nothing, model.scale, forces, virial;
        projections=M.AtomProjections(ws.atom_projections), mode=M.layer_radial_mode(radial_mode, 2))
    M.reverse_layer!(graph, first, model.basis, model.readouts[1], Val(:embedding), Val(:layer1),
        nothing, bars, model.scale, forces, virial, model.repulsion, model.scale;
        projections=M.SpeciesProjections(ws.species_projections), mode=M.layer_radial_mode(radial_mode, 1))
    energy, (; forces=forces[graph.neighbours.inverse], virial=virial[])
end

function virial_experiment!(rows, calc64, sys, name, count)
    calc32 = convert_precision(Float32, calc64)
    geometry = M.MACEWorkspace()
    ref = public_result(sys, calc64, geometry)
    graph = geometry.workgroups
    model = M.mace_model(calc32)
    channels = M.species_channels(sys, model)
    ws = M.MACEWorkspace()
    # Duplicate the prepared request boundary for both measurements.
    homogeneous() = prepared_virial_with_accumulator(Float32, model, graph, channels, ws)
    mixed() = prepared_virial_with_accumulator(Float64, model, graph, channels, ws)
    ws.workgroups = graph
    @assert homogeneous() == prepared_optimized(calc32, ws, channels, true, true, (), 0)
    for (precision, run) in (("homogeneous Float32", homogeneous), ("Float32 with Float64 virial accumulation", mixed))
        e, r = run()
        stats = samples(run, count)
        low = numerical(model, graph, channels, e, r.forces, r.virial)
        push!(rows, (; fixture=name, precision, atoms=length(sys), edges=length(image_graph(geometry)),
                      boundary="shared prepared FP64 graph", request="EFV", stats...,
                      accuracy_row(low, ref, length(sys))...))
    end
end

function precision_main()
    mode, medium, metal, output, count = ARGS
    count = parse(Int, count)
    BLAS.set_num_threads(1)
    calc64 = M.load_model(medium)
    cold = @timed convert_precision(Float32, calc64)
    calc32 = cold.value
    conversion = samples(() -> convert_precision(Float32, calc64), count)
    meta = (; metadata(medium, "mace-mp-0-medium")..., compute_dtype="matched FP64 and FP32",
              metal_model_sha256=digest(metal), metal_checkpoint_sha256=M.load_model(metal).checkpoint_sha256,
              conversion_cold_seconds=cold.time, conversion_cold_bytes=cold.bytes, conversion=Dict(pairs(conversion)), targets=TARGETS)
    rows = NamedTuple[]
    if mode == "timing"
        for name in TIMED_FIXTURES
            sys = fixture(name)
            for calc in (calc64, calc32)
                time_precision!(rows, calc, sys, name, count, true)
            end
            save(output, meta, rows)
        end
        for name in ("diamond64", "dimers2112")
            sys = fixture(name)
            for calc in (calc64, calc32), both in (false, true)
                time_precision!(rows, calc, sys, name, count, both; profile=true, ablation=true)
            end
            save(output, meta, rows)
        end
    elseif mode == "accuracy"
        for name in TIMED_FIXTURES
            accuracy!(rows, calc64, calc32, fixture(name), name)
        end
        metal64 = M.load_model(metal)
        accuracy!(rows, metal64, convert_precision(Float32, metal64), fixture("cu_compressed"), "cu_compressed")
        save(output, meta, rows)
    elseif mode == "water-profile"
        sys = fixture("water0000")
        for calc in (calc64, calc32)
            model = M.mace_model(calc)
            ws = M.MACEWorkspace()
            channels = M.species_channels(sys, model)
            AC.energy_forces_virial(sys, calc; workspace=ws)
            info = (; fixture="water0000", atoms=length(sys), edges=length(image_graph(ws)),
                     precision=string(M.model_precision(model)), projection_layers=[1,2], density_policy="replay")
            append!(rows, profile_case(sys, calc, ws, channels, info, 1))
        end
        save(output, meta, rows)
    elseif mode == "virial"
        virial_experiment!(rows, calc64, fixture("dimers2112"), "dimers2112", count)
        save(output, meta, rows)
        virial_experiment!(rows, M.load_model(metal), fixture("cu_compressed"), "cu_compressed", count)
        save(output, meta, rows)
    else
        throw(ArgumentError("choose timing, accuracy, water-profile, or virial"))
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && precision_main()
