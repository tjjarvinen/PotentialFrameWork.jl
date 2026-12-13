include("precision.jl")

const MATCHED = SUITE["symmetrix"]["cases"]
const FIT32 = (radial_atol=1.2e-4, derivative_atol=3.5e-3)
const FIT32_METAL = (radial_atol=5e-6, derivative_atol=8e-5)
const DISPLACED = "water0000_displaced"

cost(t) = (; seconds=t.time, bytes=t.bytes, compile_seconds=t.compile_time, gc_seconds=t.gctime)

function comparison(actual, ref, n)
    row = accuracy_row(actual, ref, n)
    (; (k => v for (k,v) in pairs(row) if k ∉ (:fp32, :fp64))...,
       actual=row.fp32, reference=row.fp64)
end

function accumulate_virial!(rows, label, calc, sys, graph, ref, n)
    modes = calc.radial_mode
    model = M.mace_model(calc)
    channels = M.species_channels(sys, model)
    ws = M.MACEWorkspace()
    ws.workgroups = graph
    homogeneous() = prepared_virial_with_accumulator(Float32, model, graph, channels, ws; radial_mode=modes)
    mixed() = prepared_virial_with_accumulator(Float64, model, graph, channels, ws; radial_mode=modes)
    @assert homogeneous() == prepared_optimized(calc, ws, channels, true, true, (), 0)
    for (accumulator, run) in (("Float32", homogeneous), ("Float64", mixed))
        e, r = run()
        actual = numerical(model, graph, channels, e, r.forces, r.virial)
        push!(rows, (; configuration=label, virial_accumulator=accumulator,
                      boundary="prepared accumulation diagnostic", comparison(actual, ref, length(sys))...,
                      samples(run,n)...))
    end
end

function measure_splines!(rows, label, calc, systems, refs, count)
    outputs = Dict()
    for (name, sys) in systems
        ref, graph, edges = refs[name]
        ws = M.MACEWorkspace()
        first_public = @timed public_result(sys, calc, ws)
        actual = first_public.value
        same_graph = first.(image_graph(ws)) == edges
        model = M.mace_model(calc)
        channels = M.species_channels(sys, model)
        prepared_ws = M.MACEWorkspace()
        prepared_ws.workgroups = graph
        prepared() = prepared_optimized(calc, prepared_ws, channels, true, true, (), 0)
        first_prepared = @timed prepared()
        e, r = first_prepared.value
        fixed = numerical(model, graph, channels, e, r.forces, r.virial)
        @assert !same_graph || fixed == actual
        metrics = comparison(actual, ref, length(sys))
        info = (; configuration=label, fixture=name, atoms=length(sys), edges=length(edges),
                image_graph_equal=same_graph, public_prepared_equal=fixed == actual)
        for (boundary, values) in (("public", actual), ("shared prepared FP64 graph", fixed))
            push!(rows, (; info..., boundary, comparison(values, ref, length(sys))...))
        end
        outputs[name] = actual
        if name in MATCHED && count > 0
            public_call() = AC.energy_forces_virial(sys, calc; workspace=ws, density_layers=(), reuse_topology=false)
            for (boundary, run, workspace, cold) in (("public timing", public_call, ws, first_public),
                                                        ("prepared timing", prepared, prepared_ws, first_prepared))
                push!(rows, (; info..., boundary, warmup=cost(cold), samples(run,count)...,
                              workspace_bytes(workspace, model)...))
            end
        end
        if M.model_precision(model) === Float32 && count > 0 &&
           (metrics.virial_rms_eV > TARGETS["virial_rms_eV"] || metrics.virial_max_eV > TARGETS["virial_max_eV"])
            diagnostic = NamedTuple[]
            accumulate_virial!(diagnostic, label, calc, sys, graph, ref, count)
            append!(rows, [merge(info, row) for row in diagnostic])
        end
        @info "evaluated case" label name metrics.pass
    end
    if haskey(outputs, DISPLACED)
        delta(a, b) = (; total_delta_eV=a.total-b.total, interaction_delta_eV=a.interaction-b.interaction)
        actual = delta(outputs[DISPLACED], outputs["water0000"])
        ref = delta(refs[DISPLACED][1], refs["water0000"][1])
        total_error = abs(actual.total_delta_eV-ref.total_delta_eV)
        interaction_error = abs(actual.interaction_delta_eV-ref.interaction_delta_eV)
        push!(rows, (; configuration=label, fixture="water0000", boundary="nearby configuration pair",
                      actual, reference=ref, total_delta_error_eV=total_error, interaction_delta_error_eV=interaction_error,
                      pass=max(total_error, interaction_error) <= TARGETS["nearby_delta_eV"]))
    end
    outputs
end

function same_knots_spline(source, rounded)
    model = M.mace_model(source)
    mode = rounded.radial_mode
    layers = map(model.layers, mode.layers) do layer, layer32
        interaction = layer.interaction
        scratch = M.InteractionScratch(interaction, model.basis)
        tangents = [similar(scratch.radial), map(similar, scratch.mlp)...]
        factors = M.activation_factors(interaction.radial)
        tables = map(layer32.tables, mode.report.table_representatives) do table, (z1,z2)
            sender = findfirst(==(z1), model.species)
            receiver = findfirst(==(z2), model.species)
            fit = M.runtime_spline_table(Float64, Float64.(table.knots), scratch, tangents, factors,
                                         interaction, model.basis, sender, receiver)
            @assert Float32.(fit.coefficients) == table.coefficients
            fit
        end
        M.RadialSplineLayer(tables, layer32.pair_index)
    end
    M.MACECalculator(model, M.RadialSplines(layers, mode.lower, mode.upper, mode.covered, nothing),
                     source.checkpoint_sha256)
end

function write_reference(path, refs, systems, fingerprint)
    h5open(path, "w") do file
        attributes(file)["checkpoint_sha256"] = fingerprint
        for (name, sys) in systems
            startswith(name, "dimers") && continue
            r, _, edges = refs[name]
            g = create_group(file, name)
            spec = SUITE["fixtures"][name == DISPLACED ? "water0000" : name]
            attributes(g)["fixture_sha256"] = digest(fixturepath(spec))
            g["positions"] = reduce(hcat, [ustrip.(u"Å", AtomsBase.position(sys, i)) for i in 1:length(sys)])
            g["cell"] = Matrix(reduce(hcat, map(c -> ustrip.(u"Å", c), AtomsBase.cell_vectors(sys))))
            g["species"] = [AtomsBase.atomic_number(AtomsBase.species(sys, i)) for i in 1:length(sys)]
            g["pbc"] = collect(AtomsBase.periodicity(sys))
            g["edges"] = reduce(hcat, [Int[i-1,j-1,a,b,c] for (i,j,a,b,c) in edges])
            g["energy"] = [r.total]
            g["interaction"] = [r.interaction]
            g["forces"] = r.forces
            g["virial"] = Matrix(transpose(r.virial))
        end
    end
end

function main()
    medium, metal, torch_ref, out, count_text = ARGS
    count = parse(Int, count_text)
    mkpath(out)
    BLAS.set_num_threads(1)
    env = metadata(medium, "mace-mp-0-medium")
    @assert occursin(r": \d+$", env.cpu_affinity) && Threads.nthreads() == 1
    setup = Dict{String,Any}()
    meta = (; env..., compute_dtype="matched FP64 and FP32", setup, targets=TARGETS,
            target_file="benchmark/cpu_mace/results/2026-12-13-fp32-9950x/targets.toml",
            metal_model_sha256=digest(metal), metal_checkpoint_sha256=metadata(metal, "mace-mp-0b3-medium").checkpoint_sha256,
            projection_layers=[1,2], density_policy="replay")
    rows = NamedTuple[]
    function flush_results()
        open(joinpath(out,"pfw.toml"), "w") do io
            TOML.print(report_value, io, Dict("metadata"=>Dict(pairs(meta)), "results"=>map(r -> Dict(pairs(r)), rows)))
        end
    end
    loaded = @timed M.load_model(medium)
    source = loaded.value
    setup["medium_load"] = cost(loaded)
    sys = Pair{String,Any}[name => fixture(name) for name in (MATCHED..., "dimers2112")]
    push!(sys, DISPLACED => nearby(sys[2].second))
    ws = M.MACEWorkspace()
    refs = h5open(torch_ref, "r") do file
        @assert read_attribute(file,"checkpoint_sha256") == env.checkpoint_sha256
        for (name, system) in sys
            name in MATCHED && parity(file[name], source, system, SUITE["fixtures"][name]; ws)
        end
        Dict(map(sys) do (name, system)
            scratch = M.MACEWorkspace()
            result = public_result(system, source, scratch)
            name => (result, scratch.workgroups, first.(image_graph(scratch)))
        end)
    end
    write_reference(joinpath(out, "direct-fp64.h5"), refs, sys, env.checkpoint_sha256)
    conversion = @timed M.convert_precision(Float32, source)
    setup["medium_direct_fp32"] = cost(conversion)
    for (label, calc) in (("direct_fp64", source), ("direct_fp32", conversion.value))
        measure_splines!(rows, label, calc, sys, refs, count)
        flush_results()
    end
    fit_options = (; species=[1,6,8,29], distance_domain=(0.65, 6.0), max_bytes=1024^3)
    for T in (Float32, Float64)
        label = T === Float32 ? "spline_fp32" : "spline_fp64"
        try
            # The FP32 fitting gate uses diamond. Water and copper remain independent
            # end-to-end gates, including the homogeneous virial reductions.
            calibration = T === Float32 ? sys[1:1] : sys[1:3]
            extra = T === Float32 ? (; FIT32..., structure_tolerances=(energy=(0.0064,0.0),
                interaction=(0.0064,0.0), force=(0.0005,0.0), virial=(0.02,0.0))) : (;)
            fit = @timed M.spline_calculator(T, source; fit_options..., extra...,
                                            validation_systems=last.(calibration))
            calc = fit.value
            setup[label] = (; cost(fit)..., peak_rss_kib=peak_rss_kib(), spline=condensed_report(calc),
                            calibration=first.(calibration), max_bytes=fit_options.max_bytes)
            flush_results()
            outputs = measure_splines!(rows, label, calc, sys, refs, count)
            flush_results()
            if T === Float32
                same = @timed same_knots_spline(source, calc)
                setup["spline_fp64_same_fp32_knots"] = cost(same)
                wide = measure_splines!(rows, "spline_fp64_same_fp32_knots", same.value, sys, refs, 0)
                for (name, system) in sys
                    push!(rows, (; configuration=label, fixture=name, boundary="comparison on identical spline knots",
                                  comparison(outputs[name], wide[name], length(system))...))
                end
                flush_results()
            end
        catch err
            err isa ArgumentError || rethrow()
            setup[label*"_failure"] = sprint(showerror, err)
            flush_results()
            @warn "spline run failed" label exception=err
        end
        GC.gc()
    end

    loaded_metal = @timed M.load_model(metal)
    setup["metal_load"] = cost(loaded_metal)
    metal64 = loaded_metal.value
    cu = fixture("cu_compressed")
    metalref = public_result(cu, metal64, ws)
    metalrefs = Dict("cu_compressed" => (metalref, ws.workgroups, first.(image_graph(ws))))
    metalsys = ["cu_compressed" => cu]
    measure_splines!(rows, "0b3_direct_fp32", M.convert_precision(Float32, metal64),
                     metalsys, metalrefs, count)
    flush_results()
    try
        # The overall homogeneous FP32 virial gate remains the original one.
        # This fit accepts the known reduction error so it can be measured again.
        fit = @timed M.spline_calculator(Float32, metal64; species=[29], distance_domain=(1.8, 6.0),
            validation_systems=[cu], FIT32_METAL..., structure_tolerances=(energy=(0.0256,0.0),
                interaction=(0.0256,0.0), force=(0.0005,0.0), virial=(0.25,0.0)))
        setup["0b3_spline_fp32"] = (; cost(fit)..., spline=condensed_report(fit.value))
        measure_splines!(rows, "0b3_spline_fp32", fit.value, metalsys, metalrefs, count)
    catch err
        err isa ArgumentError || rethrow()
        setup["0b3_spline_fp32_failure"] = sprint(showerror, err)
    end
    flush_results()
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
