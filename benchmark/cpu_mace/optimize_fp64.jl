include("pfw_baseline.jl")

const HAS_OPTIMIZATIONS = isdefined(M, :spline_calculator)

function dimer_grid(n)
    n > 0 && iseven(n) || throw(ArgumentError("the dimer grid requires a positive even atom count"))
    side = ceil(Int, cbrt(n ÷ 2))
    positions = Matrix{Float64}(undef, 3, n)
    for i in 0:n÷2-1
        x, y, z = i % side, (i ÷ side) % side, i ÷ side^2
        positions[:,2i+1] .= (9.0x+1, 9.0y+1, 9.0z+1)
        positions[:,2i+2] .= (9.0x+2.55, 9.0y+1, 9.0z+1)
    end
    system(positions, Matrix{Float64}(I, 3, 3)*(9side), fill(6, n), (true, true, true))
end

peak_rss_kib() = parse(Int, match(r"VmHWM:\s+(\d+)", read("/proc/self/status", String))[1])

function prepared_optimized(calc, ws, channels, force, strain, layers, budget; replay_ns=(nothing,nothing))
    model = M.mace_model(calc)
    graph = ws.workgroups
    mode = calc.radial_mode
    M.check_radial_domain(mode, graph, channels)
    M.plan_density_cache!(ws, model, length(channels), force ? layers : (), budget)
    energy = M.evaluate_mace(model, graph, channels, false; workspace=ws, radial_mode=mode)
    force ? (energy, M.reverse_mace!(model, graph; force, strain, workspace=ws, radial_mode=mode,
                                    forward_ready=true, replay_ns)) : energy
end

function condensed_report(calc)
    report = M.spline_report(calc)
    Dict(string(k) => report_value(v) for (k,v) in pairs(report) if !isnothing(v))
end
report_value(x) = x
report_value(x::DataType) = string(x)
report_value(x::Tuple) = collect(map(report_value, x))
report_value(x::NamedTuple) = Dict(string(k) => report_value(v) for (k,v) in pairs(x))

function run_case!(rows, calc, ref, name, sys, count, config, layers, budget)
    silu = config != "legacy"
    projections = (config ∉ ("legacy", "silu", "atom"), config ∉ ("legacy", "silu", "species"))
    ws = HAS_OPTIMIZATIONS ? M.MACEWorkspace(; reuse_silu=silu, reuse_projections=projections) : M.MACEWorkspace()
    channels = M.species_channels(sys, calc.model)
    opts = HAS_OPTIMIZATIONS ? (; density_layers=layers, density_budget=budget) : (;)
    case = if startswith(name, "dimers")
        result = AC.energy_forces_virial(sys, calc; workspace=ws, reuse_topology=false, opts...)
        (; atoms=length(sys), edges=length(image_graph(ws)), energy_eV=ustrip(u"eV", result.energy),
           force_sum_eV_A=collect(ustrip.(u"eV/Å", sum(result.forces))),
           first_force_eV_A=collect(ustrip.(u"eV/Å", first(result.forces))),
           virial_eV=collect(vec(ustrip.(u"eV", result.virial))))
    else
        group = ref[name]
        try
            first(parity(group, calc, sys, SUITE["fixtures"][name]; ws, opts...))
        finally
            close(group)
        end
    end
    requests = get(ENV, "PFW_MACE_REQUESTS", "E,EF,EFV")
    if requests == "parity"
        push!(rows, (; fixture=name, case..., request="EFV", boundary="parity"))
    end
    for (request, method, force, strain) in REQUESTS
        if request ∉ split(requests, ',')
            continue
        end
        prep() = HAS_OPTIMIZATIONS ? prepared_optimized(calc, ws, channels, force, strain, layers, budget) :
                                    prepared(calc.model, ws.workgroups, channels, force, strain)
        public_call() = method(sys, calc; workspace=ws, reuse_topology=false, opts...)
        for (boundary, run) in (("prepared", prep), ("end_to_end", public_call))
            stats = samples(run, count)
            density_bytes = HAS_OPTIMIZATIONS ? M.density_cache_bytes(ws) : 0
            selected = HAS_OPTIMIZATIONS ? findall(x -> !isnothing(x), collect(ws.densities)) : Int[]
            projection_bytes = HAS_OPTIMIZATIONS ? sum(sizeof, Iterators.flatten(ws.species_projections); init=0) +
                                                   sum(sizeof, Iterators.flatten(ws.atom_projections); init=0) : 0
            push!(rows, (; fixture=name, case..., request, boundary, stats..., density_bytes, selected,
                         projection_bytes, peak_rss_kib=peak_rss_kib()))
        end
    end
    if HAS_OPTIMIZATIONS && get(ENV, "PFW_MACE_REPLAY", "0") == "1"
        function replay()
            times = (Ref(UInt64(0)), Ref(UInt64(0)))
            prepared_optimized(calc, ws, channels, true, true, layers, budget; replay_ns=times)
            [1e-9*t[] for t in times]
        end
        replay()
        times = [replay() for _ in 1:count]
        push!(rows, (; fixture=name, case..., request="EFV", boundary="density_replay", times,
                     layer_medians_s=[median(t[i] for t in times) for i in 1:2]))
    end
    @info "benchmark case" config name case.atoms case.edges
end

function optimize_main()
    phase, id, path, reference, output, count = ARGS[1:6]
    count = parse(Int, count)
    cases = length(ARGS) > 6 ? ARGS[7:end] : SUITE["models"][id]
    systems = map(cases) do name
        startswith(name, "dimers") ? dimer_grid(parse(Int, name[7:end])) : read_fixture(SUITE["fixtures"][name])
    end
    env = metadata(path, id)
    @assert occursin(r": \d+$", env.cpu_affinity) && Threads.nthreads() == 1
    calc = M.load_model(path)
    config, policy = split(phase, '/'; limit=2)
    config in ("start", "legacy", "silu", "species", "atom", "exact", "spline") ||
        error("Unknown MACE FP64 configuration $config")
    (config == "start") == !HAS_OPTIMIZATIONS ||
        error("The start configuration requires the starting checkout and other configurations require the optimized checkout")
    layers = Tuple(parse(Int, string(c)) for c in policy)
    budget = parse(Int, get(ENV, "PFW_MACE_DENSITY_BUDGET", string(64*1024^2)))
    info = Dict{String,Any}(string(k) => v for (k,v) in pairs(env))
    info["configuration"] = config
    info["requested_layers"] = collect(Int, layers)
    info["density_budget"] = budget
    HAS_OPTIMIZATIONS && (info["density_restore"] = "scratch_copy")
    if config == "spline"
        # Separate conversion/compilation from every timed steady-state request.
        selected = findall(x -> !startswith(x, "dimers"), cases)
        elements = sort!(unique([Int(AtomsBase.atomic_number(AtomsBase.species(sys, i)))
                                 for sys in systems for i in 1:length(sys)]))
        lower = parse(Float64, get(ENV, "PFW_MACE_SPLINE_MIN", "0.65"))
        max_bytes = parse(Int, get(ENV, "PFW_MACE_SPLINE_BUDGET", string(512*1024^2)))
        max_intervals = parse(Int, get(ENV, "PFW_MACE_SPLINE_MAX_INTERVALS", "32768"))
        fit = @timed M.spline_calculator(calc; species=elements, distance_domain=(lower, calc.model.basis.cutoff),
                                         validation_systems=systems[selected], max_bytes, max_intervals,
                                         radial_atol=1e-9, derivative_atol=2e-6)
        calc = fit.value
        info["spline_conversion_seconds"] = fit.time
        info["spline_conversion_compile_seconds"] = hasproperty(fit, :compile_time) ? fit.compile_time : 0.0
        info["spline_conversion_allocated_bytes"] = fit.bytes
        info["spline_conversion_peak_rss_kib"] = peak_rss_kib()
        info["spline_max_bytes"] = max_bytes
        info["spline_max_intervals"] = max_intervals
        info["spline"] = condensed_report(calc)
        info["spline_validation_cases"] = cases[selected]
    end
    rows = NamedTuple[]
    h5open(reference, "r") do ref
        @assert read_attribute(ref, "checkpoint_sha256") == env.checkpoint_sha256
        for (name, sys) in zip(cases, systems)
            run_case!(rows, calc, ref, name, sys, count, config, layers, budget)
            save(output, (; (Symbol(k)=>v for (k,v) in info)...), rows)
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && optimize_main()
