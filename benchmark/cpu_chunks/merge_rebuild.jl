# Run from the repository root. ARGS: merge|rebuild OUTPUT.toml [samples=10] [grid=12]
include("threading.jl")

function observations(f, g, frames)
    functions = (f, g)
    records = (Dict{String,Any}[], Dict{String,Any}[])
    for run in -1:SAMPLES
        frame = frames[mod1(run, length(frames))]
        for index in (isodd(run) ? (1,2) : (2,1))
            call = functions[index]
            measured = @timed call(frame)
            run > 0 && push!(records[index], Dict("frame"=>mod1(run,length(frames)),
                "seconds"=>measured.time, "bytes"=>measured.bytes, "gc_s"=>measured.gctime))
        end
    end
    records
end

function paired_summary(workers,inline)
    difference=[i["seconds"]-w["seconds"] for (w,i) in zip(workers,inline)]
    ratio=[i["seconds"]/w["seconds"] for (w,i) in zip(workers,inline)]
    Dict("inline_minus_workers_s"=>difference,"inline_over_workers"=>ratio,
         "median_difference_s"=>median(difference),"median_ratio"=>median(ratio),
         "difference_range_s"=>collect(extrema(difference)))
end

route_counts(plan)=[sum(length,wave.routes) for wave in plan.waves]
merged_values(plan)=[sum(length(run.local_range) for route in wave.routes for run in route) for wave in plan.waves]

function synthetic_scatter(w,plan,::Val{WIDTH}) where WIDTH
    T=SVector{WIDTH,Float64}
    # Each vector element holds one destination, with feature components
    # contiguous, as in a packed (m, channel, atom) layout. Prefill each wave
    # slot outside the timed replay. All lanes are distinct and nonzero.
    capacity=w.observed_capacity
    source=[((features=[T(ntuple(lane -> sin(lane+.1*k+.2*slot+.3*batch),WIDTH))
                         for k in 1:capacity],),NamedTuple())
            for batch in 1:plan.batches, slot in 1:plan.workers]
    pool=w.pool
    dest=(features=zeros(T,length(w.neighbours.p)),)
    function replay(inline)
        fill!(dest.features,zero(T))
        elapsed=0
        for wave in plan.waves
            job=slot -> NL.merge_chunk_routes!(dest,source,wave.routes[slot])
            start=time_ns()
            if inline
                for slot in 1:plan.mergers; job(slot); end
            else
                NL.dispatch_chunk_workers!(job,pool,plan.mergers)
            end
            elapsed+=time_ns()-start
        end
        elapsed*1e-9
    end
    replay(false)
    oracle=copy(dest.features)
    replay(true)
    @assert oracle==dest.features
    a,b=Float64[],Float64[]
    for run in -1:SAMPLES
        for inline in (isodd(run) ? (true,false) : (false,true))
            t=replay(inline)
            run>0 && push!(inline ? b : a,t)
        end
    end
    as=[Dict("seconds"=>t) for t in a]; bs=[Dict("seconds"=>t) for t in b]
    Dict("width"=>WIDTH,"workers_s"=>a,"inline_s"=>b,"paired"=>paired_summary(as,bs),
         "route_counts_per_wave"=>route_counts(plan),
         "source_bytes_per_wave"=>merged_values(plan).*sizeof(T),
         "peak_scatter_bytes"=>length(source)*capacity*sizeof(T),
         "destination_bytes"=>length(dest.features)*sizeof(T))
end

function public_merge_observations(workers,inline,frames)
    records=(Dict{String,Any}[],Dict{String,Any}[])
    calls=(workers,inline)
    for run in -1:SAMPLES
        frame=frames[mod1(run,length(frames))]
        for policy in (isodd(run) ? (1,2) : (2,1))
            # Use ordinary dispatch, with only coordinator timestamps for the
            # synchronized merge interval. Public latency is sampled separately.
            stats=NL.ChunkTimings(;trace_merges=false)
            calls[policy](frame;timings=stats)
            raw=[wave["wall_ns"]-wave["sums_ns"] for wave in stats.merge_waves]
            run>0 && push!(records[policy],Dict("frame"=>mod1(run,length(frames)),
                "seconds"=>sum(raw)*1e-9,"merge_wave_ns"=>raw,"slot_capacity"=>stats.capacity,
                "peak_active_slots"=>stats.peak_slots))
        end
    end
    Dict("workers"=>records[1],"inline"=>records[2],"paired"=>paired_summary(records...))
end

function active_graph(n)
    env = n.environment
    [sort!([(env.neighbours[k],Tuple(env.shifts[k])) for k in env.offsets[1,i]:env.offsets[end,i]-1
             if env.active[k]]) for i in eachindex(env.species)]
end

function rebuild_probes(sys, calc, ps, state, opts)

    stats = NL.ChunkTimings()
    public_call = @timed AC.calculate(EFV,sys,calc,ps,state; opts...,timings=stats)
    n = state.chunks.neighbours
    if hasproperty(stats, :rebuild)
        return Dict("environment_s"=>copy(n.environment.timings), "rebuild"=>copy(stats.rebuild),
                    "instrumented_public_s"=>public_call.time)
    end
    # Starting-revision component probes are independent of the timed public call.
    # Environment keys include nested extraction/sort/topology and snapshot traversal.
    input = A.ace_inputs(sys,calc.model;environment=A.FullEnvironment(;width=4),precision=Float64)
    order = @timed NL.chunk_neighbours(sys,input.environment,input.positions,input.cell)
    layout = @timed NL.form_numa_workers(order.value,1)
    routes = @timed NL.chunk_thread_plan(layout.value,opts.workers)
    metric(t) = Dict("seconds"=>t.time,"bytes"=>t.bytes,"gc_s"=>t.gctime)
    Dict("environment_s"=>copy(input.environment.timings),"instrumented_public_s"=>public_call.time,
         "independent"=>Dict("cell_order"=>metric(order),"layout"=>metric(layout),"routes"=>metric(routes)))
end

function run_campaign_case!(report, name, model_path, d)
    model, ps, st = A.load_resolved(model_path)
    displacement = [sin(i*(j+.31)) for j=1:3,i=1:size(d.positions,2)]
    frames = [TestSystem(d.positions .+ a .* displacement,d.cell,(true,true,true),
                         ChemicalSpecies.(d.species)) for a in (0.,1e-5,-1e-5)]
    calc = A.ACECalculator(model,ps,st;width=4,batch_size=1,slots=NTHREADS)
    state = A.ACEEvaluationState(calc)
    oracle = [AC.calculate(EFV,frame,calc;executor=:colored,parallel=false) for frame in frames]
    opts = (;executor=:threaded, workers=NTHREADS, groups=1)
    fresh(frame; kwargs...) = AC.calculate(EFV,frame,calc,ps,state;opts...,kwargs...)
    refresh(frame; kwargs...) = fresh(frame;reuse_topology=true,kwargs...)
    first_result = fresh(first(frames))
    reference_graph = active_graph(state.chunks.neighbours)
    permutation = copy(state.chunks.neighbours.p)
    for frame in frames
        fresh(frame)
        @assert active_graph(state.chunks.neighbours) == reference_graph
        @assert state.chunks.neighbours.p == permutation
    end
    record = Dict{String,Any}("name"=>name,"atoms"=>length(first(frames)),"model"=>relpath(model_path,ROOT),
        "model_sha256"=>sha(model_path),"width"=>4,"batch_size"=>1,"groups"=>1,
        "scatter_capacity"=>4096,"precision"=>"Float64","active_edges"=>sum(length,reference_graph),
        "cutoff_A"=>A.NI.search_cutoff(model),"product_algorithm"=>string(state.prepared.product_algorithm))
    try
        if MODE == "merge"
            workers(frame; kwargs...) = refresh(frame; kwargs...,_inline_merge=false)
            inline(frame; kwargs...) = refresh(frame; kwargs...,_inline_merge=true)
            plan = state.chunks.plan
            worker_results = workers.(frames)
            inline_results = inline.(frames)
            @assert state.chunks.plan === plan
            for (worker, local_merge, expected) in zip(worker_results, inline_results, oracle)
                check_result(worker,expected)
                @assert (worker.energy,worker.forces,worker.virial) ==
                        (local_merge.energy,local_merge.forces,local_merge.virial)
            end
            @assert all(name -> all(r -> r[name] != first(worker_results)[name],worker_results[2:end]),
                        (:energy,:forces,:virial))
            record["workers"], record["inline"] = observations(workers,inline,frames)
            record["paired"] = paired_summary(record["workers"],record["inline"])
            record["route_counts_per_wave"] = route_counts(plan)
            record["force_source_bytes_per_wave"] = merged_values(plan).*sizeof(SVector{3,Float64})
            record["synthetic_scatter"] = [synthetic_scatter(state.chunks,plan,Val(width)) for width in (3,16,64)]
            record["synchronized_merge"] = public_merge_observations(workers,inline,frames)
            record["scatter_workspace_bytes"] = plan.workers*plan.batches*state.chunks.observed_capacity*sizeof(SVector{3,Float64})
        else
            for (frame, expected) in zip(frames,oracle)
                check_result(fresh(frame),expected)
                check_result(refresh(frame),expected)
            end
            record["fresh"], record["refresh"] = observations(fresh,refresh,frames)
            rebuild_probes(first(frames),calc,ps,state,opts)
            record["probes"] = [rebuild_probes(frame,calc,ps,state,opts) for frame in frames for _ in 1:3]
            moved = copy(d.positions)
            moved[:,1] .+= (1.01,0.79,-0.53)
            changed = TestSystem(moved,d.cell,(true,true,true),ChemicalSpecies.(d.species))
            for executor in (:chunks,:threaded), frame in (changed,first(frames))
                actual = AC.calculate(EFV,frame,calc,ps,state;executor,workers=NTHREADS)
                expected = AC.calculate(EFV,frame,calc;executor=:colored,parallel=false)
                check_result(actual,expected)
                @assert (active_graph(state.chunks.neighbours) == reference_graph) == (frame !== changed)
            end
            @assert first_result.state === state
            check_result(first_result,first(oracle))
            record["changed_graph_verified"] = true
        end
    finally
        close(state)
    end
    push!(report["cases"],record)
    save(report)
    println(name," N=",record["atoms"]," ",MODE," complete"); flush(stdout)
end

function campaign()
    grids=length(ARGS)>=4 ? parse.(Int,split(ARGS[4],",")) : [GRID]
    @assert MODE in ("merge","rebuild") && SAMPLES>0 && all(>=(4),grids)
    BLAS.set_num_threads(1)
    affinity = strip(read(`taskset -pc $(getpid())`,String))
    topology = read(`lscpu -p=CPU,CORE,SOCKET,CACHE`,String)
    cpu_list = last(split(affinity,": "))
    cpus = reduce(vcat,map(split(cpu_list,",")) do part
        limits = parse.(Int,split(part,"-"))
        collect(first(limits):last(limits))
    end)
    rows = [split(row,",") for row in split(topology,'\n') if !isempty(row) && !startswith(row,"#")]
    physical = Set((row[2],row[3]) for row in rows if parse(Int,row[1]) in cpus)
    @assert length(cpus) == length(physical) == NTHREADS && Threads.nthreads(:interactive)==0
    report = Dict("mode"=>MODE,"cpu"=>Sys.cpu_info()[1].model,"julia"=>string(VERSION),
        "threads"=>NTHREADS,"blas_threads"=>BLAS.get_num_threads(),"affinity"=>affinity,
        "cpu_topology"=>topology,"governors"=>Dict(string(cpu)=>readchomp(path) for cpu in cpus
            for path in ("/sys/devices/system/cpu/cpu$cpu/cpufreq/scaling_governor",) if isfile(path)),
        "samples"=>SAMPLES,"grids"=>grids,"source_sha256"=>source_hashes(),
        "starting_revision"=>readchomp(`git rev-parse HEAD`),"working_tree"=>read(`git status --short`,String),
        "harness_sha256"=>sha(@__FILE__),"threading_harness_sha256"=>sha(joinpath(@__DIR__,"threading.jl")),
        "fixture_sha256"=>sha(joinpath(ROOT,"test/fixtures.jl")),
        "workloads_sha256"=>sha(joinpath(ROOT,"benchmark/gpu_ace/workloads.jl")),
        "versions"=>Dict(id.name=>string(pkgversion(mod)) for (id,mod) in Base.loaded_modules
            if id.name in ("AtomsBase","AtomsCalculators","SIMD","SpheriCart","StaticArrays","Unitful",
                           "AcceleratedKernels","KernelAbstractions")),
        "cases"=>Dict{String,Any}[])
    models = joinpath(ROOT,"benchmark/cpu_ace/results/2026-11-10/models")
    for grid in grids
        run_campaign_case!(report,"Ti bcc",joinpath(models,"ti-resolved.toml"),bcc_geometry(grid,[22]))
        run_campaign_case!(report,"Ti–Al–V bcc",joinpath(models,"tialv-resolved.toml"),bcc_geometry(grid,[13,22,23]))
    end
end
campaign()
