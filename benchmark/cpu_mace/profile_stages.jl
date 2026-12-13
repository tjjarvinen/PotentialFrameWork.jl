# Classify one sampled stack, using Julia's inlined source frames and callers of BLAS.
function profile_stage(frames)
    funcs = Set(f.func for f in frames)
    has(names...) = any(in(funcs), names)
    reverse = has(:reverse_mace!, :reverse_layer_sites!, :reverse_layer!)
    if any(f -> occursin("jl_gc", string(f.func)), frames)
        "gc"
    elseif has(:prepare_mace!, :prepare_neighbors!, :form_numa_workers!)
        "graph"
    elseif has(:edge_intermediates!, :radial_basis!, :harmonics!, :radial_pullback, :harmonic_pullback)
        if has(:dense_stage!, :radial_network!) && has(:edge_intermediates!)
            reverse ? "reverse_radial_mlp_recompute" : "radial_mlp"
        else
            reverse ? "reverse_edge_basis" : "edge_basis"
        end
    elseif has(:tensor_product_pullback!)
        "message_adjoint"
    elseif has(:dense_pullback!) && has(:edge_pullback!)
        "radial_mlp_adjoint"
    elseif has(:seed_readout!, :readout, :energy_terms)
        "readout_energy"
    elseif has(:contract_pullback!, :contract_term_pullback!, :update_pullback!)
        "products_adjoint"
    elseif has(:contract!, :add_term!, :update_features!)
        reverse ? "reverse_products" : "products_mix"
    elseif has(:lift_sender!, :project_sender!, :accumulate_edge!, :interaction_density!, :interaction_pullback!)
        reverse ? "reverse_message_recompute" : "message_aggregation"
    elseif has(:reverse_layer_sites!, :edge_pullback!)
        "other_force_virial_reverse"
    elseif has(:site_density!)
        reverse ? "reverse_edge_geometry" : "edge_geometry"
    else
        "other"
    end
end

using Libdl

function hardware_counters(batch, count)
    path = get(ENV, "PFW_MACE_COUNTERS", "")
    isempty(path) && return (; status="counter helper not supplied")
    handle = dlopen(path)
    fds = Vector{Cint}(undef, 3)
    values = zeros(UInt64, 6)
    try
        start = dlsym(handle, :mace_perf_open)
        stop = dlsym(handle, :mace_perf_read)
        error = ccall(start, Cint, (Ptr{Cint},), fds)
        error == 0 || return (; status="perf_event_open errno $error")
        try
            batch()
        finally
            error = ccall(stop, Cint, (Ptr{Cint}, Ptr{UInt64}), fds, values)
        end
        error == 0 || return (; status="perf_event read errno $error")
        _, enabled, running, cycles, instructions, cache_misses = values
        (; status="ok", enabled_ns=enabled, running_ns=running, multiplex_scale=enabled/running,
           cycles_per_call=cycles*(enabled/running)/count,
           instructions_per_call=instructions*(enabled/running)/count,
           cache_misses_per_call=cache_misses*(enabled/running)/count)
    finally
        dlclose(handle)
    end
end

function profile_case(sys, calc, ws, channels, case, count)
    map((first(REQUESTS),last(REQUESTS))) do (label, request, _, _)
        run() = request(sys,calc; workspace=ws,reuse_topology=false)
        function batch()
            for _ in 1:count
                run()
            end
        end
        run()
        batch()
        unprofiled_s = @elapsed batch()
        Profile.init(n=8_000_000,delay=0.001)
        Profile.clear()
        profiled_s = @elapsed Profile.@profile batch()
        data, dict = Profile.retrieve(include_meta=false)
        counts = Dict{String,Int}()
        frames = Base.StackTraces.StackFrame[]
        for ip in data
            if iszero(ip)
                isempty(frames) && continue
                stage = profile_stage(frames)
                counts[stage] = get(counts,stage,0) + 1
                empty!(frames)
            else
                append!(frames,dict[ip])
            end
        end
        total = sum(values(counts))
        @assert total > 0
        stages = Dict(k => Dict("samples"=>n,"fraction"=>n/total,
            "estimated_s_per_call"=>n/total*unprofiled_s/count) for (k,n) in counts)
        (; case..., request=label, boundary="end_to_end_sampling", n=count, sampled_stacks=total,
           unprofiled_s, profiled_s, unprofiled_s_per_call=unprofiled_s/count,
           sampling_period_s=0.001, hardware=Dict(pairs(hardware_counters(batch,count))), stages)
    end
end
