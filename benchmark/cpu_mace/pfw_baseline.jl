using ExtXYZ, SHA, TOML, Statistics, Profile
using LinearAlgebra: det
include(joinpath(@__DIR__, "..", "..", "examples", "mace", "validate_foundation.jl"))
include("profile_stages.jl")

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const SUITE = TOML.parsefile(joinpath(@__DIR__, "suite.toml"))
const REQUESTS = (("E", AC.potential_energy, false, false),
                  ("EF", AC.energy_forces, true, false),
                  ("EFV", AC.energy_forces_virial, true, true))

digest(path) = open(io -> bytes2hex(sha256(io)), path)
fixturepath(spec) = joinpath(ROOT, "data", "structures", spec["file"])

function read_fixture(spec)
    sys = ExtXYZ.Atoms(ExtXYZ.read_frame(fixturepath(spec)))
    H = reduce(hcat, map(c -> ustrip.(u"Å", c), AtomsBase.cell_vectors(sys)))
    @assert det(H) > 0 && all(AtomsBase.periodicity(sys)) && length(sys) == spec["atoms"]
    symbols = [string(Symbol(AtomsBase.species(sys, i))) for i in 1:length(sys)]
    @assert Dict(s => count(==(s), symbols) for s in unique(symbols)) == spec["composition"]
    sys
end

function parity(group, calc, sys, spec; ws=M.MACEWorkspace(), kwargs...)
    H = reduce(hcat, map(c -> ustrip.(u"Å", c), AtomsBase.cell_vectors(sys)))
    X = reduce(hcat, [ustrip.(u"Å", AtomsBase.position(sys, i)) for i in 1:length(sys)])
    Z = [AtomsBase.atomic_number(AtomsBase.species(sys, i)) for i in 1:length(sys)]
    @assert all(isfinite, X) && X == read(group, "positions")
    @assert H == read(group, "cell") && Z == read(group, "species")
    @assert AtomsBase.periodicity(sys) == Tuple(Bool.(read(group, "pbc")))
    fixture_sha = digest(fixturepath(spec))
    @assert fixture_sha == read_attribute(group, "fixture_sha256")
    result = AC.energy_forces_virial(sys, calc; workspace=ws, reuse_topology=false, kwargs...)
    model = getfield(calc, :model)
    channels = M.species_channels(sys, model)
    terms = M.energy_terms(model, ws.workgroups, channels)

    indices = read(group, "edges")
    expected = [(edge[1]+1, edge[2]+1, edge[3:5]...) for edge in eachcol(indices)]
    order = sortperm(expected)
    graph = sort!(image_graph(ws); by=first)
    @assert first.(graph) == expected[order] "directed image graph differs from Torch-MACE"
    maxvec = maximum(abs, reduce(hcat, last.(graph)) - read(group, "vectors")[:,order])
    @assert maxvec <= 3e-14
    forces = reduce(hcat, map(f -> ustrip.(u"eV/Å", f), result.forces))
    virial = ustrip.(u"eV", result.virial)
    energy = ustrip(u"eV", result.energy)
    interaction = terms.interaction_energy
    ref_energy, ref_interaction = only(read(group, "energy")), only(read(group, "interaction"))
    ref_forces, ref_virial = read(group, "forces"), permutedims(read(group, "virial"))
    maxerr(a,b) = maximum(abs, a .- b)
    @assert abs(energy - ref_energy) <= 2e-8
    for (a,b) in ((interaction,ref_interaction), (forces,ref_forces), (virial,ref_virial))
        @assert all(abs.(a .- b) .<= 3e-9 .+ 2e-11 .* abs.(b))
    end
    @assert all(isfinite, forces)
    degree = zeros(Int, length(sys))
    for (edge, _) in graph
        degree[edge[2]] += 1
    end
    stats = (; fixture_sha256=fixture_sha, atoms=length(sys), volume_A3=det(H),
        cutoff=model.basis.cutoff, edges=length(graph), mean_degree=mean(degree),
        p95_degree=quantile(degree,0.95), max_degree=maximum(degree), image_graph_equal=true,
        displacement_error_A=maxvec, energy_error_eV=abs(energy-ref_energy),
        interaction_error_eV=abs(interaction-ref_interaction),
        force_error_eV_A=maxerr(forces,ref_forces), virial_error_eV=maxerr(virial,ref_virial),
        reference_max_force_eV_A=maximum(abs,ref_forces))
    stats, ws, channels
end

function samples(run, count; divisor=1)
    run()
    rows = [@timed run() for _ in 1:count]
    seconds = [r.time/divisor for r in rows]
    bytes = [r.bytes/divisor for r in rows]
    allocations = [Base.gc_alloc_count(r.gcstats)/divisor for r in rows]
    gc = [r.gctime/divisor for r in rows]
    (; seconds, median_s=median(seconds), min_s=minimum(seconds), max_s=maximum(seconds), n=count,
       bytes, allocations, gc_seconds=gc, median_allocated_bytes=median(bytes),
       median_allocations=median(allocations), median_gc_s=median(gc))
end

function prepared(model, groups, channels, force, strain)
    e = M.evaluate_mace(model, groups, channels, false)
    force ? (e, M.reverse_mace!(model, groups; force, strain)) : e
end

function metadata(path, model_id)
    (; model_id, backend="PFW", model_sha256=digest(path),
       checkpoint_sha256=h5open(f -> read_attribute(f, "checkpoint_sha256"), path, "r"),
       compute_dtype="float64", julia=string(VERSION), julia_threads=Threads.nthreads(),
       blas_threads=BLAS.get_num_threads(), blas=string(BLAS.get_config()),
       thread_env=Dict(k=>get(ENV,k,"") for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")),
       packages=Dict(string(nameof(m))=>string(Base.pkgversion(m)) for m in (PotentialFrameWork, HDF5, ExtXYZ, AtomsBase, AC)),
       cpu=Sys.CPU_NAME, os=string(Sys.KERNEL), arch=string(Sys.ARCH),
       cpu_affinity=strip(read(`taskset -pc $(getpid())`,String)),
       topology="reuse_topology=false on end-to-end calls; immutable geometry in prepared calls")
end

function save(path, meta, rows)
    open(path,"w") do io
        TOML.print(io, Dict("metadata"=>Dict(pairs(meta)), "results"=>[Dict(pairs(r)) for r in rows]))
    end
end

function replay_pfw(calc, trajectory, first, count, repetitions)
    frames = ExtXYZ.Atoms.(ExtXYZ.read_frames(trajectory, first+1:first+count))
    @assert length(frames) == count && all(s -> all(AtomsBase.periodicity(s)), frames)
    function run()
        ws = M.MACEWorkspace()
        for sys in frames
            AC.energy_forces_virial(sys, calc; workspace=ws, reuse_topology=false)
        end
    end
    (; boundary="replay", request="EFV", trajectory_sha256=digest(trajectory),
       first_frame_zero_based=first, frames=count, rebuilds_per_sample=count, topology="rebuild",
       samples(run,repetitions; divisor=count)...)
end

function baseline_main()
    length(ARGS) >= 6 || error("Usage: pfw_baseline.jl parity|timing|combined|profile|graph|replay MODEL_ID MODEL.h5 REF.h5 OUTPUT.toml SAMPLES [CASE ... or TRAJECTORY FIRST COUNT]")
    phase, id, path, ref, out = ARGS[1:5]
    count = parse(Int,ARGS[6])
    @assert count >= 1 && Threads.nthreads() == 1
    meta = metadata(path,id)
    @assert occursin(r": \d+$", meta.cpu_affinity) "pin the process to one logical CPU using taskset"
    calc = M.load_model(path)
    if phase == "replay"
        trajectory, first, frames = ARGS[7:9]
        start, frame_count = parse.(Int, (first,frames))
        @assert start >= 0 && frame_count >= 1
        save(out,meta,[replay_pfw(calc,trajectory,start,frame_count,count)])
        return
    end
    cases = length(ARGS) > 6 ? ARGS[7:end] : SUITE[phase in ("profile","graph") ? "profiles" : "models"][id]
    rows = NamedTuple[]
    h5open(ref,"r") do reference
        @assert meta.checkpoint_sha256 == read_attribute(reference,"checkpoint_sha256")
        for name in cases
            spec = SUITE["fixtures"][name]
            sys = read_fixture(spec)
            group = reference[name]
            validated, ws, channels = try
                parity(group,calc,sys,spec)
            finally
                close(group)
            end
            case = (; fixture=name, validated...)
            @info "benchmark case" phase name case.atoms case.edges
            if phase == "parity"
                push!(rows,case)
            elseif phase == "combined"
                stats = samples(() -> AC.energy_forces_virial(sys,calc; workspace=ws,reuse_topology=false), count)
                push!(rows,(; case..., request="EFV", boundary="end_to_end", stats...))
            elseif phase == "timing"
                for (request, method, force, strain) in REQUESTS
                    p = samples(() -> prepared(calc.model, ws.workgroups, channels, force, strain), count)
                    e = samples(() -> method(sys,calc; workspace=ws,reuse_topology=false), count)
                    push!(rows,(; case..., request, boundary="end_to_end", e...))
                    push!(rows,(; case..., request, boundary="prepared", p...))
                end
            elseif phase == "profile"
                append!(rows, profile_case(sys,calc,ws,channels,case,count))
            elseif phase == "graph"
                run() = M.prepare_mace!(ws, sys, calc.model, M.species_channels(sys,calc.model), false)
                stats = samples(run,count)
                push!(rows,(; case..., boundary="graph_only", stats...))
            else
                error("Unknown phase $phase")
            end
            save(out,meta,rows)
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && baseline_main()
