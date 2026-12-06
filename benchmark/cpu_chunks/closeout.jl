# Run from the repository root with a one-CPU-per-core taskset mask.
# ARGS: closeout OUTPUT.toml [samples=5] [grids=12,24]
include("threading.jl")
using ChainRulesCore, ForwardDiff
include("../../examples/site_training_support.jl")
using .SiteTrainingSupport: SmoothInvariantHead
const NI=PotentialFrameWork.NeighbourInterface
const PP=PotentialFrameWork.PairPotentials

function record!(out,name,f,n)
    println(name); flush(stdout)
    result=sample(f)
    result["ns_per_atom"]=result["median_s"]*1e9/n
    out[name]=result
end

function scalar_case!(report,grid)
    model_path=joinpath(ROOT,"data/ace_ref/resolved_model_v1.toml")
    m,ps,st=A.load_resolved(model_path)
    d=bcc_geometry(grid,[13,22])
    frames=[TestSystem(d.positions .+ shift .* [sin(i*(a+.31)) for a=1:3,i in axes(d.positions,2)],
        d.cell,(true,true,true),ChemicalSpecies.(d.species)) for shift in (0.,1e-5,-1e-5)]
    calc=A.ACECalculator(m,ps,st;slots=NTHREADS,width=4)
    state=A.ACEEvaluationState(calc)
    opts=(executor=:threaded,workers=NTHREADS,groups=1)
    out=report["scalar"]=Dict{String,Any}("atoms"=>length(first(frames)),"model_sha256"=>sha(model_path),
        "source_sha256"=>m.source_sha256,"cutoff_A"=>NI.search_cutoff(m),"width"=>4,"batch_size"=>1,"groups"=>1)
    fresh(s)=AC.calculate(EFV,s,calc,ps,state;opts...)
    refresh(s)=AC.calculate(EFV,s,calc,ps,state;opts...,reuse_topology=true)
    oracle(s)=AC.calculate(EFV,s,calc;executor=:colored,parallel=false)
    try
        for frame in frames
            reference=oracle(frame)
            check_result(fresh(frame),reference)
            check_result(refresh(frame),reference)
        end
        N=length(first(frames))
        record!(out,"public_fresh",replay(fresh,frames),N)
        record!(out,"public_refresh",replay(refresh,frames),N)
        NTHREADS==1 && record!(out,"serial_colored_public_fresh",replay(oracle,frames),N)
        out["active_edges"]=count(state.chunks.neighbours.environment.active)
        out["site_scratch_bytes"]=sum(s -> Base.summarysize(s.numerical),state.worker_scratch;init=0)
        if NTHREADS==1 && state.scratch!==nothing
            out["site_scratch_bytes"]=Base.summarysize(state.scratch.numerical)
        end
    finally
        close(state)
    end
end

gradient_tree(x)=x
gradient_tree(x::Tangent)=map(gradient_tree,ChainRulesCore.backing(x))

function check_pullback(actual,reference)
    @assert isapprox(actual[2],reference[2];atol=1e-8,rtol=1e-10)
    @assert isapprox(PP.parameter_flatten(gradient_tree(actual[4])),
                     PP.parameter_flatten(gradient_tree(reference[4]));atol=1e-8,rtol=1e-10)
end

function reverse_storage(X,p,ps,n,bars,opts;request=NI.SiteInputs(),outputs=NI.SiteOutputs())
    probe(timings)=NL.site_pullback(X,p,ps,n,bars;request,outputs,opts...,timings)
    probe(NL.ChunkTimings())
    stats=NL.ChunkTimings()
    measured=@timed probe(stats)
    layout=NL.form_numa_workers(n,1;scatter_capacity=opts.scatter_capacity)
    slots=length(stats.site)
    wave_slots=if slots==1
        1
    else
        plan=NL.chunk_thread_plan(layout,slots)
        plan.workers*plan.batches
    end
    scatter_bytes=request.displacements ? wave_slots*stats.capacity*sizeof(SVector{3,Float64}) : 0
    Dict("seconds"=>measured.time,"slots"=>slots,"scatter_bytes"=>scatter_bytes,
        "parameter_buffer_bytes"=>stats.reverse_parameter_bytes,"scratch_bytes"=>stats.reverse_scratch_bytes,
        "explicit_worker_workspace_bytes"=>scatter_bytes+stats.reverse_parameter_bytes+stats.reverse_scratch_bytes,
        "site_slot_s"=>stats.site.*1e-9,"merge_barriers_s"=>stats.merge_barrier*1e-9,
        "parameter_reduction_s"=>stats.rebuild["parameter_reduction"],"layout_s"=>stats.rebuild["layout"],
        "temporary_high_water_bytes"=>"unavailable; allocating local site products excluded from explicit workspace")
end

function mixed_case!(report,grid)
    l,fp,_=SiteTrainingSupport.setup()
    ps=(features=fp,head=(weights=[0.7,-0.3,0.4,0.6],bias=0.2,amplitude=0.8,quadratic=0.11))
    model=A.ACEFeatureEnergy(l,SmoothInvariantHead())
    d=bcc_geometry(grid,[8,14])
    frames=[TestSystem(d.positions .+ shift .* [sin(i*(a+.31)) for a=1:3,i in axes(d.positions,2)],
        d.cell,(true,true,true),ChemicalSpecies.(d.species)) for shift in (0.,1e-5,-1e-5)]
    geometry(s)=NL.prepare_neighbors(s,l;width=4,coloring=false)
    n=geometry(first(frames)); X=copy(n.positions); N=size(X,2)
    positions=[copy(geometry(f).positions) for f in frames]
    opts=(executor=:threaded,workers=NTHREADS,groups=1,scatter_capacity=4096)
    out=report["mixed"]=Dict{String,Any}("atoms"=>N,"active_edges"=>count(n.environment.active),"cutoff_A"=>l.cutoff,
        "irreps"=>[Dict("L"=>s.L,"parity"=>string(s.parity),"channels"=>s.channels) for s in l.irreps],
        "parameters"=>length(PP.parameter_flatten(ps)),"parameter_layout"=>"mixing, scale, custom radial, and invariant head")
    reference=A.ace_features(X,l,fp,n.environment,n.cell)
    candidate=A.ace_features_chunks(X,l,fp,n;opts...)
    @assert all(isapprox.(reference,candidate;atol=1e-10,rtol=1e-10))
    head_ref=A.feature_energy_evaluate(X,model,ps,n)
    head=A.feature_energy_evaluate(X,model,ps,n;opts...)
    @assert isapprox(head.energy,head_ref.energy;atol=1e-10)
    @assert isapprox(head.forces,head_ref.forces;atol=1e-10) && isapprox(head.virial,head_ref.virial;atol=1e-10)
    record!(out,"features_fixed",replay(x -> A.ace_features_chunks(x,l,fp,n;opts...),positions),N)
    record!(out,"features_fresh",replay(frames) do s
        prep=geometry(s)
        A.ace_features_chunks(prep.positions,l,fp,prep;opts...)
    end,N)
    record!(out,"head_efv_fixed",replay(x -> A.feature_energy_evaluate(x,model,ps,n;opts...),positions),N)
    record!(out,"head_efv_fresh",replay(frames) do s
        prep=geometry(s)
        A.feature_energy_evaluate(prep.positions,model,ps,prep;opts...)
    end,N)
    if NTHREADS==1
        record!(out,"serial_functional_features_fixed",() -> A.ace_features(X,l,fp,n.environment,n.cell),N)
        record!(out,"serial_site_head_efv_fixed",() -> A.feature_energy_evaluate(X,model,ps,n),N)
    end

    # The closure summary includes copied model metadata, graph, parameters and
    # projector/template metadata. Models and geometry are read-only during a pass.
    featurebars=map(h -> reshape(sin.(1:length(h)),size(h)),candidate)
    forcebars=(forces=reshape(cos.(1:3N),3,N),virial=reshape(sin.(1:9),3,3))
    ad_features()=rrule(A.ace_features_chunks,X,l,fp,n;opts...)
    ad_head(;kwargs...)=rrule(A.feature_energy_evaluate,X,model,ps,n;opts...,kwargs...)
    _,feature_back=ad_features()
    _,head_back=ad_head()
    _,weights_back=ad_head(;input_derivatives=NI.SiteInputs(false,true))
    _,serial_feature_back=rrule(A.ace_features_chunks,X,l,fp,n)
    _,serial_head_back=rrule(A.feature_energy_evaluate,X,model,ps,n)
    check_pullback(feature_back(featurebars),serial_feature_back(featurebars))
    check_pullback(head_back(forcebars),serial_head_back(forcebars))
    out["reverse_serial_parity"]=true
    old_feature=deepcopy((X,A.FeatureSiteModel(l),fp,n))
    saved_feature=NL.site_snapshot(X,A.FeatureSiteModel(l),fp,n)
    out["retained_forward"]=Dict("feature_rule_bytes"=>Base.summarysize(feature_back),
        "head_rule_bytes"=>Base.summarysize(head_back),
        "old_feature_snapshot_bytes"=>Base.summarysize(old_feature),
        "old_neighbor_build_scratch_bytes"=>Base.summarysize(old_feature[4].build),
        "new_feature_snapshot_bytes"=>Base.summarysize(saved_feature),
        "new_neighbor_build_header_bytes"=>Base.summarysize(saved_feature[4].build),
        "feature_graph_with_footprints_bytes"=>Base.summarysize(saved_feature[4].environment),
        "positions_payload_bytes"=>sizeof(X),"feature_parameter_bytes"=>Base.summarysize(fp))
    record!(out,"feature_rule_forward",ad_features,N)
    record!(out,"head_rule_forward",ad_head,N)
    record!(out,"feature_vjp_geometry_and_parameters",() -> feature_back(featurebars),N)
    record!(out,"force_virial_vjp_geometry_and_parameters",() -> head_back(forcebars),N)
    record!(out,"readout_weight_only_force_virial_loss",() -> weights_back(forcebars)[4].features.mixing,N)
    out["readout_weight_only_scope"]="geometry omitted; the pullback still computes all feature and head parameters"
    ext=Base.get_extension(PotentialFrameWork,:PotentialFrameWorkChainRulesCoreExt)
    fbars=(energy=nothing,forces=nothing,virial=nothing,features=ext.BlockSiteCotangents(featurebars,N))
    hbars=merge((energy=nothing,features=nothing),forcebars)
    out["feature_reverse_storage"]=reverse_storage(X,A.FeatureSiteModel(l),fp,n,fbars,opts;outputs=NI.SiteOutputs(false,false,true))
    out["head_reverse_storage"]=reverse_storage(X,A.FeatureEnergySiteModel(model),ps,n,hbars,opts)
    out["weight_only_reverse_storage"]=reverse_storage(X,A.FeatureEnergySiteModel(model),ps,n,hbars,opts;request=NI.SiteInputs(false,true))
end

function closeout()
    @assert MODE=="closeout" && SAMPLES>0 && Threads.nthreads(:interactive)==0
    BLAS.set_num_threads(1)
    report=Dict{String,Any}("revision"=>readchomp(`git rev-parse HEAD`),"working_tree"=>read(`git status --short`,String),
        "julia"=>string(VERSION),"cpu"=>Sys.cpu_info()[1].model,"threads"=>NTHREADS,
        "blas_threads"=>BLAS.get_num_threads(),"affinity"=>readchomp(`taskset -pc $(getpid())`),
        "versions"=>Dict(id.name=>string(pkgversion(mod)) for (id,mod) in Base.loaded_modules if id.name in
            ("AtomsBase","AtomsCalculators","SIMD","SpheriCart","StaticArrays","ForwardDiff","ChainRulesCore","KernelAbstractions","AcceleratedKernels")),
        "harness_sha256"=>sha(@__FILE__),"threading_harness_sha256"=>sha(joinpath(@__DIR__,"threading.jl")),
        "fixture_sha256"=>sha(joinpath(@__DIR__,"../../examples/site_training_support.jl")),
        "workload_sha256"=>sha(joinpath(@__DIR__,"../gpu_ace/workloads.jl")),"source_sha256"=>source_hashes(),
        "samples"=>SAMPLES,"cases"=>Dict{String,Any}[])
    grids=length(ARGS)>=4 ? parse.(Int,split(ARGS[4],",")) : [GRID]
    for grid in grids
        case=Dict{String,Any}("grid"=>grid)
        push!(report["cases"],case)
        scalar_case!(case,grid)
        save(report)
        mixed_case!(case,grid)
        save(report)
    end
end
closeout()
