NI.make_scratch(p,capacity,T,ps)=NI.make_scratch(p,capacity,T)
NI.site_numeric_type(p,T)=T
NI.output_features(::SiteOutput)=()
# Numerical derivative boundary. Model adapters can prepare slot-local state.
NI.parameter_buffer(p,ps,::Type{T}) where T=parameter_buffer_tree(ps,T)
parameter_buffer_tree(ps::NamedTuple,T)=map(x -> parameter_buffer_tree(x,T),ps)
parameter_buffer_tree(x::Real,T)=Ref(zero(T))
parameter_buffer_tree(x::AbstractArray{<:Real},T)=zeros(T,size(x))
NI.reset_parameter_buffer!(p,b::NamedTuple)=(foreach(x -> NI.reset_parameter_buffer!(p,x),values(b)); nothing)
NI.reset_parameter_buffer!(p,b::Base.RefValue)=(b[]=zero(b[]); nothing)
NI.reset_parameter_buffer!(p,b::AbstractArray)=(fill!(b,zero(eltype(b))); nothing)
function NI.add_parameter_buffer!(p,b::NamedTuple,g::NamedTuple)
    keys(b)==keys(g) || throw(ArgumentError("parameter buffer field mismatch"))
    foreach(k -> NI.add_parameter_buffer!(p,getproperty(b,k),getproperty(g,k)),keys(b)); nothing
end
NI.add_parameter_buffer!(p,b::Base.RefValue,g::Real)=(b[]+=g; nothing)
NI.add_parameter_buffer!(p,b::AbstractArray,g::AbstractArray)=(axes(b)==axes(g) || throw(DimensionMismatch("parameter axes")); b .+= g; nothing)
NI.parameter_value(p,b::NamedTuple)=map(x -> NI.parameter_value(p,x),b)
NI.parameter_value(p,b::Base.RefValue)=b[]
NI.parameter_value(p,b::AbstractArray)=copy(b)

function NI.sites_vjp!(rb,pb,p,batch,ps,bars,scratch;request=NI.SiteInputs())
    for k=1:NI.site_count(batch)
        NI.site_vjp!(rb[k],pb,p,NI.site_at(batch,k),ps,bars[k],scratch;request)
    end
    nothing
end

nonzero_bar(::Nothing)=false
nonzero_bar(x::Number)=!iszero(x)
nonzero_bar(x)=any(nonzero_bar,x)
function validate_site_derivatives(p,outputs,request)
    caps=NI.site_derivative_capabilities(p)
    for key in (:energy,:gradients,:features)
        getproperty(outputs,key) || continue
        cap=getproperty(caps,key)
        for input in (:displacements,:parameters)
            getproperty(request,input) && !getproperty(cap,input) &&
                throw(ArgumentError("$(typeof(p)) does not support $key -> $input site derivatives"))
        end
    end
    nothing
end

numeric_parameter_type(x::Real)=typeof(x)
numeric_parameter_type(x::AbstractArray{<:Real})=eltype(x)
numeric_parameter_type(x::NamedTuple)=promote_type(Float32,map(numeric_parameter_type,values(x))...)
cotangent_numeric_type(::Nothing)=Float32
cotangent_numeric_type(x::Real)=typeof(x)
cotangent_numeric_type(x::AbstractArray{<:Real})=eltype(x)
cotangent_numeric_type(x)=foldl((T,v) -> promote_type(T,cotangent_numeric_type(v)),x;init=Float32)
# Stateless adapters can share their prepared model. ACE installs its mutable
# angular provider in the slot-local adapter, separate from the saved model.
site_worker_model(p)=p
site_snapshot_model(p)=deepcopy(p)
make_reverse_scratch(p,capacity,T,ps,request)=NI.make_scratch(p,capacity,T,ps)

function validate_numerical_options(X,n,executor,workers,batch_size)
    size(X)==size(n.positions) || throw(DimensionMismatch("positions must match prepared neighbors"))
    check_neighbor_topology!(n)
    executor in (:chunks,:threaded) || throw(ArgumentError("executor must be :chunks or :threaded"))
    workers isa Integer && workers>0 || throw(ArgumentError("workers must be a positive integer"))
    batch_size isa Integer && batch_size>0 || throw(ArgumentError("batch_size must be positive"))
    executor===:threaded ? Int(workers) : 1
end

function with_numerical_neighbors(f,X,n,executor,workers,batch_size)
    begin_neighbor_read!(n)
    try
        slots=validate_numerical_options(X,n,executor,workers,batch_size)
        f(slots)
    finally
        end_neighbor_read!(n)
    end
end

function numerical_workgroups(X,n;groups=1,scatter_capacity=4096,timings=nothing)
    start=chunk_clock(timings)
    # This read-only execution view borrows the graph under the caller's reader
    # registration. Give it its own guard for workgroup layout and passes.
    current=read_only_chunk_neighbors(n.environment,X,n.cell,n.p,n.inverse,n.ranges,n.version)
    w=form_numa_workers(current,groups;scatter_capacity)
    record_chunk_rebuild!(timings,:layout,start)
    w
end

read_only_chunk_neighbors(env,X,H,p,inverse,ranges,version)=
    ChunkNeighbours(env,X,H,p,inverse,ranges,version,nothing,true,false,0,ReentrantLock())

function site_snapshot(X,p,ps,n)
    # Caller holds the neighbor read registration across forward and snapshot.
    savedX=copy(X)
    e=n.environment
    env=FullEnvironment(copy(e.species),copy(e.offsets),copy(e.neighbours),copy(e.shifts),
                        copy(e.active),deepcopy(e.footprints),Vector{Int}[],e.width,e.cutoff,
                        e.version,Dict{Symbol,Float64}())
    neighbors=read_only_chunk_neighbors(env,savedX,copy(n.cell),copy(n.p),copy(n.inverse),copy(n.ranges),n.version)
    (savedX,site_snapshot_model(p),deepcopy(ps),neighbors)
end

site_capacity(X,n)=maximum((n.environment.offsets[end,i]-n.environment.offsets[1,i] for i in axes(X,2));init=0)

"""Owning numerical energy/forces/virial and original-order model feature values.
Recompute displacements from X and fixed directed images. Use `executor=:threaded`
to opt in to multiple `workers` (default: Julia's default thread count).
"""
function site_evaluate(X,p,ps,n::ChunkNeighbours;outputs=NI.SiteOutputs(),centers=nothing,
                       scatter_capacity=4096,batch_size=1,input_derivatives=NI.SiteInputs(),
                       executor=:chunks,workers=Threads.nthreads(:default),groups=1,timings=nothing)
    with_numerical_neighbors(X,n,executor,workers,batch_size) do slots
        site_evaluate_pass(X,p,ps,n,outputs,centers,scatter_capacity,batch_size,groups,slots,timings)
    end
end

function site_evaluate_pass(X,p,ps,n,outputs,centers,scatter_capacity,batch_size,groups,workers,timings)
    T=NI.site_numeric_type(p,promote_type(eltype(X),numeric_parameter_type(ps)))
    selected=falses(size(X,2)); selected[selected_centers(centers,size(X,2))].=true
    capacity=site_capacity(X,n)
    empty_features=if outputs.features
        template=NI.make_site_output(p,capacity,T,outputs)
        h=NI.output_features(template)
        foreach(x -> fill!(x,zero(eltype(x))),h)
        h
    end
    props=((outputs.energy ? (AC.Energy(),) : ())...,(outputs.gradients ? (AC.Forces(),AC.Virial()) : ())...)
    sites=outputs.features ? (features=typeof(empty_features),) : NamedTuple()
    sums=merge(outputs.energy ? (energy=T,) : NamedTuple(),outputs.gradients ? (virial=SMatrix{3,3,T,9},) : NamedTuple())
    function init()
        model=site_worker_model(p)
        (model,NI.make_scratch(model,capacity,T),
         [NI.make_site_output(model,capacity,T,outputs) for _ in 1:batch_size])
    end

    w=numerical_workgroups(X,n;groups,scatter_capacity,timings)
    try
        foreach_worker!(w,workers;scatter=outputs.gradients ? (forces=SVector{3,T},) : NamedTuple(),
                        sum_outputs=sums,per_site=sites,init_scratch=init,timings) do worker
            local_model,scratch,outs=get_scratch(worker)
            buffers=get_buffers(worker)
            write_output(site,out)=begin
                scatter_site_output!(buffers,site,out,props)
                outputs.features && (buffers.per_site.features[site_ordinal(site)]=deepcopy(NI.output_features(out)))
            end
            if batch_size==1
                for site in worker
                    if selected[NI.central_index(site)]
                        NI.evaluate_site!(outs[1],local_model,site,ps,scratch,outputs)
                        write_output(site,outs[1])
                    elseif outputs.features
                        buffers.per_site.features[site_ordinal(site)]=deepcopy(empty_features)
                    end
                end
            else
                pending=Vector{typeof(first(worker))}()
                function consume!()
                    NI.evaluate_sites!(outs,local_model,ChunkSiteBatch(pending),ps,scratch,outputs)
                    for (k,site) in enumerate(pending); write_output(site,outs[k]); end
                    empty!(pending)
                end
                for site in worker
                    if selected[NI.central_index(site)]
                        push!(pending,site)
                        length(pending)==batch_size && consume!()
                    elseif outputs.features
                        buffers.per_site.features[site_ordinal(site)]=deepcopy(empty_features)
                    end
                end
                isempty(pending) || consume!()
            end
        end
        r=get_results(w)
        f=get(() -> zeros(SVector{3,T},size(X,2)),r,:forces)
        (;energy=get(r,:energy,zero(T)),forces=reshape(collect(Iterators.flatten(f)),3,:),
          virial=get(r,:virial,zero(SMatrix{3,3,T,9})),features=get(r,:features,nothing))
    finally
        close(w)
    end
end

"""Numerical chunk VJP. Supply (energy,forces,virial,features) bars, using
`nothing` for absent fields. Select derivatives with `request`. Execution options
match `site_evaluate` and worker slots are reduced in ascending order.
"""
function site_pullback(X,p,ps,n,bars;outputs=NI.SiteOutputs(),centers=nothing,scatter_capacity=4096,
                       request=NI.SiteInputs(),batch_size=1,executor=:chunks,
                       workers=Threads.nthreads(:default),groups=1,timings=nothing)
    with_numerical_neighbors(X,n,executor,workers,batch_size) do slots
        site_pullback_pass(X,p,ps,n,bars,outputs,centers,scatter_capacity,request,groups,slots,timings)
    end
end

function site_pullback_pass(X,p,ps,n,bars,outputs,centers,scatter_capacity,request,groups,workers,timings)
    isnothing(bars.energy) || bars.energy isa Real || throw(ArgumentError("energy cotangent must be real"))
    isnothing(bars.forces) || size(bars.forces)==size(X) || throw(DimensionMismatch("force cotangent"))
    isnothing(bars.virial) || size(bars.virial)==(3,3) || throw(DimensionMismatch("virial cotangent"))
    isnothing(bars.features) || length(bars.features)==size(X,2) || throw(DimensionMismatch("feature atom cotangents"))
    selected=falses(size(X,2)); selected[selected_centers(centers,size(X,2))].=true
    virial=nonzero_bar(bars.virial)
    active=NI.SiteOutputs(nonzero_bar(bars.energy),nonzero_bar(bars.forces)||virial,nonzero_bar(bars.features))
    (!outputs.energy && active.energy || !outputs.gradients && active.gradients || !outputs.features && active.features) &&
        throw(ArgumentError("cotangent supplied for an unrequested output"))
    validate_site_derivatives(p,active,request)
    T=NI.site_numeric_type(p,promote_type(eltype(X),numeric_parameter_type(ps),cotangent_numeric_type(bars)))
    if !(active.energy || active.gradients || active.features) || isempty(X)
        zero_parameters=request.parameters ? NI.parameter_buffer(p,ps,T) : nothing
        request.parameters && NI.reset_parameter_buffer!(p,zero_parameters)
        return (;positions=request.displacements ? zeros(T,size(X)) : nothing,
                 parameters=request.parameters ? NI.parameter_value(p,zero_parameters) : nothing)
    end

    w=numerical_workgroups(X,n;groups,scatter_capacity,timings)
    try
        capacity=site_capacity(X,n)
        gradient_outputs=NI.SiteOutputs(false,true,false)
        function make_slot()
            model=site_worker_model(p)
            (model=model,scratch=make_reverse_scratch(model,capacity,T,ps,request),
             output=virial && request.displacements ? NI.make_site_output(model,capacity,T,gradient_outputs) : nothing,
             parameters=request.parameters ? NI.parameter_buffer(p,ps,T) : nothing,
             rb=zeros(SVector{3,T},capacity),gb=zeros(SVector{3,T},capacity))
        end
        slots=[make_slot() for _ in 1:min(workers,length(w.chunks))]
        for slot in slots
            request.parameters && NI.reset_parameter_buffer!(p,slot.parameters)
        end
        record_reverse_storage!(timings,slots)
        scatter=request.displacements ? (positions=SVector{3,T},) : NamedTuple()
        foreach_worker!(w,workers;scatter,slot_scratch=true,init_scratch=slot -> slots[slot],timings) do worker
            local local_model,scratch,out,pb,rb,gb
            local_model,scratch,out,pb,rb,gb=get_scratch(worker)
            for site in worker
                i=NI.central_index(site); selected[i] || continue
                fill!(rb,zero(eltype(rb))); fill!(gb,zero(eltype(gb)))
                if active.gradients
                    for k=1:NI.neighbour_count(site)
                        NI.active(site,k) || continue
                        j=site.site.environment.neighbours[edge_index(site.site,k)]
                        b=isnothing(bars.forces) ? zero(SVector{3,T}) :
                            SVector{3,T}(ntuple(a -> bars.forces[a,i]-bars.forces[a,j],3))
                        gb[k]=virial ? b-transpose(bars.virial)*NI.displacement(site,k) : b
                    end
                end
                localbars=NI.SiteCotangents(active.energy ? bars.energy : nothing,
                    active.gradients ? gb : nothing, active.features ? bars.features[i] : nothing)
                NI.site_vjp!(rb,pb,local_model,site,ps,localbars,scratch;request)
                if request.displacements
                    virial && NI.evaluate_site!(out,local_model,site,ps,scratch,gradient_outputs)
                    for k=1:NI.neighbour_count(site)
                        NI.active(site,k) || continue
                        g=rb[k]
                        virial && (g-=bars.virial*NI.output_gradient(out,k))
                        get_buffers(worker).scatter.positions[central_slot(site)]-=g
                        get_buffers(worker).scatter.positions[neighbor_slot(site,k)]+=g
                    end
                end
            end
        end
        r=get_results(w)
        dx=request.displacements ? reshape(collect(Iterators.flatten(r.positions)),3,:) : nothing
        start=chunk_clock(timings)
        dp=if request.parameters
            accumulator=first(slots).parameters
            for slot in Iterators.drop(slots,1)
                merge_parameter_buffers!(p,accumulator,slot.parameters)
            end
            NI.parameter_value(p,accumulator)
        end
        record_chunk_rebuild!(timings,:parameter_reduction,start)
        (;positions=dx,parameters=dp)
    finally
        close(w)
    end
end

# Reuse the first slot as the final accumulator. Avoid copying native array
# leaves during the reduction, while still supporting custom buffer types.
merge_parameter_buffers!(p,dst,src)=NI.add_parameter_buffer!(p,dst,NI.parameter_value(p,src))
function merge_native_parameter_buffers!(p,dst::NamedTuple,src::NamedTuple)
    for k in keys(dst)
        merge_native_parameter_buffers!(p,getproperty(dst,k),getproperty(src,k))
    end
end
merge_native_parameter_buffers!(p,dst::AbstractArray,src::AbstractArray)=NI.add_parameter_buffer!(p,dst,src)
merge_native_parameter_buffers!(p,dst::Base.RefValue,src::Base.RefValue)=NI.add_parameter_buffer!(p,dst,src[])

record_reverse_storage!(::Nothing,slots)=nothing
function record_reverse_storage!(t::ChunkTimings,slots)
    t.reverse_parameter_bytes=sum(slot -> isnothing(slot.parameters) ? 0 : Base.summarysize(slot.parameters),slots)
    t.reverse_scratch_bytes=sum(slot -> Base.summarysize((slot.scratch,slot.output,slot.rb,slot.gb)) +
                                         site_worker_model_bytes(slot.model),slots)
end
site_worker_model_bytes(p)=0

struct ChunkSiteBatch{V}
    sites::V
end
NI.site_count(b::ChunkSiteBatch)=length(b.sites)
NI.site_at(b::ChunkSiteBatch,k)=b.sites[k]
NI.output_at(v::AbstractVector,k)=v[k]
