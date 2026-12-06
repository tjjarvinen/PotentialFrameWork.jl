module FeatureEnergyTests
using PotentialFrameWork, AtomsBase, Test, LinearAlgebra, StaticArrays, SpheriCart, ChainRulesCore, ForwardDiff, Zygote, LuxCore
include("../examples/site_training_support.jl")
const A=PotentialFrameWork.ACE
const NL=PotentialFrameWork.NeighbourList
const NI=PotentialFrameWork.NeighbourInterface
const PP=PotentialFrameWork.PairPotentials
using .SiteTrainingSupport: SmoothInvariantHead
function direction_fd(f,x,v;h=2e-6)
    (f(x+h*v)-f(x-h*v))/(2h)
end
@testset "nonlinear feature energy products" begin
    l,fp,n=SiteTrainingSupport.setup()
    ps=(features=fp,head=(weights=[0.7,-0.3,0.4,0.6],bias=0.2,amplitude=0.8,quadratic=0.11))
    model=A.ACEFeatureEnergy(l,SmoothInvariantHead()); X=n.positions
    y=A.feature_energy_evaluate(X,model,ps,n;batch_size=3)
    E(x,p)=sum(model.head(Tuple(h[:,:,i] for h in A.ace_features(x,l,p.features,n.environment,n.cell)),p.head) for i in axes(x,2))
    @test y.energy≈E(X,ps)
    v=reshape(sin.(1:length(X)),size(X))
    @test -sum(y.forces.*v)≈direction_fd(x -> E(x,ps),X,v) rtol=2e-6 atol=1e-9
    bars=(energy=0.3,forces=reshape(cos.(1:length(X)),size(X)),virial=reshape(sin.(1:9),3,3),features=nothing)
    loss(x,p)=begin
        r=A.feature_energy_evaluate(x,model,p,n)
        bars.energy*r.energy+sum(bars.forces.*r.forces)+sum(bars.virial.*r.virial)
    end
    g=NL.site_pullback(X,A.FeatureEnergySiteModel(model),ps,n,bars)
    flat=PP.parameter_flatten(ps); gp=PP.parameter_flatten(g.parameters)
    # Check each parameter subtree independently, including every mixing block.
    offset=0
    leaves=(values(ps.features.mixing)...,ps.features.radial.scale,
            ps.features.custom_radial.rate,ps.features.custom_radial.amplitude,
            ps.head.weights,ps.head.bias,ps.head.amplitude,ps.head.quadratic)
    for leaf in leaves
        nleaf=leaf isa Number ? 1 : length(leaf)
        d=zeros(length(flat)); d[offset+1:offset+nleaf].=sin.(1:nleaf); offset+=nleaf
        for h in (1e-5,2e-6)
            @test dot(gp,d)≈direction_fd(t -> loss(X,PP.parameter_rebuild(ps,t)),flat,d;h) rtol=1e-5 atol=1e-9
        end
    end
    @test offset==length(flat)
    @test sum(g.positions.*v)≈direction_fd(x -> loss(x,ps),X,v) rtol=1e-5 atol=1e-9
    zg=Zygote.gradient((x,p) -> loss(x,p),X,ps)
    @test zg[1]≈g.positions atol=1e-10
    @test PP.parameter_flatten(zg[2])≈gp atol=1e-10
    h=A.ace_features(X,l,fp,n.environment,n.cell)
    @test all(norm(block)>1e-14 for block in h)
    hb=map(block -> reshape(cos.(1:length(block)),size(block)),h)
    jv=A.feature_jvp(X,l,fp,n.environment,n.cell,v)
    vg=A.feature_vjp(X,l,fp,n.environment,n.cell,hb)
    flatp=PP.parameter_flatten(fp)
    pd=PP.parameter_rebuild(fp,sin.(1:length(flatp)))
    jp=A.feature_jvp(X,l,fp,n.environment,n.cell,zero(X);parameter_direction=pd)
    @test sum(sum(a.*b) for (a,b) in zip(hb,jp))≈dot(PP.parameter_flatten(vg.parameters),PP.parameter_flatten(pd)) atol=1e-10
    @test_throws ArgumentError A.feature_jvp(X,l,fp,n.environment,n.cell,v;parameter_direction=(wrong=ones(length(flatp)),))
    @test sum(sum(a.*b) for (a,b) in zip(hb,jv))≈sum(vg.positions.*v) atol=1e-10
    for b in eachindex(h)
        @test jv[b]≈direction_fd(x -> A.ace_features(x,l,fp,n.environment,n.cell)[b],X,v) rtol=1e-6 atol=1e-9
    end
end

struct NestedRadial end
function (::NestedRadial)(values,derivatives,r,ps,c)
    A.SmoothExponential()(values,derivatives,r,(rate=ps.shape.rate,amplitude=[ps.gain]),c)
end
struct NestedValuesRadial end
(::NestedValuesRadial)(values,r,ps,c)=NestedRadial()(values,nothing,r,ps,c)
function composed_fixture(;periodic=false,values_only=false)
    l,fp,n=SiteTrainingSupport.setup(;periodic)
    old=l.radial[1]
    ch=values_only ? A.CallableRadial(NestedValuesRadial(),old.metadata;config=old.config,derivative=:ad) :
                    A.CallableRadial(NestedRadial(),old.metadata;config=old.config)
    l=A.ACEFeatureLayer(fill(ch,2,2),l.density,l.products,l.coupling;species=[:Si,:O],radial_spec=l.radial_spec,lmax=l.lmax,output_irreps=map(s -> (;L=s.L,parity=s.parity,channels=s.channels),l.irreps))
    fp=merge(fp,(custom_radial=(shape=(rate=[0.4],),gain=1.3),))
    ps=(features=fp,head=(weights=[0.7,-0.3,0.4,0.6],bias=0.2,amplitude=0.8,quadratic=0.11))
    A.ACEFeatureEnergy(l,SmoothInvariantHead()),ps,n
end
@testset "composed periodic lifetime mixed products and nested radials" begin
    for periodic in (false,true), values_only in (false,true)
        model,ps,n=composed_fixture(;periodic,values_only); X=n.positions
        b=(energy=0.1,forces=reshape(cos.(1:9),3,3),virial=reshape(sin.(1:9),3,3),features=nothing)
        opts=(centers=[3,1],batch_size=3,scatter_capacity=3)
        function loss(x,p)
            r=A.feature_energy_evaluate(x,model,p,n;opts...)
            b.energy*r.energy+sum(b.forces.*r.forces)+sum(b.virial.*r.virial)
        end
        g=NL.site_pullback(X,A.FeatureEnergySiteModel(model),ps,n,b;opts...)
        t=PP.parameter_flatten(ps); d=sin.(1:length(t)); v=reshape(cos.(1:9),3,3)
        @test dot(PP.parameter_flatten(g.parameters),d)≈direction_fd(q -> loss(X,PP.parameter_rebuild(ps,q)),t,d) rtol=2e-5 atol=2e-9
        @test sum(g.positions.*v)≈direction_fd(x -> loss(x,ps),X,v) rtol=2e-5 atol=2e-9
        onlyp=NL.site_pullback(X,A.FeatureEnergySiteModel(model),ps,n,b;opts...,request=NI.SiteInputs(false,true))
        @test PP.parameter_flatten(onlyp.parameters)≈PP.parameter_flatten(g.parameters)
        # Arbitrary direct feature bars combine additively with E/F/W bars.
        r=A.feature_energy_evaluate(X,model,ps,n;opts...,outputs=NI.SiteOutputs(true,true,true))
        hb=[map(x -> cos.(x),h) for h in r.features]
        allbars=merge(b,(features=hb,))
        both=NL.site_pullback(X,A.FeatureEnergySiteModel(model),ps,n,allbars;opts...,outputs=NI.SiteOutputs(true,true,true))
        direct=NL.site_pullback(X,A.FeatureSiteModel(model.layer),ps.features,n,(energy=nothing,forces=nothing,virial=nothing,features=hb);opts...,outputs=NI.SiteOutputs(false,false,true))
        @test both.positions≈g.positions+direct.positions
        @test PP.parameter_flatten(both.parameters.features)≈PP.parameter_flatten(g.parameters.features)+PP.parameter_flatten(direct.parameters)
        y,pb=rrule(A.feature_energy_evaluate,X,model,ps,n;opts...)
        saved=pb(b)
        X .+= 0.03; ps.features.custom_radial.shape.rate .+= 0.02
        n.environment.shifts .+= Ref(SVector(1,0,0))
        @test pb(b)[2]≈saved[2]
        @test pb(ZeroTangent())[2] isa AbstractZero
    end
end
@testset "composed symmetry and force-position rollout" begin
    model,ps,n=composed_fixture(); X=n.positions
    p=A.FeatureEnergySiteModel(model)
    B=reshape(sin.(1:9),3,3); C=reshape(cos.(1:9),3,3)
    bars(B)=(energy=nothing,forces=B,virial=nothing,features=nothing)
    gb=NL.site_pullback(X,p,ps,n,bars(B)); gc=NL.site_pullback(X,p,ps,n,bars(C))
    @test sum(C.*gb.positions)≈sum(B.*gc.positions) atol=1e-10
    # Rotate/invert both geometry and force cotangents. Open fixed cell is zero.
    Q=[cos(0.4) -sin(0.4) 0.;sin(0.4) cos(0.4) 0.;0. 0. 1.]
    y=A.feature_energy_evaluate(X,model,ps,n)
    for R in (Q,-Q)
        yr=A.feature_energy_evaluate(R*X,model,ps,n)
        @test yr.energy≈y.energy atol=1e-11
        @test yr.forces≈R*y.forces atol=1e-10
        gr=NL.site_pullback(R*X,p,ps,n,bars(R*B))
        @test gr.positions≈R*gb.positions atol=1e-10
        @test PP.parameter_flatten(gr.parameters)≈PP.parameter_flatten(gb.parameters) atol=1e-10
    end
    function rollout(x,p)
        first=A.feature_energy_evaluate(x,model,p,n)
        next=x+0.01first.forces
        second=A.feature_energy_evaluate(next,model,p,n)
        sum(abs2,second.forces)+0.1second.energy
    end
    gx,gp=Zygote.gradient(rollout,X,ps)
    @test sum(gx.*B)≈direction_fd(x -> rollout(x,ps),X,B) rtol=2e-5 atol=1e-9
    t=PP.parameter_flatten(ps); d=sin.(1:length(t))
    @test dot(PP.parameter_flatten(gp),d)≈direction_fd(q -> rollout(X,PP.parameter_rebuild(ps,q)),t,d) rtol=2e-5 atol=1e-9
end
@testset "composed zero density empty and isolated" begin
    model,ps,n=composed_fixture()
    ps.features.radial.scale .= 0.
    y=A.feature_energy_evaluate(n.positions,model,ps,n)
    @test iszero(y.forces)
    @test iszero(y.virial)
    b=(energy=1.,forces=ones(3,3),virial=ones(3,3),features=nothing)
    g=NL.site_pullback(n.positions,A.FeatureEnergySiteModel(model),ps,n,b)
    @test all(isfinite,PP.parameter_flatten(g.parameters))
    @test all(isfinite,g.positions)
    for count in (0,1)
        sys=SiteTrainingSupport.TrainingSystem(zeros(3,count),Matrix(8.0I,3,3),(false,false,false),fill(AtomsBase.ChemicalSpecies(:Si),count))
        empty_n=NL.prepare_neighbors(sys,3.2;channels=ones(Int,count),species_count=2,width=4)
        r=A.feature_energy_evaluate(empty_n.positions,model,ps,empty_n;batch_size=3)
        @test size(r.forces)==(3,count)
        @test iszero(r.forces)
        gg=Zygote.gradient(p -> A.feature_energy_evaluate(empty_n.positions,model,p,empty_n).energy,ps)[1]
        @test all(isfinite,PP.parameter_flatten(gg))
    end
end

# Track tasks in the differentiated head, after the forward has returned.
const reverse_tasks=Set{Task}()
const reverse_tasks_lock=ReentrantLock()
const observe_reverse=Ref(false)
const fail_reverse=Threads.Atomic{Bool}(false)
struct ObservedInvariantHead end
function (::ObservedInvariantHead)(h,ps)
    if observe_reverse[]
        lock(reverse_tasks_lock) do
            push!(reverse_tasks,current_task())
        end
        Threads.atomic_xchg!(fail_reverse,false) && error("injected ACE reverse failure")
    end
    SmoothInvariantHead()(h,ps)
end

tangent_tree(x)=x
tangent_tree(x::NamedTuple)=map(tangent_tree,x)
tangent_tree(x::Tangent)=tangent_tree(ChainRulesCore.backing(x))
flatten_tangent(x)=PP.parameter_flatten(tangent_tree(x))

@testset "threaded mixed irreps and independent rule snapshots" begin
    model,ps,_=composed_fixture(;periodic=true)
    model=A.ACEFeatureEnergy(model.layer,ObservedInvariantHead())
    # Distant clusters supply independent chunks; the last cluster crosses the
    # periodic boundary and the original atom order is deliberately scrambled.
    X=[9.4 0.1 15.0 1.4 10.6 14.6 0.9 9.0;
       0.5 0.4 0.9 0.8 1.2 0.4 1.4 0.2;
       0.3 0.7 0.3 0.2 0.8 0.6 0.9 1.2]
    H=Matrix(Diagonal([16.,8.,8.]))
    labels=ChemicalSpecies.([:Si,:O,:Si,:Si,:O,:O,:Si,:Si])
    system(x)=SiteTrainingSupport.TrainingSystem(x,H,(true,false,false),labels)
    n=NL.prepare_neighbors(system(X),model;width=4,coloring=false)
    @test n.p!=collect(axes(X,2))
    @test any(!iszero,n.environment.shifts)
    @test length(NL.form_numa_workers(n,1;scatter_capacity=5).chunks)>=2
    selected=[1,2,3,5,6,7,8]
    serial=(centers=copy(selected),batch_size=3,scatter_capacity=5)
    threaded=(;serial...,executor=:threaded,workers=2)
    bars=(energy=0.1,forces=reshape(cos.(1:24),3,8),virial=reshape(sin.(1:9),3,3),features=nothing)
    fp=ps.features; layer=model.layer
    h=A.ace_features_chunks(X,layer,fp,n;serial...)
    ht,feature_back=rrule(A.ace_features_chunks,X,layer,fp,n;threaded...)
    @test ht==h
    @test all(iszero, map(b -> b[:,:,4],ht))
    inverted=NL.prepare_neighbors(system(-X),model;width=4,coloring=false)
    hi=A.ace_features_chunks(-X,layer,fp,inverted;threaded...)
    for b in eachindex(hi)
        sign=layer.irreps[b].parity===:even ? 1 : -1
        @test hi[b]≈sign*ht[b] atol=1e-12
    end
    arbitrary=map(b -> reshape(sin.(1:length(b)),size(b)),h)
    _,feature_ref=rrule(A.ace_features_chunks,X,layer,fp,n;serial...)
    for cot in (arbitrary,(nothing,Thunk(() -> arbitrary[2]),ZeroTangent(),nothing))
        g=feature_back(cot); ref=feature_ref(cot)
        @test g[2]≈ref[2] atol=1e-10
        @test flatten_tangent(g[4])≈flatten_tangent(ref[4]) atol=1e-10
    end
    @test feature_back(Thunk(() -> ZeroTangent()))[2] isa AbstractZero
    allbars=feature_back(arbitrary)
    feature_loss(x,p)=sum(sum(a.*b) for (a,b) in zip(A.ace_features_chunks(x,layer,p,n;threaded...),arbitrary))
    xp=reshape(sin.(1:length(X)),size(X)); t=PP.parameter_flatten(fp); v=cos.(1:length(t))
    @test sum(allbars[2].*xp)≈direction_fd(x -> feature_loss(x,fp),X,xp) rtol=2e-5 atol=1e-9
    @test dot(flatten_tangent(allbars[4]),v)≈direction_fd(q -> feature_loss(X,PP.parameter_rebuild(fp,q)),t,v) rtol=2e-5 atol=1e-9

    y,back=rrule(A.feature_energy_evaluate,X,model,ps,n;threaded...)
    reference,reference_back=rrule(A.feature_energy_evaluate,X,model,ps,n;serial...)
    @test y==A.feature_energy_evaluate(X,model,ps,n;threaded...)
    @test y.energy≈reference.energy
    @test y.forces≈reference.forces
    @test y.virial≈reference.virial
    expected=reference_back(bars)
    observe_reverse[]=true
    first=try
        fail_reverse[]=true
        @test_throws ErrorException back(bars)
        empty!(reverse_tasks)
        back(bars)
    finally
        observe_reverse[]=false
    end
    @test length(reverse_tasks)==2
    @test first[2]≈expected[2] atol=1e-10
    @test flatten_tangent(first[4])≈flatten_tangent(expected[4]) atol=1e-10
    for workers in (1,3)
        _,other=rrule(A.feature_energy_evaluate,X,model,ps,n;merge(threaded,(;workers))...)
        g=other(bars)
        @test g[2]≈first[2] atol=1e-10
        @test flatten_tangent(g[4])≈flatten_tangent(first[4]) atol=1e-10
    end
    for cot in ((forces=bars.forces,),(virial=bars.virial,))
        g=back(cot); ref=reference_back(cot)
        @test g[2]≈ref[2] atol=1e-10
        @test flatten_tangent(g[4])≈flatten_tangent(ref[4]) atol=1e-10
    end
    loss(x,p)=begin
        r=A.feature_energy_evaluate(x,model,p,n;threaded...)
        bars.energy*r.energy+sum(bars.forces.*r.forces)+sum(bars.virial.*r.virial)
    end
    @test sum(first[2].*xp)≈direction_fd(x -> loss(x,ps),X,xp) rtol=2e-5 atol=2e-9
    theta=PP.parameter_flatten(ps); d=sin.(1:length(theta))
    @test dot(flatten_tangent(first[4]),d)≈direction_fd(q -> loss(X,PP.parameter_rebuild(ps,q)),theta,d) rtol=2e-5 atol=2e-9
    zg=Zygote.gradient(loss,X,ps)
    @test zg[1]≈first[2] atol=1e-10
    @test PP.parameter_flatten(zg[2])≈flatten_tangent(first[4]) atol=1e-10

    lux=PotentialFrameWork.lux_layer(model;parameters=ps)
    input=(;positions=X,neighbors=n,threaded...)
    r,_=LuxCore.apply(lux,input,ps,NamedTuple())
    @test r.energy≈y.energy && r.forces≈y.forces && r.virial≈y.virial
    lux_gradient=Zygote.gradient(ps) do parameters
        result,_=LuxCore.apply(lux,input,parameters,NamedTuple())
        bars.energy*result.energy+sum(bars.forces.*result.forces)+sum(bars.virial.*result.virial)
    end[1]
    @test PP.parameter_flatten(lux_gradient)≈flatten_tangent(first[4]) atol=1e-10

    group=NL.form_numa_workers(n,1)
    NL.refresh_positions!(group,X+1e-4*xp)
    ps.head.weights .*= 1.1
    _,back2=rrule(A.feature_energy_evaluate,n.positions,model,ps,n;threaded...)
    second=back2(bars)
    _,reference_back2=rrule(A.feature_energy_evaluate,n.positions,model,ps,n;serial...)
    serial_second=reference_back2(bars)
    @test first[2]!=second[2]
    @test second[2]≈serial_second[2] atol=1e-10
    @test flatten_tangent(second[4])≈flatten_tangent(serial_second[4]) atol=1e-10
    for _ in 1:32
        again=back2(bars)
        @test again[2]==second[2]
        @test flatten_tangent(again[4])==flatten_tangent(second[4])
    end
    moved=copy(X); moved[:,3].+=(-2.,1.,0.)
    NL.prepare_neighbors!(n,system(moved),layer.cutoff;channels=[1,2,1,1,2,2,1,1],species_count=2,coloring=false)
    serial.centers .= 4
    ps.features.custom_radial.shape.rate .+= 0.12
    ps.head.weights .*= 1.2
    reverse2=back2(bars)
    reverse1=back(bars)
    @test reverse2[2]==second[2]
    @test flatten_tangent(reverse2[4])≈flatten_tangent(second[4]) rtol=16eps(Float64) atol=16eps(Float64)
    @test reverse1[2]==first[2]
    @test flatten_tangent(reverse1[4])≈flatten_tangent(first[4]) rtol=16eps(Float64) atol=16eps(Float64)
    @test feature_back(arbitrary)[2]==allbars[2]
    @test y.forces≈reference.forces
    @test ht==h
end

end # module FeatureEnergyTests
