using PotentialFrameWork, Test, AtomsBase, Unitful, StaticArrays
using LinearAlgebra: I, det, dot, norm
import AtomsCalculators

const TestMACE = PotentialFrameWork.MACE

function two_hop_mace(::Type{T}=Float64; multispecies=false) where {T}
    M = TestMACE
    scalar = [M.Irrep(0, 1, 1)]
    vector = M.Irrep(1, -1, 1)
    angular = [only(scalar), vector]
    species = multispecies ? [1, 2] : [1]
    nz = length(species)
    one_channel = [ones(T,1,1)]
    two_channels = [ones(T,1,1), ones(T,1,1)]
    linear(w) = [M.DenseStage(reshape(T.(w), :, 1), zero(T))]
    function order(coefficients)
        [M.ContractionOrder(reshape(T.(coefficients), 1, :, 1), ones(T,1,1,nz))]
    end
    # 0e × 1o -> 1o and degree-one local projection from the vector density.
    C1 = zeros(T,3,1,3)
    for k in 1:3
        C1[k,1,k] = 1.0
    end
    # The vector degree-one projection is an identity across its components.
    U1 = zeros(T,3,4,1)
    for k in 1:3
        U1[k,k+1,1] = 1.0
    end
    first = M.MACELayer(
        M.Interaction(scalar, scalar, angular, angular, angular, one_channel,
                      [M.TPPath(1,2,2,1,C1)], linear([1.0]), two_channels, 1.0, nothing),
        M.LocalUpdate(angular, angular,
                      [order([1.0,0.0,0.0,0.0]), [M.ContractionOrder(U1, ones(T,1,1,nz))]],
                      two_channels, nothing),
    )
    # 1o × 1o -> 0e is a dot product. The scalar sender block is unused.
    C2 = zeros(T,1,3,3)
    for k in 1:3
        C2[1,k,k] = 1 / sqrt(T(3))
    end
    second = M.MACELayer(
        M.Interaction(angular, angular, angular, scalar, scalar, two_channels,
                      [M.TPPath(2,2,1,1,C2)], linear([1.0]), one_channel, 1.0, nothing),
        M.LocalUpdate(scalar, scalar, [order([1.0])], one_channel, nothing),
    )
    basis = M.RadialBasis(T(1.65), T[1], one(T), 5, true)
    embedding = multispecies ? T[1 1.2] : ones(T,1,1)
    atomic = multispecies ? T[-1, -2] : T[0]
    M.MACECalculator(M.MACEModel(species, basis, (first,second), embedding,
                                 (linear([0.0]), linear([1.0])), atomic, one(T), zero(T)))
end

@testset "MACE periodic workspace and mixed boundaries" begin
    M = TestMACE
    AC = AtomsCalculators
    NL = PotentialFrameWork.NeighbourList
    calc = two_hop_mace()
    ws = M.MACEWorkspace()
    X = [0.1 1.24; 0.1 0.3; 0.0 0.1]
    H = [1.45 0 0; 0 4 0; 0 0 4]
    system(P, cell, pbc) = AtomsBase.atomic_system(
        [:H => SVector{3}(p)*u"Å" for p in eachcol(P)],
        ntuple(i -> SVector{3}(cell[:,i])*u"Å", 3), pbc)
    sys = system(X, H, (true, false, false))
    open_sys = system(X, H, (false, false, false))
    AC.Testing.test_energy_forces_virial(sys, calc)
    @test_throws ArgumentError AC.potential_energy(sys, calc; workspace=ws, reuse_topology=true)
    open_result = AC.energy_forces_virial(open_sys, calc; workspace=ws)
    @test_throws ArgumentError AC.potential_energy(sys, calc; workspace=ws, reuse_topology=true)
    result = AC.energy_forces_virial(sys, calc; workspace=ws)
    @test result.energy != open_result.energy
    @test result == AC.calculate((AC.Energy(), AC.Forces(), AC.Virial()), sys, calc)
    @test result == (; energy=AC.potential_energy(sys, calc; workspace=ws),
                     forces=AC.forces(sys, calc; workspace=ws),
                     virial=AC.virial(sys, calc; workspace=ws))
    env = ws.workgroups.neighbours.environment
    @test all(s -> s[2] == s[3] == 0, env.shifts[env.active])
    for i in 1:2
        indices = env.offsets[1,i]:env.offsets[end,i]-1
        self_images = [env.shifts[k] for k in indices if env.active[k] && env.neighbours[k] == i]
        @test sort(self_images) == [SVector(-1,0,0), SVector(1,0,0)]
        @test count(k -> env.active[k] && env.neighbours[k] != i, indices) == 2
    end
    @test norm(ustrip.(u"eV/Å", sum(result.forces))) < 1e-14
    energy(P) = ustrip(u"eV", AC.potential_energy(system(P, H, (true, false, false)), calc;
                                                 workspace=ws, reuse_topology=false))
    for i in CartesianIndices(X)
        plus, minus = copy(X), copy(X)
        plus[i] += 1e-6
        minus[i] -= 1e-6
        @test ustrip(u"eV/Å", result.forces[i[2]][i[1]]) ≈
              -(energy(plus) - energy(minus)) / 2e-6 atol=2e-9 rtol=0
    end
    snapshot = copy(result.forces)
    @test_throws ArgumentError AC.forces(sys, calc; workspace=ws, reuse_topology=true)
    @test_throws ArgumentError AC.virial(open_sys, calc; workspace=ws, reuse_topology=true)
    changed = system(1.05X, 1.1H, (true, false, true))
    rebuilt = AC.energy_forces_virial(changed, calc; workspace=ws, reuse_topology=false)
    @test rebuilt == AC.energy_forces_virial(changed, calc)
    @test rebuilt.energy != result.energy
    @test result.forces == snapshot
    @test AC.energy_forces_virial(open_sys, calc; workspace=ws) == open_result
    @test AC.energy_forces_virial(open_sys, calc; workspace=ws, reuse_topology=true) == open_result
end

@testset "MACE two-hop vector propagation" begin
    M = TestMACE
    calc = two_hop_mace()
    X = [0.0 1.0 2.15; 0.0 0.25 0.50; 0.0 -0.1 0.1]
    system(P) = AtomsBase.isolated_system([:H => SVector{3}(p)*u"Å" for p in eachcol(P)])
    edges(out) = Set((edge.sender, edge.receiver) for site in out.traces[1] for edge in site.edges)
    vectors(out) = reduce(hcat, [vec(f[2]) for f in out.features[1]])
    scalars(out) = [only(only(f)) for f in out.features[2]]
    ws = M.MACEWorkspace()
    sys = system(X)
    a = M.mace_diagnostics(sys, calc; workspace=ws)
    @test edges(a) == Set([(1,2),(2,1),(2,3),(3,2)])
    @test norm(X[:,1]-X[:,3]) > calc.model.basis.cutoff
    @test minimum(norm(v) for v in eachcol(vectors(a))) > 0.1

    # Independent reference for the receiving atom on the left end.
    radial(d) = let r=norm(d), q=r/1.65
        sin(r)/r * (1 - 21q^5 + 35q^6 - 15q^7)
    end
    d12 = X[:,2] - X[:,1]
    d32 = X[:,2] - X[:,3]
    middle = sqrt(3.0) * (radial(d12)*d12/norm(d12) + radial(d32)*d32/norm(d32))
    @test vectors(a)[:,2] ≈ middle atol=1e-14 rtol=1e-14
    @test scalars(a)[1] ≈ dot(middle, -d12/norm(d12))*radial(d12) atol=1e-14 rtol=1e-14

    R = [1.0 2 2; 2 1 -2; -2 2 -1] / 3
    @test det(R) ≈ 1
    rotated = M.mace_diagnostics(system(R*X), calc)
    @test edges(rotated) == edges(a)
    @test vectors(rotated) ≈ R * vectors(a) atol=2e-14 rtol=2e-14
    @test scalars(rotated) ≈ scalars(a) atol=2e-14 rtol=2e-14
    @test rotated.energy ≈ a.energy atol=2e-14 rtol=2e-14

    moved = copy(X)
    moved[:,3] .+= [0.09, -0.16, 0.22]
    b = M.mace_diagnostics(system(moved), calc; workspace=ws, reuse_topology=true)
    fresh = M.mace_diagnostics(system(moved), calc)
    @test edges(b) == edges(a) == edges(fresh)
    @test vectors(a)[:,1] == vectors(b)[:,1]
    @test abs(scalars(b)[1] - scalars(a)[1]) > 1e-3
    @test b.features == fresh.features
    @test b.energy == fresh.energy
    @test AtomsCalculators.potential_energy(sys, calc) == a.energy * u"eV"
    @test_throws ArgumentError M.mace_diagnostics(sys, calc; reuse_topology=true)

    AC = AtomsCalculators
    AC.Testing.test_energy_forces_virial(sys, calc)
    props = (AC.Energy(), AC.Forces(), AC.Virial())
    combined = AC.energy_forces_virial(sys, calc; workspace=ws)
    @test combined == AC.calculate(props, sys, calc)
    @test combined == (; energy=AC.potential_energy(sys, calc),
        forces=AC.forces(sys, calc), virial=AC.virial(sys, calc))
    @test AC.calculate((AC.Virial(), AC.Forces()), sys, calc) ==
        (; forces=combined.forces, virial=combined.virial)
    @test AC.calculate(AC.Energy(), sys, calc) == (; energy=combined.energy)
    @test AC.calculate(props, sys, calc, nothing, :sentinel) == merge(combined, (; state=:sentinel))
    @test_throws ArgumentError AC.calculate(props, sys, calc; parameters=(scale=2.0,))

    force_matrix(result) = ustrip.(u"eV/Å", reduce(hcat, result.forces))
    F = force_matrix(combined)
    W = ustrip.(u"eV", combined.virial)
    @test norm(sum(eachcol(F))) < 2e-14
    rotated_combined = AC.energy_forces_virial(system(R*X), calc)
    @test force_matrix(rotated_combined) ≈ R * F atol=2e-14 rtol=2e-14
    @test ustrip.(u"eV", rotated_combined.virial) ≈ R * W * R' atol=2e-14 rtol=2e-14
    permutation = [3, 1, 2]
    permuted = AC.energy_forces_virial(system(X[:,permutation]), calc)
    @test force_matrix(permuted) ≈ F[:,permutation] atol=2e-14 rtol=2e-14

    # The fixture has linear radial networks, so either envelope placement
    # gives identical energy and geometry derivatives.
    model = calc.model
    basis = model.basis
    after_basis = M.RadialBasis(basis.cutoff, basis.frequencies, basis.prefactor, basis.cutoff_power, false)
    after = M.MACECalculator(M.MACEModel(model.species, after_basis, model.layers, model.embedding,
        model.readouts, model.atomic_energies, model.scale, model.shift))
    after_result = AC.energy_forces_virial(sys, after)
    @test after_result.energy == combined.energy
    @test force_matrix(after_result) ≈ F atol=2e-14 rtol=2e-14
    @test ustrip.(u"eV", after_result.virial) ≈ W atol=2e-14 rtol=2e-14

    snapshot = copy(combined.forces)
    reused = AC.energy_forces_virial(system(moved), calc; workspace=ws, reuse_topology=true)
    @test reused == AC.energy_forces_virial(system(moved), calc)
    @test combined.forces == snapshot
    @test AC.potential_energy(sys, calc; workspace=ws) == combined.energy
    @test AC.virial(sys, calc; workspace=ws, reuse_topology=true) == combined.virial
    @test AC.forces(sys, calc; workspace=ws, reuse_topology=true) == snapshot

    left = M.with_mace_workspace(sys, calc; workspace=ws, reuse_topology=true) do model, workgroups, _
        M.forward_layers!(model, workgroups, false)
        M.reverse_mace!(model, workgroups; strain=false, seeds=(0.0, [1.0, 0.0, 0.0])).forces
    end
    @test norm(left[3]) > 1e-3
    energy(P) = ustrip(u"eV", AC.potential_energy(system(P), calc))
    normal = [1.0 0 0; 0 0 0; 0 0 0]
    shear = [0.0 0 0; 0 0 1; 0 1 0]
    for (h, tol) in ((1e-4, 2e-7), (1e-5, 2e-9), (1e-6, 2e-9))
        for i in CartesianIndices(X)
            plus, minus = copy(X), copy(X)
            plus[i] += h
            minus[i] -= h
            @test F[i] ≈ -(energy(plus) - energy(minus))/(2h) atol=tol rtol=0
            if i[2] == 3
                p = M.mace_diagnostics(system(plus), calc)
                m = M.mace_diagnostics(system(minus), calc)
                @test edges(p) == edges(a) == edges(m)
                @test -left[3][i[1]] ≈ (p.readouts[2][1]-m.readouts[2][1])/(2h) atol=tol rtol=0
            end
        end
        for A in (normal, shear)
            @test sum(W .* A) ≈ -(energy((I+h*A)*X) - energy((I-h*A)*X))/(2h) atol=tol rtol=0
        end
    end

    # A cubic contraction can contain a repeated factor and a zero factor.
    term = M.ContractionTerm(1, (1, 1, 2), 1, 3.0)
    db = zeros(2, 1)
    M.contract_term_pullback!(db, term, reshape([2.0, 0.0], 2, 1), ones(1,1,1), 1, 1, 1.0)
    @test vec(db) == [0.0, 12.0]
    fill!(db, 0)
    M.contract_term_pullback!(db, term, reshape([2.0, 5.0], 2, 1), ones(1,1,1), 1, 1, 1.0)
    @test vec(db) == [60.0, 12.0]

    # A numerical fixture carries explicit dimensions and axis labels.
    mktempdir() do directory
        filename = joinpath(directory, "bad.bin")
        write(filename, zeros(UInt8, 8))
        manifest = Dict{String,Any}("arrays" => Dict("bad" => Dict(
            "file" => "bad.bin", "dtype" => "<f8", "shape" => [1], "axes" => ["a"])))
        fixture = M.MACEFixture(directory, manifest)
        @test M.read_array(fixture, "bad", Float64, ("a",), (1,)) == [0.]
        @test_throws ArgumentError M.read_array(fixture, "bad", Float64, ("b",))
        @test_throws ArgumentError M.read_array(fixture, "bad", Float64, ("a",), (2,))
        @test_throws ArgumentError M.read_array(fixture, "bad", Int64, ("a",))
        @test_throws ArgumentError M.read_array(fixture, "missing", Float64, ("a",))
    end
end

@testset "MACE HDF5 file validation" begin
    M = TestMACE
    H = M.HDF5
    @test_throws ArgumentError M.foundation_model("unknown-checkpoint")
    mktempdir() do directory
        path = joinpath(directory, "fixture.h5")
        expected = [Float64(100i+10j+k) for i in 1:2, j in 1:3, k in 1:4]
        H.h5open(path, "w") do file
            attrs = H.attributes(file)
            attrs["model_id"] = "test-model"
            attrs["schema"] = "pfw-mace"
            attrs["schema_version"] = Int64(2)
            file["tensor"] = permutedims(expected, (3,2,1))
            H.attributes(file["tensor"])["axes"] = "i,j,k"
        end
        @test_throws ArgumentError M.load_model(path)
        H.h5open(path, "r") do file
            fixture = M.ModelFile(file, "test-model")
            @test M.model_array(fixture, "tensor", Float64, ("i","j","k"), (2,3,4)) == expected
            @test_throws ArgumentError M.model_array(fixture, "tensor", Int64, ("i","j","k"))
            @test_throws ArgumentError M.model_array(fixture, "tensor", Float64, ("k","j","i"))
            @test_throws ArgumentError M.model_array(fixture, "tensor", Float64, ("i","j","k"), (4,3,2))
            @test_throws ArgumentError M.model_array(fixture, "missing", Float64, ("i","j","k"))
        end
    end
end

@testset "MACE FP64 workspace optimizations and radial splines" begin
    M, AC = TestMACE, AtomsCalculators
    calc = two_hop_mace()
    ws = M.MACEWorkspace()
    H = [1.45 0 0; 0 4 0; 0 0 4]
    X = [0.1 1.24; 0.1 0.3; 0.0 0.1]
    make_system(P, cell=H, pbc=(true, false, false)) = AtomsBase.atomic_system(
        [:H => SVector{3}(p)*u"Å" for p in eachcol(P)],
        ntuple(i -> SVector{3}(cell[:,i])*u"Å", 3), pbc)
    sys = make_system(X)
    exact = AC.energy_forces_virial(sys, calc)
    for (silu, projections) in ((false, (false, false)), (true, (true, false)), (true, (false, true)))
        workspace = M.MACEWorkspace(; reuse_silu=silu, reuse_projections=projections)
        @test AC.energy_forces_virial(sys, calc; workspace) == exact
    end
    for (layers, budget, bytes) in (((1,2), 80, 80), ((2,1), 79, 16), ((1,2), 79, 64),
                                    ((1,), 100, 64), ((2,), 100, 16), ((1,2), 0, 0))
        @test AC.energy_forces_virial(sys, calc; workspace=ws, density_layers=layers, density_budget=budget) == exact
        @test M.density_cache_bytes(ws) == bytes
    end
    AC.energy_forces_virial(sys, calc; workspace=ws, density_layers=(1,2), density_budget=80)
    bigger = make_system(hcat(X, [0.3,1.1,0.2]))
    @test AC.energy_forces_virial(bigger, calc; workspace=ws, density_layers=(1,2), density_budget=80) ==
          AC.energy_forces_virial(bigger, calc)
    @test M.density_cache_bytes(ws) == 24
    @test AC.potential_energy(sys, calc; workspace=ws, density_layers=(1,2)) == exact.energy
    @test M.density_cache_bytes(ws) == 0

    changed = two_hop_mace()
    @test AC.energy_forces_virial(sys, changed; workspace=ws) == exact
    changed.model.layers[1].interaction.lift[1][1] *= 2
    changed.model.layers[2].interaction.lift[2][1] *= 3
    expected_changed = AC.energy_forces_virial(sys, changed)
    @test expected_changed != exact
    @test AC.energy_forces_virial(sys, changed; workspace=ws) == expected_changed

    kwargs = (; species=[1], distance_domain=(0.2, 1.65), validation_systems=[sys])
    spline = M.spline_calculator(calc; kwargs...)
    @test_throws ArgumentError convert_precision(Float32, spline)
    @test_throws ArgumentError M.spline_calculator(Float32, spline; kwargs...)
    report = M.spline_report(spline)
    @test report.tables_per_layer == 1
    @test max(report.value_errors...) <= report.radial_atol
    @test max(report.derivative_errors...) <= report.derivative_atol
    result = AC.energy_forces_virial(sys, spline; workspace=ws, density_layers=(1,2))
    @test AC.energy_forces_virial(sys, spline) == result
    @test AC.potential_energy(sys, spline) == result.energy
    @test AC.forces(sys, spline) == result.forces
    @test AC.virial(sys, spline) == result.virial
    @test result.energy ≈ exact.energy atol=2e-8u"eV" rtol=0
    @test maximum(abs, Iterators.flatten(result.forces - exact.forces)) <= 3e-9u"eV/Å"
    @test maximum(abs, result.virial - exact.virial) <= 3e-9u"eV"
    @test M.mace_diagnostics(sys, spline).energy * u"eV" == exact.energy
    h = 2e-6
    direction = [0.4 -0.3; -0.2 0.1; 0.0 0.1]
    strain = [0.6 -0.2 0.1; 0.3 -0.1 0; 0 0.2 -0.2]
    energy(P, cell=H) = AC.potential_energy(make_system(P, cell), spline; workspace=ws)
    force = reduce(hcat, result.forces)
    @test (energy(X+h*direction) - energy(X-h*direction))/(2h) ≈
          -sum(direction .* force)*u"Å" atol=3e-8u"eV" rtol=0
    @test (energy((I+h*strain)*X, (I+h*strain)*H) - energy((I-h*strain)*X, (I-h*strain)*H))/(2h) ≈
          -sum(strain .* result.virial) atol=3e-8u"eV" rtol=0

    dimer(r) = make_system([0.0 r; 0 0; 0 0], H, (false,false,false))
    @test isfinite(AC.potential_energy(dimer(0.2), spline))
    @test isfinite(AC.potential_energy(dimer(prevfloat(1.65)), spline))
    @test isfinite(AC.potential_energy(dimer(1.65), spline)) # inactive at the cutoff
    @test_throws DomainError AC.potential_energy(dimer(0.199), spline; workspace=ws)
    @test AC.potential_energy(sys, spline; workspace=ws) == result.energy
    bounded = M.spline_calculator(calc; species=[1], distance_domain=(0.5, 1.5),
                                  validation_systems=[dimer(1.0)])
    @test isfinite(AC.potential_energy(dimer(1.5), bounded))
    @test_throws DomainError AC.forces(dimer(1.501), bounded)
    @test_throws ArgumentError M.spline_calculator(calc; kwargs..., max_bytes=1)
    @test_throws ArgumentError M.spline_calculator(calc; kwargs..., initial_intervals=2, max_intervals=2,
                                                   radial_atol=0.0, derivative_atol=0.0)
    @test AC.energy_forces_virial(sys, calc) == exact
    # Spline conversion owns a frozen copy of the exact parameters.
    inspection = spline.model
    inspection.layers[2].interaction.radial[1].weights[1] *= 2
    @test AC.energy_forces_virial(sys, spline) == result
    calc.model.layers[2].interaction.radial[1].weights[1] *= 2
    @test AC.energy_forces_virial(sys, spline) == result
    @test AC.energy_forces_virial(sys, calc) != exact
end

@testset "MACE model precision and shared workspace" begin
    M, AC = TestMACE, AtomsCalculators
    source = two_hop_mace(; multispecies=true)
    model = convert_precision(Float32, source.model)
    calc = M.MACECalculator(model)
    native = two_hop_mace(Float32; multispecies=true)
    @test convert_precision(Float32, source).model.embedding == model.embedding
    @test_throws ArgumentError convert_precision(BigFloat, source)
    @test_throws ArgumentError convert_precision(Float16, model)
    @test M.model_precision(convert_precision(Float64, model)) === Float64
    @test model.species == source.model.species && model.species !== source.model.species
    @test eltype(model.atomic_energies) === Float32
    @test model.basis.cutoff isa Float32 && eltype(model.basis.frequencies) === Float32
    @test model.scale isa Float32 && model.shift isa Float32
    @test eltype(model.embedding) === Float32
    for (layer, readout) in zip(model.layers, model.readouts)
        i, u = layer.interaction, layer.update
        @test i.average_neighbors isa Float32
        @test first(first(i.paths).terms).coefficient isa Float32
        @test all(w -> eltype(w) === Float32, vcat(i.lift, i.post, u.mix))
        @test all(s -> s.silu_scale isa Float32 && eltype(s.weights) === Float32, vcat(i.radial, readout))
        @test all(o -> eltype(o.weights) === Float32 && first(o.terms).coefficient isa Float32,
                  Iterators.flatten(u.orders))
        reverse = M.LayerPullbackScratch(layer, model.basis, readout)
        @test all(x -> eltype(x) === Float32, (reverse.forward.radial, reverse.forward.harmonic,
            reverse.forward.density, reverse.density_bar, reverse.harmonic_bar, reverse.radial.bars[1]))
        @test reverse.forward.denominator isa Float32
    end

    H = [1.45 0 0; 0 4 0; 0 0 4]
    X = [0.1 1.24; 0.1 0.3; 0.0 0.1]
    make_system(P, cell=H) = AtomsBase.atomic_system(
        [z => SVector{3}(p)*u"Å" for (z,p) in zip((:H,:He), eachcol(P))],
        ntuple(i -> SVector{3}(cell[:,i])*u"Å", 3), (true, false, false))
    sys = make_system(X)
    @test ustrip(u"Å", AtomsBase.position(sys, 1)[1]) isa Float64
    ws = M.MACEWorkspace()
    ref = AC.energy_forces_virial(sys, source; workspace=ws, density_layers=(1,2))
    result = AC.energy_forces_virial(sys, calc; workspace=ws, density_layers=(1,2))
    cache = ws.densities[1]
    @test cache isa M.SiteDensityCache{Float32}
    @test ws.species_projections isa Vector{M.Features{Float32}}
    @test ws.atom_projections isa Vector{M.Features{Float32}}
    @test M.density_cache_bytes(ws) == 40
    @test AC.energy_forces_virial(sys, native) == result
    @test AC.energy_forces_virial(sys, calc; workspace=ws, density_layers=(1,2)) == result
    @test ws.densities[1] === cache
    @test ustrip(u"eV", result.energy) isa Float32
    @test ustrip(u"eV/Å", first(result.forces)[1]) isa Float32
    @test ustrip(u"eV", result.virial[1]) isa Float32
    @test AC.zero_energy(sys, calc) === 0f0u"eV"
    @test AC.promote_force_type(sys, calc) === eltype(result.forces)
    @test result.energy ≈ ref.energy atol=4e-6u"eV" rtol=0
    @test maximum(abs, Iterators.flatten(result.forces - ref.forces)) <= 4e-6u"eV/Å"
    @test maximum(abs, result.virial - ref.virial) <= 4e-6u"eV"
    @test AC.potential_energy(sys, calc; workspace=ws) === result.energy
    @test AC.forces(sys, calc; workspace=ws) == result.forces
    @test AC.virial(sys, calc; workspace=ws) == result.virial

    diagnostics = M.mace_diagnostics(sys, calc; workspace=ws)
    edge = first(first(diagnostics.traces[1]).edges)
    @test eltype(edge.displacement) === Float32
    @test all(x -> eltype(x) === Float32, (edge.harmonics, edge.radial, edge.radial_weights,
        first(diagnostics.traces[1]).density, first(first(diagnostics.features[1]))))
    channels = M.species_channels(sys, model)
    graph = ws.workgroups
    @test M.evaluate_mace(model, graph, channels, false; workspace=ws)*u"eV" === result.energy
    prepared = M.reverse_mace!(model, graph; workspace=ws, forward_ready=true)
    @test prepared.forces .* u"eV/Å" == result.forces
    @test prepared.virial * u"eV" == result.virial

    rebuilt = make_system(1.03X, 1.06H)
    @test AC.energy_forces_virial(rebuilt, calc; workspace=ws) == AC.energy_forces_virial(rebuilt, calc)
    @test AC.energy_forces_virial(sys, source; workspace=ws, density_layers=(1,2)) == ref
    @test ws.densities[1] isa M.SiteDensityCache{Float64}
    @test AC.energy_forces_virial(sys, calc; workspace=ws) == result
    model.embedding[1] *= 2
    @test AC.energy_forces_virial(sys, source) == ref
    @test AC.energy_forces_virial(sys, calc; workspace=ws) != result
end

@testset "MACE spline source and runtime precision" begin
    M, AC = TestMACE, AtomsCalculators
    source = two_hop_mace(; multispecies=true)
    direct32 = M.convert_precision(Float32, source)
    domain = (0.201, Float64(direct32.model.basis.cutoff))
    cell = (SVector(4.0,0,0), SVector(0,4.0,0), SVector(0,0,4.0)) .* u"Å"
    dimer(r, species=:H) = AtomsBase.atomic_system(
        [:H => SVector(0.0,0,0)*u"Å", species => SVector(r,0,0)*u"Å"],
        cell, (false,false,false))
    sys = dimer(0.82)
    expected = AC.energy_forces_virial(sys, source)
    expected32 = AC.energy_forces_virial(sys, direct32)
    tolerances = (energy=(5e-6,0.0), interaction=(5e-6,0.0), force=(2e-5,0.0), virial=(2e-5,0.0))
    opts = (; species=[1], distance_domain=domain, validation_systems=[sys],
            structure_tolerances=tolerances, radial_atol=2e-6, derivative_atol=8e-5,
            initial_intervals=512, max_refinements=0)
    from64 = M.spline_calculator(Float32, source; opts...)
    # The direct FP32 cutoff polynomial has rounded samples and analytic
    # slopes. Their mismatch over a narrow interval limits the fit.
    fp32_source_opts = (; opts..., radial_atol=4e-6, derivative_atol=1.2e-3,
                         structure_tolerances=(; tolerances..., force=(2e-4,0.0), virial=(2e-4,0.0)))
    from32 = M.spline_calculator(direct32; fp32_source_opts...)
    wide = M.spline_calculator(Float64, direct32; fp32_source_opts...)
    @test_throws ArgumentError M.spline_calculator(Float16, source; opts...)
    @test_throws ArgumentError M.spline_calculator(Float32, source; opts...,
                                                  max_bytes=M.spline_report(from64).table_bytes-1)
    @test_throws ArgumentError M.spline_calculator(Float32, source; opts..., initial_intervals=2, max_intervals=2,
                                                   radial_atol=0.0, derivative_atol=0.0)
    @test_throws ArgumentError M.spline_calculator(Float32, source; opts...,
                                                  distance_domain=(1.0, 1.0+1e-8))
    ws = M.MACEWorkspace()
    for (calc, exact, ref, T) in ((from64, source, expected, Float32),
                                  (from32, direct32, expected32, Float32),
                                  (wide, direct32, expected32, Float64))
        report = M.spline_report(calc)
        S = M.model_precision(exact.model)
        @test report.source_precision === S
        @test report.runtime_precision === M.model_precision(calc.model) === T
        @test report.distance_domain == domain
        @test report.table_bytes == sizeof(calc.radial_mode.layers[1].pair_index) +
            sizeof(calc.radial_mode.covered.chunks) +
            sum(sizeof(t.coefficients) + sizeof(t.knots) + sizeof(t.inverse_steps)
                for layer in calc.radial_mode.layers for t in layer.tables)
        limits = S === Float64 ? opts : fp32_source_opts
        @test maximum(report.value_errors) <= limits.radial_atol
        @test maximum(report.derivative_errors) <= limits.derivative_atol
        actual = AC.energy_forces_virial(sys, calc; workspace=ws)
        @test actual.energy === AC.potential_energy(sys, calc; workspace=ws)
        @test actual.forces == AC.forces(sys, calc; workspace=ws)
        @test actual.virial == AC.virial(sys, calc; workspace=ws)
        @test ustrip(u"eV", actual.energy) isa T
        @test ustrip(u"eV/Å", first(actual.forces)[1]) isa T
        @test ustrip(u"eV", actual.virial[1]) isa T
        @test abs(actual.energy-ref.energy) < 5e-6u"eV"
        @test maximum(abs, Iterators.flatten(actual.forces-ref.forces)) < first(report.structure_tolerances.force)*u"eV/Å"
        @test maximum(abs, actual.virial-ref.virial) < first(report.structure_tolerances.virial)*u"eV"
        for (layer, mode) in zip(exact.model.layers, calc.radial_mode.layers)
            table = only(mode.tables)
            @test eltype(table.coefficients) === eltype(table.knots) === eltype(table.inverse_steps) === T
            basis = exact.model.basis
            interaction = layer.interaction
            scratch = M.InteractionScratch(interaction, basis)
            tangents = [similar(scratch.radial), map(similar, scratch.mlp)...]
            factors = M.activation_factors(interaction.radial)
            out = Vector{T}(undef, size(table.coefficients,2))
            knot = table.knots[100]
            for r in (domain[1], 0.823, prevfloat(knot), knot, nextfloat(knot), prevfloat(domain[2]), domain[2])
                _, _, y, dy = M.radial_value_slope!(scratch, tangents, factors, interaction, basis, S(r), 1, 1)
                k, t, invstep = M.interval(table, T(r))
                @test t isa T && invstep isa T
                M.spline_value!(out, table, T(r))
                r == knot && @test out == T.(y)
                @test maximum(abs, Float64.(out)-Float64.(y)) <= report.radial_atol
                slopes = [M.spline_slope(table.coefficients, i, k, t)*invstep for i in eachindex(out)]
                @test maximum(abs, Float64.(slopes)-Float64.(dy)) <= report.derivative_atol
            end
        end
        @test isfinite(AC.potential_energy(dimer(domain[1]), calc))
        @test isfinite(AC.potential_energy(dimer(prevfloat(domain[2])), calc))
        @test_throws DomainError AC.potential_energy(dimer(0.2), calc)
        @test_throws ArgumentError AC.forces(dimer(0.82, :He), calc)
    end
    for (l64, l32) in zip(from64.radial_mode.layers, from32.radial_mode.layers)
        a, b = only(l64.tables), only(l32.tables)
        @test a.knots == b.knots
        @test a.coefficients[1,:,:] != b.coefficients[1,:,:]
    end
    @test AC.energy_forces_virial(sys, source) == expected
    @test AC.energy_forces_virial(sys, direct32) == expected32
    frozen = AC.energy_forces_virial(sys, from64)
    from64.model.layers[2].interaction.radial[1].weights[1] *= 2
    source.model.layers[2].interaction.radial[1].weights[1] *= 2
    @test AC.energy_forces_virial(sys, from64) == frozen
    @test AC.energy_forces_virial(sys, source) != expected
end
