using PotentialFrameWork, Test, AtomsBase, Unitful, StaticArrays
using LinearAlgebra: det, dot, norm
import AtomsCalculators

const TestMACE = PotentialFrameWork.MACE

function two_hop_mace()
    M = TestMACE
    scalar = [M.Irrep(0, 1, 1)]
    vector = M.Irrep(1, -1, 1)
    angular = [only(scalar), vector]
    one_channel = [ones(1,1)]
    two_channels = [ones(1,1), ones(1,1)]
    linear(w) = [M.DenseStage(reshape(w, :, 1), 0.0)]
    function order(coefficients)
        [M.ContractionOrder(reshape(coefficients, 1, :, 1), ones(1,1,1))]
    end
    # 0e × 1o -> 1o and degree-one local projection from the vector density.
    C1 = zeros(3,1,3)
    for k in 1:3
        C1[k,1,k] = 1.0
    end
    # The vector degree-one projection is an identity across its components.
    U1 = zeros(3,4,1)
    for k in 1:3
        U1[k,k+1,1] = 1.0
    end
    first = M.MACELayer(
        M.Interaction(scalar, scalar, angular, angular, angular, one_channel,
                      [M.TPPath(1,2,2,1,C1)], linear([1.0]), two_channels, 1.0, nothing),
        M.LocalUpdate(angular, angular,
                      [order([1.0,0.0,0.0,0.0]), [M.ContractionOrder(U1, ones(1,1,1))]],
                      two_channels, nothing),
    )
    # 1o × 1o -> 0e is a dot product. The scalar sender block is unused.
    C2 = zeros(1,3,3)
    for k in 1:3
        C2[1,k,k] = 1 / sqrt(3.0)
    end
    second = M.MACELayer(
        M.Interaction(angular, angular, angular, scalar, scalar, two_channels,
                      [M.TPPath(2,2,1,1,C2)], linear([1.0]), one_channel, 1.0, nothing),
        M.LocalUpdate(scalar, scalar, [order([1.0])], one_channel, nothing),
    )
    basis = M.RadialBasis(1.65, [1.0], 1.0, 5, true)
    M.MACECalculator(M.MACEModel([1], basis, (first,second), ones(1,1),
                                 (linear([0.0]), linear([1.0])), [0.0], 1.0, 0.0))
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
