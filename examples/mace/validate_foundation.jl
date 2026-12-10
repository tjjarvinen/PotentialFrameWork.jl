using PotentialFrameWork, HDF5, Test, AtomsBase, Unitful, StaticArrays
using LinearAlgebra: BLAS, I, norm
using Statistics: median
import AtomsCalculators as AC

const M = PotentialFrameWork.MACE
const NL = PotentialFrameWork.NeighbourList
BLAS.set_num_threads(1)

function system(X, H, species, pbc)
    AtomsBase.atomic_system([AtomsBase.ChemicalSpecies(z) => SVector{3}(x)*u"Å"
                            for (z,x) in zip(species, eachcol(X))],
                           ntuple(i -> SVector{3}(H[:,i])*u"Å", 3), pbc)
end

function check(label, actual, expected; atol, rtol=0.0)
    error = abs.(actual .- expected)
    maxerror = error isa Number ? error : maximum(error)
    println(label, " max_error=", maxerror)
    flush(stdout)
    @test all(error .<= atol .+ rtol .* abs.(expected))
end

function image_graph(workspace)
    neighbors = workspace.workgroups.neighbours
    env = neighbors.environment
    [((env.neighbours[k], i, Tuple(-env.shifts[k])...),
      -NL.edge_displacement(neighbors.positions, neighbors.cell, env, i, k))
     for i in eachindex(env.species)
     for k in env.offsets[1,i]:env.offsets[end,i]-1 if env.active[k]]
end

function finite_differences(group, calculator, X, H, species, pbc, forces, virial, edges)
    workspace = M.MACEWorkspace()
    h = 2e-6
    function interaction(P, cell)
        # Read the interaction term directly so reference energy cancellation
        # does not control the accuracy of the difference.
        M.with_mace_workspace(system(P, cell, species, pbc), calculator; workspace, reuse_topology=false) do model, wg, channels
            @test sort!(first.(image_graph(workspace))) == edges
            M.forward_layers!(model, wg, false)
            M.energy_terms(model, wg, channels).interaction_energy
        end
    end
    delta = zeros(size(X))
    delta[:,1:2] .= read(group, "FD_position")
    fd = (interaction(X+h*delta, H) - interaction(X-h*delta, H))/(2h)
    check("position FD (eV)", fd, -sum(delta .* forces); atol=3e-6, rtol=2e-7)
    strain = read(group, "FD_strain")
    A, B = I+h*strain, I-h*strain
    fd = (interaction(A*X, A*H) - interaction(B*X, B*H))/(2h)
    check("strain FD (eV)", fd, -sum(strain .* virial); atol=3e-6, rtol=2e-7)
end

function validate_case(group, calculator, name)
    X, H = read(group, "positions"), read(group, "cell")
    species, pbc = read(group, "species"), Tuple(Bool.(read(group, "pbc")))
    sys = system(X, H, species, pbc)
    workspace = M.MACEWorkspace()
    result = AC.energy_forces_virial(sys, calculator; workspace, reuse_topology=false)
    energy = ustrip(u"eV", result.energy)
    forces = reduce(hcat, map(f -> ustrip.(u"eV/Å", f), result.forces))
    virial = ustrip.(u"eV", result.virial)
    channels = M.species_channels(sys, calculator.model)
    terms = M.energy_terms(calculator.model, workspace.workgroups, channels)

    indices = read(group, "edges")
    expected = [(edge[1]+1, edge[2]+1, edge[3:5]...) for edge in eachcol(indices)]
    order = sortperm(expected)
    graph = sort!(image_graph(workspace); by=first)
    println(name, " atoms=", length(sys), " directed_edges=", length(graph))
    @test first.(graph) == expected[order]
    check("displacement (Å)", reduce(hcat, last.(graph)), read(group, "vectors")[:,order]; atol=3e-14)
    if name == "diamond_2"
        @test any(e -> e[1] == e[2] && any(!iszero, e[3:5]), expected)
    elseif name == "diamond_16"
        pairs = [(edge[1],edge[2]) for edge in expected if edge[1] != edge[2]]
        @test !allunique(pairs)
    end
    check("energy (eV)", energy, only(read(group, "energy")); atol=2e-8)
    check("interaction (eV)", terms.interaction_energy, only(read(group, "interaction")); atol=3e-9, rtol=2e-11)
    check("force (eV/Å)", forces, read(group, "forces"); atol=3e-9, rtol=2e-11)
    check("virial (eV)", virial, permutedims(read(group, "virial")); atol=3e-9, rtol=2e-11)
    if name in ("mixed", "compressed")
        @test maximum(abs, forces) > 0.01
        @test result == (; energy=AC.potential_energy(sys, calculator; workspace, reuse_topology=false),
                         forces=AC.forces(sys, calculator; workspace, reuse_topology=false),
                         virial=AC.virial(sys, calculator; workspace, reuse_topology=false))
        finite_differences(group, calculator, X, H, species, pbc, forces, virial, expected[order])
        if haskey(group, "repulsion")
            repulsion = M.repulsion_energy!(workspace.workgroups, calculator.model.repulsion)
            check("unscaled node repulsion (eV)", repulsion, read(group, "repulsion"); atol=2e-11)
            name == "compressed" && @test maximum(repulsion) > 0.01
            transform = calculator.model.basis.transform
            values = [first(M.transform_distance(transform, norm(vector), channels[e[1]], channels[e[2]]))
                      for (e,vector) in graph]
            check("Agnesi transform", values, read(group, "transform")[order]; atol=3e-14)
        end
    end
    sys
end

function benchmark(sys, calculator, samples, name)
    workspace = M.MACEWorkspace()
    for combined in (false,true), prepared in (false,true)
        channels = M.species_channels(sys, calculator.model)
        graph = M.prepare_mace!(workspace, sys, calculator.model, channels, false)
        function run()
            if prepared
                energy = M.evaluate_mace(calculator.model, graph, channels, false)
                combined ? (energy, M.reverse_mace!(calculator.model, graph)) : energy
            elseif combined
                AC.energy_forces_virial(sys, calculator; workspace, reuse_topology=false)
            else
                AC.potential_energy(sys, calculator; workspace, reuse_topology=false)
            end
        end
        run()
        stats = [@timed run() for _ in 1:samples]
        println(name, " combined=", combined, " prepared=", prepared, " samples=", samples,
                " median_s=", median(row.time for row in stats),
                " median_allocated_bytes=", median(row.bytes for row in stats))
        flush(stdout)
    end
end

function main()
    length(ARGS) in (2,3) || error("Usage: validate_foundation.jl MODEL.h5 REFERENCE.h5 [SAMPLES]")
    model, fixture = ARGS[1:2]
    samples = length(ARGS) == 3 ? parse(Int, ARGS[3]) : 0
    M.load_model(model)
    loaded = @timed M.load_model(model)
    println("warm_load_and_construct_s=", loaded.time, " bytes=", loaded.bytes)
    calculator = loaded.value
    h5open(fixture, "r") do ref
        h5open(model, "r") do weights
            @test read_attribute(ref, "checkpoint_sha256") == read_attribute(weights, "checkpoint_sha256")
        end
        axis_file = M.ModelFile(ref, "axis mapping fixture")
        expected = [Float64(100i+10j+k) for i in 1:2, j in 1:3, k in 1:4]
        @test M.model_array(axis_file, "axis_probe", Float64, ("i","j","k"), (2,3,4)) == expected
        @testset "Foundation checkpoint parity" begin
            for name in ("diamond_2", "diamond_16", "diamond_54", "diamond_64",
                         "diamond_216", "diamond_512", "mixed", "compressed")
                name == "compressed" && isnothing(calculator.model.repulsion) && continue
                group = ref[name]
                try
                    @testset "$name" begin
                        sys = validate_case(group, calculator, name)
                        if samples > 0 && length(sys) in (64,216,512)
                            benchmark(sys, calculator, samples, name)
                        end
                    end
                finally
                    close(group)
                end
            end
        end
    end
end

abspath(PROGRAM_FILE) == (@__FILE__) && main()
