# julia --project examples/mace/validate_off23_small.jl /path/to/fixture
using PotentialFrameWork, Unitful, AtomsBase, StaticArrays, Test
import AtomsCalculators as AC

length(ARGS) == 1 || error("usage: validate_off23_small.jl FIXTURE_DIRECTORY")
const MC = PotentialFrameWork.MACE
const NL = PotentialFrameWork.NeighbourList
const fixture = MC.MACEFixture(only(ARGS))
const calc = MC.load_off23_small(only(ARGS))
const species = MC.read_array(fixture, "ethanol_species", Int64, ("atom",), (9,))
const channels = [findfirst(==(z), calc.model.species)::Int for z in species]

system(X) = AtomsBase.isolated_system([
    ChemicalSpecies(z) => (SVector{3}(X[:,i]) * u"Å") for (i,z) in enumerate(species)
])

function compare(label, actual, expected; atol, rtol)
    @test size(actual) == size(expected)
    errors = abs.(actual .- expected)
    max_error = actual isa Number ? errors : maximum(errors; init=0.0)
    println(rpad(label, 27), max_error)
    @test all(errors .<= atol .+ rtol .* abs.(expected))
end

function reference_geometry(name)
    read(name_tail, type, axes) = MC.read_array(fixture, name * "_" * name_tail, type, axes)
    X = read("positions", Float64, ("xyz", "atom"))
    @test fixture.metadata["edge_index_base"] == 0
    @test fixture.metadata["displacement"] == "receiver_minus_sender"
    edges = read("edges", Int64, ("sender_receiver", "edge")) .+ 1
    (; X, edges, system=system(X))
end

# Seed the same chunk executor using the supplied torch-MACE graph. This is
# independent of the PFW cutoff-search result and only used for local validation.
function on_reference_edges(g)
    n = NL.prepare_neighbors(g.system, calc.model.basis.cutoff; channels,
                             species_count=length(calc.model.species), coloring=false)
    indices = [Int[] for _ in species]
    shifts = [SVector{3,Int}[] for _ in species]
    for (sender, receiver) in eachcol(g.edges)
        push!(indices[receiver], sender)
        push!(shifts[receiver], SVector(0,0,0))
    end
    NL.pack_environment!(n.environment, indices, shifts, length(calc.model.species), Int[])
    gwork = NL.form_numa_workers(n, 1)
    MC.evaluate_mace(calc.model, gwork, channels, true)
end

# Features are component-fast within each irrep and channel. Convert each
# owning atom field to the flattened torch feature dimension for comparison.
feature_matrix(field) = reduce(hcat, [reduce(vcat, vec.(blocks)) for blocks in field])

function check_trace(result, name, geometry, route)
    println("\n", name, " / ", route, " maximum absolute errors")
    read(name_tail, axes) = MC.read_array(fixture, name * "_" * name_tail, Float64, axes)
    edges = [Tuple(edge) for edge in eachcol(geometry.edges)]
    comp_edge = ("component", "edge")
    comp_atom = ("component", "atom")
    compare("embedding", feature_matrix(result.embedding), read("embedding", comp_atom);
            atol=2e-14, rtol=2e-14)
    for i in 1:2
        site_trace = result.traces[i]
        traced = reduce(vcat, [site.edges for site in site_trace])
        actual = Dict((edge.sender, edge.receiver) => edge for edge in traced)
        @test length(traced) == length(actual) == length(edges)
        @test Set(keys(actual)) == Set(edges)
        ordered = [actual[edge] for edge in edges]
        compare("displacements $i", reduce(hcat, [e.displacement for e in ordered]),
                read("displacements", ("xyz", "edge")); atol=2e-14, rtol=2e-14)
        compare("edge harmonics $i", reduce(hcat, [e.harmonics for e in ordered]),
                read("harmonics", comp_edge); atol=2e-14, rtol=2e-14)
        compare("radial basis $i", reduce(hcat, [e.radial for e in ordered]),
                read("radial", comp_edge); atol=2e-14, rtol=2e-14)
        compare("radial MLP $i", reduce(hcat, [e.radial_weights for e in ordered]),
                read("radial_weights$i", comp_edge); atol=5e-13, rtol=5e-13)
        compare("contraction input $i", stack([s.density for s in site_trace]),
                read("density$i", ("angular", "channel", "atom")); atol=5e-12, rtol=5e-12)
        compare("layer output $i", feature_matrix(result.features[i]), read("features$i", comp_atom);
                atol=1e-11, rtol=1e-11)
        compare("readout $i (eV)", result.readouts[i], vec(read("readout$i", comp_atom));
                atol=1e-11, rtol=1e-12)
    end
    compare("atomic reference (eV)", result.node_reference, vec(read("node_reference", comp_atom));
            atol=1e-12, rtol=0.0)
    compare("atomic interaction (eV)", result.node_interaction, read("node_interaction", ("atom",));
            atol=1e-11, rtol=1e-12)
    compare("per-atom energy (eV)", result.node_energy, read("node_energy", ("atom",));
            atol=1e-11, rtol=1e-14)
    inter, total = read("energies", ("interaction_total",))
    compare("interaction energy (eV)", result.interaction_energy, inter; atol=2e-11, rtol=1e-12)
    compare("total energy (eV)", result.energy, total; atol=2e-11, rtol=0.0)
end

@testset "OFF23 Small ethanol reference" begin
    println("Julia ", VERSION, ", reference ", fixture.metadata["mace_torch"],
            " / PyTorch ", fixture.metadata["pytorch"], " / e3nn ", fixture.metadata["e3nn"])
    workspace = MC.MACEWorkspace()
    base = reference_geometry("ethanol")
    moved = reference_geometry("perturbed")
    results = map((("ethanol", base), ("perturbed", moved))) do (name, geometry)
        check_trace(on_reference_edges(geometry), name, geometry, "reference edges")
        output = MC.mace_diagnostics(geometry.system, calc; workspace)
        check_trace(output, name, geometry, "PFW graph")
        normal = AC.calculate(AC.Energy(), geometry.system, calc)
        @test ustrip(u"eV", normal.energy) == output.energy
        output
    end
    # Refresh the base layout with moved coordinates so publishing both new
    # feature fields is required. Previous owning traces remain available.
    MC.mace_diagnostics(base.system, calc; workspace)
    refreshed = MC.mace_diagnostics(moved.system, calc; workspace, reuse_topology=true)
    check_trace(refreshed, "perturbed", moved, "refreshed PFW graph")
    @test refreshed.energy == results[2].energy
    @test refreshed.features == results[2].features
    total_delta, interaction_delta = MC.read_array(fixture, "ethanol_delta", Float64, ("total_interaction",), (2,))
    compare("total energy change (eV)", results[2].energy - results[1].energy, total_delta;
            atol=3e-12, rtol=1e-10)
    compare("interaction change (eV)", results[2].interaction_energy - results[1].interaction_energy,
            interaction_delta; atol=3e-12, rtol=1e-10)
end
