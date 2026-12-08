# julia --project examples/mace/validate_off23_small_periodic.jl /path/to/fixture
using PotentialFrameWork, Unitful, AtomsBase, StaticArrays, Test
using LinearAlgebra: I, det, norm
import AtomsCalculators as AC

length(ARGS) == 1 || error("usage: validate_off23_small_periodic.jl FIXTURE_DIRECTORY")
const MC = PotentialFrameWork.MACE
const NL = PotentialFrameWork.NeighbourList
const fixture = MC.MACEFixture(only(ARGS))
const calc = MC.load_off23_small(only(ARGS))
const cells = ((2, 1.785, "diamond-noncubic1.xyz"), (16, 3.570, "diamond-noncubic2.xyz"),
               (54, 5.355, "diamond-noncubic3.xyz"), (64, 7.14, "diamond2.xyz"),
               (216, 10.71, "diamond3.xyz"), (512, 14.28, "diamond4.xyz"))

read_array(n, name, T, axes) = MC.read_array(fixture, "diamond_$(n)_$(name)", T, axes)

function system(X, H, species, pbc)
    atoms = [ChemicalSpecies(z) => SVector{3}(x) * u"Å" for (z, x) in zip(species, eachcol(X))]
    AtomsBase.atomic_system(atoms, ntuple(i -> SVector{3}(H[:,i]) * u"Å", 3), pbc)
end

function numeric(result)
    (; energy=ustrip(u"eV", result.energy), forces=ustrip.(u"eV/Å", reduce(hcat, result.forces)),
       virial=ustrip.(u"eV", result.virial))
end

function compare(label, actual, expected; atol, rtol=0.0)
    @test size(actual) == size(expected)
    errors = abs.(actual .- expected)
    println(rpad(label, 29), actual isa Number ? errors : maximum(errors))
    @test all(errors .<= atol .+ rtol .* abs.(expected))
end

function image_graph(workspace)
    neighbors = workspace.workgroups.neighbours
    env = neighbors.environment
    # Both graphs use the original file coordinates. PFW shifts the sender
    # image, so negate the shift and displacement for torch's receiver image.
    edges = [((env.neighbours[k], i, Tuple(-env.shifts[k])...),
              -NL.edge_displacement(neighbors.positions, neighbors.cell, env, i, k))
             for i in eachindex(env.species)
             for k in env.offsets[1,i]:env.offsets[end,i]-1 if env.active[k]]
    sort!(edges; by=first)
end

function check_image_graph(n, actual)
    indices = read_array(n, "edges", Int64, ("sender_receiver", "edge")) .+ 1
    shifts = read_array(n, "shifts", Int64, ("lattice", "edge"))
    displacements = read_array(n, "displacements", Float64, ("xyz", "edge"))
    @test size(indices) == (2, length(actual))
    @test size(shifts) == size(displacements) == (3, length(actual))
    reference = sort([((sender, receiver, Tuple(s)...), d)
                      for ((sender, receiver), s, d) in zip(eachcol(indices), eachcol(shifts),
                                                            eachcol(displacements))]; by=first)
    keys = first.(actual)
    @test keys == first.(reference)
    compare("image displacements (Å)", reduce(hcat, last.(actual)), reduce(hcat, last.(reference));
            atol=2e-14)
    @test all(e -> e[1] != e[2] || e[3:5] != (0,0,0), keys)
    if n == 2
        @test [count(e -> e[1] == e[2] == i, keys) for i in 1:n] == [42, 42]
        @test count(e -> e[1] == e[2], keys) == 84
        @test length(keys) == 148
    else
        # Sorted images of a distinct pair are adjacent.
        @test any(zip(keys, Iterators.drop(keys, 1))) do (a,b)
            a[1] != a[2] && a[1:2] == b[1:2] && a[3:5] != b[3:5]
        end
    end
end

function check_strain(make_system, X, H, workspace, W, A)
    expected_edges = first.(image_graph(workspace))
    expected = sum(W .* A)
    function strained_energy(h)
        deformation = I + h*A
        energy = AC.potential_energy(make_system(deformation*X, deformation*H), calc;
                                     workspace, reuse_topology=false)
        @test first.(image_graph(workspace)) == expected_edges
        ustrip(u"eV", energy)
    end
    errors = map(((1e-4, 6e-4), (3e-5, 5e-5), (1e-5, 2e-5))) do (h, tolerance)
        finite = -(strained_energy(h) - strained_energy(-h)) / (2h)
        compare("strain FD h=$h (eV)", finite, expected; atol=tolerance)
        abs(finite - expected)
    end
    @test errors[3] < errors[2] < errors[1]
end

@testset "OFF23 Small periodic reference" begin
    metadata = fixture.metadata
    println("Julia ", VERSION, ", torch-MACE ", metadata["mace_torch"],
            " / PyTorch ", metadata["pytorch"], " / e3nn ", metadata["e3nn"], " / ASE ", metadata["ase"])
    @test metadata["periodic_files"] == [last(c) for c in cells]
    @test metadata["periodic_graph"] == "mace.data.AtomicData.from_config"
    @test metadata["edge_index_base"] == 0
    @test metadata["displacement"] == "receiver_minus_sender"
    @test metadata["periodic_shift"] == "receiver_image"
    @test metadata["virial"] == "negative_edge_displacement_outer_energy_gradient"
    @test [metadata[k] for k in ("length_unit", "energy_unit", "force_unit", "virial_unit")] ==
          ["angstrom", "eV", "eV/angstrom", "eV"]

    workspace = MC.MACEWorkspace()
    for (n, cell_length, filename) in cells
        @testset "$filename" begin
            println("\n", filename, " maximum absolute errors")
            X = read_array(n, "positions", Float64, ("xyz", "atom"))
            H = read_array(n, "cell", Float64, ("xyz", "lattice"))
            species = read_array(n, "species", Int64, ("atom",))
            pbc = Tuple(Bool.(read_array(n, "pbc", Int64, ("lattice",))))
            @test size(X) == (3, n)
            @test species == fill(6, n)
            @test pbc == (true, true, true)
            @test H == cell_length * (n < 64 ? ones(3,3) - I : Matrix{Float64}(I,3,3))
            make_system(P, cell) = system(P, cell, species, pbc)
            sys = make_system(X, H)
            result = AC.energy_forces_virial(sys, calc; workspace, reuse_topology=false)
            raw = numeric(result)
            # torch-MACE scatters atomic references into one graph scalar in
            # file order. PFW uses Julia's sum, with a different rounding error.
            atom_reference = calc.model.atomic_energies[MC.species_channels(sys, calc.model)]
            reference_sum = sum(atom_reference)
            reference_roundoff = abs(foldl(+, atom_reference; init=0.0) - reference_sum)
            compare("total energy parity (eV)", raw.energy, only(read_array(n, "energy", Float64, ("total",)));
                    atol=2e-10 + reference_roundoff)
            compare("interaction parity (eV)", raw.energy - reference_sum,
                    only(read_array(n, "interaction_energy", Float64, ("total",))); atol=2e-10)
            compare("force parity (eV/Å)", raw.forces, read_array(n, "forces", Float64, ("xyz", "atom"));
                    atol=2e-11, rtol=2e-11)
            compare("virial parity (eV)", raw.virial,
                    read_array(n, "virial", Float64, ("displacement_xyz", "gradient_xyz"));
                    atol=2e-10, rtol=2e-11)

            if n in (2, 16)
                check_image_graph(n, image_graph(workspace))
            end
            if n == 2
                @test norm(vec(sum(raw.forces; dims=2))) < 2e-11
                check_strain(make_system, X, H, workspace, raw.virial, [1.0 0 0; 0 0 0; 0 0 0])
            elseif n == 54
                check_strain(make_system, X, H, workspace, raw.virial, [0.0 0 1; 0 0 0; 1 0 0])
                R = [1.0 2 2; 2 1 -2; -2 2 -1] / 3
                @test R * R' ≈ I
                @test det(R) ≈ 1
                @test R*H ≉ (R*H)'
                rotated = numeric(AC.energy_forces_virial(make_system(R*X, R*H), calc;
                                                         workspace, reuse_topology=false))
                compare("rotated energy (eV)", rotated.energy, raw.energy; atol=2e-10)
                compare("rotated forces (eV/Å)", rotated.forces, R * raw.forces; atol=2e-11, rtol=2e-11)
                compare("rotated virial (eV)", rotated.virial, R * raw.virial * R'; atol=2e-10, rtol=2e-11)
            elseif n == 64
                props = (AC.Energy(), AC.Forces(), AC.Virial())
                @test result == AC.calculate(props, sys, calc; workspace)
                @test result == (; energy=AC.potential_energy(sys, calc; workspace),
                                 forces=AC.forces(sys, calc; workspace),
                                 virial=AC.virial(sys, calc; workspace))
                @test AC.energy_forces(sys, calc; workspace) == (; result.energy, result.forces)

                moved = copy(X)
                moved[:,1] += H[:,2]
                moved_sys = make_system(moved, H)
                snapshot = copy(result.forces)
                translated = AC.energy_forces_virial(moved_sys, calc; workspace, reuse_topology=false)
                fresh = AC.energy_forces_virial(moved_sys, calc; reuse_topology=false)
                @test translated == fresh
                @test result.forces == snapshot
                shifted = numeric(translated)
                compare("translated energy (eV)", shifted.energy, raw.energy; atol=2e-10)
                compare("translated forces (eV/Å)", shifted.forces, raw.forces; atol=2e-11, rtol=2e-11)
                compare("translated virial (eV)", shifted.virial, raw.virial; atol=2e-10, rtol=2e-11)
            end
        end
    end
end
