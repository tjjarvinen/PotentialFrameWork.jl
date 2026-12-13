include("optimize_fp64.jl")

function numerical_result(sys, calc; workspace=M.MACEWorkspace(), kwargs...)
    result = AC.energy_forces_virial(sys, calc; workspace, kwargs...)
    channels = M.species_channels(sys, calc.model)
    terms = M.energy_terms(calc.model, workspace.workgroups, channels)
    values = (; energy=ustrip(u"eV", result.energy), interaction=terms.interaction_energy,
               forces=reduce(hcat, map(f -> ustrip.(u"eV/Å", f), result.forces)),
               virial=collect(ustrip.(u"eV", result.virial)))
    values, workspace
end

function reference_comparison(phase, id, model_path, output, cases)
    calc = M.load_model(model_path)
    h5open(output, phase == "snapshot" ? "w" : "r") do f
        for name in cases
            sys = startswith(name, "dimers") ? dimer_grid(parse(Int, name[7:end])) :
                                             read_fixture(SUITE["fixtures"][name])
            actual, _ = numerical_result(sys, calc)
            if phase == "snapshot"
                g = create_group(f, name)
                for (key, value) in pairs(actual)
                    g[string(key)] = value
                end
                close(g)
            else
                g = f[name]
                @testset "$id $name against starting checkout" begin
                    for (key, value) in pairs(actual)
                        expected = read(g, string(key))
                        check(string(key), value, expected; atol=key == :energy ? 2e-8 : 3e-9,
                              rtol=key == :energy ? 0.0 : 2e-11)
                    end
                end
                close(g)
            end
        end
    end
end

function cache_limits(path)
    calc = M.load_model(path)
    ws = M.MACEWorkspace()
    cap = 64*1024^2
    learned = !isnothing(calc.model.repulsion)
    steps = learned ?
        ((4094, (1,2), 4094*16392), (4095, (1,2), 0), (4094, (1,), 0), (4094, (2,), 4094*16392)) :
        ((2048, (1,2), cap), (2049, (2,1), 2049*16384),
         (4096, (1,2), cap), (4097, (1,2), 0), (2048, (1,2), cap))
    @testset "MACE checkpoint density cap" begin
        for (atoms, layers, bytes) in steps
            M.plan_density_cache!(ws, calc.model, atoms, layers, cap)
            @test M.density_cache_bytes(ws) == bytes
            println("atoms=$atoms requested=$layers bytes=$bytes retained=", map(!isnothing, ws.densities))
        end
        for n in (2048, 2050, 2048)
            sys = dimer_grid(n)
            exact, _ = numerical_result(sys, calc)
            cached, _ = numerical_result(sys, calc; workspace=ws, density_layers=(2,1))
            for key in keys(exact)
                check(string(key), cached[key], exact[key]; atol=3e-9, rtol=2e-11)
            end
            @test M.density_cache_bytes(ws) <= cap
            println("public evaluator atoms=$n bytes=", M.density_cache_bytes(ws))
        end
        sys = dimer_grid(128)
        AC.energy_forces_virial(sys, calc; workspace=ws, density_layers=(2,1), density_budget=0)
        @test M.density_cache_bytes(ws) == 0
    end
end

function spline_finite_differences(path)
    exact = M.load_model(path)
    diamond = read_fixture(SUITE["fixtures"]["diamond64"])
    calc = M.spline_calculator(exact; species=[6], distance_domain=(1.2,6.0), validation_systems=[diamond])
    X = reduce(hcat, [ustrip.(u"Å", AtomsBase.position(diamond, i)) for i in 1:length(diamond)])
    H = reduce(hcat, [ustrip.(u"Å", c) for c in AtomsBase.cell_vectors(diamond)])
    make_system(P, cell) = system(P, cell, fill(6, size(P,2)), (true,true,true))
    result, ws = numerical_result(diamond, calc)
    topology = sort!(first.(image_graph(ws)))
    function energy(P, cell)
        M.with_mace_execution(make_system(P, cell), calc; workspace=ws) do model, wg, channels, workspace, radial_mode
            @test sort!(first.(image_graph(ws))) == topology
            M.forward_layers!(model, wg, false; workspace, radial_mode)
            M.energy_terms(model, wg, channels).interaction_energy
        end
    end
    h = 2e-6
    direction = zeros(size(X))
    direction[:,1:2] .= [0.2 -0.3; 0.1 0.4; 0.0 0.2]
    strain = [0.07 -0.06 0.0; 0.03 -0.02 0.04; 0.01 0.02 0.02]
    @testset "Checkpoint radial spline finite differences" begin
        p = (energy(X+h*direction, H) - energy(X-h*direction, H))/(2h)
        check("spline position", p, -sum(result.forces .* direction); atol=3e-6, rtol=2e-7)
        a,b = I+h*strain, I-h*strain
        e = (energy(a*X, a*H) - energy(b*X, b*H))/(2h)
        check("spline strain", e, -sum(result.virial .* strain); atol=3e-6, rtol=2e-7)
        uncovered = system(X, H, fill(14, size(X,2)), (true,true,true))
        @test_throws ArgumentError AC.potential_energy(uncovered, calc)
    end
    println(M.spline_report(calc))
end

function edge_allocation_bytes(scratch::S, interaction, basis, displacement, channel, projection) where S
    for _ in 1:10
        M.edge_pullback!(scratch, interaction, basis, nothing, nothing, displacement,
                         channel, channel, 0.0, projection)
    end
    @allocated for _ in 1:1000
        M.edge_pullback!(scratch, interaction, basis, nothing, nothing, displacement,
                         channel, channel, 0.0, projection)
    end
end

function radial_allocations(path)
    model = M.load_model(path).model
    channel = findfirst(==(6), model.species)
    for (i, layer) in enumerate(model.layers), reuse_silu in (false, true)
        interaction = layer.interaction
        scratch = M.LayerPullbackScratch(layer, model.basis, model.readouts[i], reuse_silu)
        projection = M.project_sender!(M.features(interaction.lifted), interaction, M.features(interaction.input))
        bytes = edge_allocation_bytes(scratch, interaction, model.basis, SVector(1.7, 0.2, 0.1), channel, projection)
        factors = isnothing(scratch.factors) ? 0 : sum(f -> isnothing(f) ? 0 : sizeof(f), scratch.factors)
        println("layer=$i reuse_silu=$reuse_silu factor_bytes=$factors allocated_bytes_per_1000_edges=$bytes")
    end
end

if ARGS[1] == "cap"
    cache_limits(ARGS[2])
elseif ARGS[1] == "allocation"
    radial_allocations(ARGS[2])
elseif ARGS[1] == "fd"
    spline_finite_differences(ARGS[2])
else
    phase, id, model, output = ARGS[1:4]
    reference_comparison(phase, id, model, output, length(ARGS) > 4 ? ARGS[5:end] : SUITE["models"][id])
end
