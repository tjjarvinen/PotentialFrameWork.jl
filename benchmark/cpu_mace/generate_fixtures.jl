using AtomsBase, AtomsBuilder, AtomsSystems, Unitful, Random, LinearAlgebra, Printf

function write_fixture(directory, filename, sys)
    H = reduce(hcat, map(c -> ustrip.(u"Å", c), cell_vectors(sys)))
    @assert det(H) > 0 && all(periodicity(sys))
    open(joinpath(directory, filename), "w") do io
        println(io, length(sys))
        lattice = join((@sprintf("%.17g", x) for x in H), " ")
        println(io, "Lattice=\"$lattice\" Properties=species:S:1:pos:R:3 pbc=\"T T T\"")
        for i in 1:length(sys)
            x, y, z = ustrip.(u"Å", position(sys, i))
            @printf(io, "%s %.17g %.17g %.17g\n", Symbol(species(sys, i)), x, y, z)
        end
    end
end

directory = only(ARGS)
seed = 20261210
rng = Xoshiro(seed)
ti = repeat(generic_system(bulk(:Ti; a=2.95u"Å", c=4.68u"Å")), (5,5,5))
labels = fill(:Ti, length(ti))
sites = randperm(rng, length(ti))
labels[sites[1:25]] .= :Al
labels[sites[26:34]] .= :V
atoms = [SimpleAtom(labels[i], position(ti, i) .+ (0.03 .* randn(rng, 3))u"Å")
         for i in eachindex(labels)]
alloy = generic_system(atoms; cell_vectors=cell_vectors(ti), periodicity=(true,true,true))
write_fixture(directory, "mace_hcp_tialv_250.extxyz", alloy)

cu = repeat(generic_system(bulk(:Cu; a=3.615u"Å", cubic=true)), (4,4,4))
for (label, scale) in (("expanded",1.10), ("reference",1.00), ("compressed",0.90))
    cu_atoms = [SimpleAtom(:Cu, scale * position(cu, i)) for i in 1:length(cu)]
    cell = map(c -> scale * c, cell_vectors(cu))
    sys = generic_system(cu_atoms; cell_vectors=cell, periodicity=(true,true,true))
    write_fixture(directory, "mace_fcc_cu_256_$label.extxyz", sys)
end
