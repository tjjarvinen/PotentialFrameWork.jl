# Run from a fresh model artifact cache with the model catalogue under test.
using PotentialFrameWork.MACE, AtomsBase, Unitful, StaticArrays, Test
import AtomsCalculators as AC
import Pkg.Artifacts as A

length(ARGS) == 3 || error("Usage: check_foundation_artifacts.jl MODEL_ID MODEL.h5 first|cached")
id, file, phase = ARGS
@test phase in ("first", "cached")
hashes = Dict(name => A.artifact_hash(name, MACE.FOUNDATION_ARTIFACTS) for name in MACE.FOUNDATION_IDS)
@test !isnothing(hashes[id])
artifacts_before = Dict(name => A.artifact_exists(hash) for (name,hash) in hashes if !isnothing(hash))
@test artifacts_before[id] == (phase == "cached")

named = foundation_model(id)
@test A.verify_artifact(hashes[id])
@test sort(readdir(A.artifact_path(hashes[id]))) == ["LICENSE", "model.h5"]
@test all(A.artifact_exists(hashes[name]) == present for (name,present) in artifacts_before if name != id)

system = AtomsBase.isolated_system([:C => SVector(0.,0.,0.)*u"Å",
                                   :Si => SVector(1.7,0.2,0.)*u"Å",
                                   :O => SVector(0.3,1.3,0.4)*u"Å"])
@test AC.energy_forces_virial(system, named) == AC.energy_forces_virial(system, load_model(file))
println(id, " ", phase, " artifact verified")
