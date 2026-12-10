module MACE

using LinearAlgebra: dot, mul!, norm
using StaticArrays: SMatrix, SVector
using Unitful: @u_str
import AtomsBase
import AtomsCalculators as AC
import TOML
import HDF5
import Pkg.Artifacts
import ..NeighbourInterface as NI
import ..NeighbourList as NL

export MACECalculator, MACEWorkspace, load_off23_small, load_model, foundation_model, mace_diagnostics

include("layers.jl")
include("pullbacks.jl")
include("calculator.jl")
include("checkpoint.jl")
include("foundation.jl")

end
