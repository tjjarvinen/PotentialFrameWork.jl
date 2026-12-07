module MACE

using LinearAlgebra: dot, mul!, norm
using StaticArrays: SMatrix, SVector
using Unitful: @u_str
import AtomsBase
import AtomsCalculators as AC
import TOML
import ..NeighbourInterface as NI
import ..NeighbourList as NL

export MACECalculator, MACEWorkspace, load_off23_small, mace_diagnostics

include("layers.jl")
include("pullbacks.jl")
include("calculator.jl")
include("checkpoint.jl")

end
