module MACE

using LinearAlgebra: dot, mul!, norm
using StaticArrays: SMatrix, SVector
using Unitful: @u_str, ustrip
import AtomsBase
import AtomsCalculators as AC
import TOML
import SHA
import HDF5
import Pkg.Artifacts
import ..NeighbourInterface as NI
import ..NeighbourList as NL

export spline_calculator, spline_report, density_cache_bytes, convert_precision
export MACECalculator, MACEWorkspace, load_off23_small, load_model, foundation_model, mace_diagnostics

include("layers.jl")
include("pullbacks.jl")
include("workspace.jl")
include("calculator.jl")
include("precision.jl")
include("splines.jl")
include("checkpoint.jl")
include("foundation.jl")

end
