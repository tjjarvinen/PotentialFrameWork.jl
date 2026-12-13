module PotentialFrameWork
include("submodules/NeighbourInterface/NeighbourInterface.jl")
include("submodules/NeighbourList/NeighbourList.jl")
include("submodules/PairPotentials/PairPotentials.jl")
include("submodules/ACE/ACE.jl")
include("submodules/MACE/MACE.jl")

using .NeighbourList: Workspace, PairBlock, validate_schedule, neighbour_list, neighbours,
    benchmark_neighbourlist
using .PairPotentials: AbstractPairPotential, SmoothPair, RadialPotential, EnergyOnly, EnergyForcesVirial,
    cutoff, bind_species, with_parameters, parameter_energy, energy_parameter_gradient, evaluate, evaluate!
using .PairPotentials: PairEnvironment, pair_inputs, pair_evaluate, pair_vjp
using .PairPotentials: lux_layer
using .MACE: convert_precision

export NeighbourInterface, NeighbourList, PairPotentials, ACE, MACE, Workspace, PairBlock,
    PairEnvironment, pair_inputs, pair_evaluate, pair_vjp,
    lux_layer, convert_precision,
    AbstractPairPotential, SmoothPair, RadialPotential, EnergyOnly, EnergyForcesVirial,
    cutoff, bind_species, with_parameters, parameter_energy, energy_parameter_gradient, evaluate, evaluate!, validate_schedule,
    benchmark_neighbourlist, neighbour_list, neighbours
end
