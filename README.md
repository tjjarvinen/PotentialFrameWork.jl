# PotentialFrameWork

[![Build Status](https://github.com/tjjarvinen/PotentialFrameWork.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/tjjarvinen/PotentialFrameWork.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/invenia/BlueStyle)

PotentialFrameWork.jl is a Julia package for evaluating interatomic potentials
in atomistic simulations. It implements CPU inference for pretrained MACE
models alongside atomic cluster expansion (ACE) and pair potentials. MACE
computes energies, forces and virials for isolated and periodic systems through
the [AtomsCalculators.jl](https://github.com/JuliaMolSim/AtomsCalculators.jl)
interface.

The long term goal is to support various message passing neural network potentials on CPU+GPU,
including support for training and foundation models.

## Quick start

In a Julia session (Julia 1.10.10 or later), install the package from GitHub
and add the dependencies used in the example.

```julia
using Pkg
Pkg.add(url="https://github.com/tjjarvinen/PotentialFrameWork.jl")
Pkg.add(["AtomsBase", "AtomsBuilder", "AtomsCalculators"])
```

Compute the energy, forces for a molecule downloaded from [PubChem](https://pubchem.ncbi.nlm.nih.gov/).
You can build your own molecules with [AtomsSystems](https://github.com/JuliaMolSim/AtomsSystems.jl) package.

```julia
using AtomsBuilder: load_from_pubchem
using PotentialFrameWork.MACE: foundation_model
import AtomsCalculators as AC
using AtomsBase

 # mace-mp-0-medium and mace-mp-0b3-medium are available also
calculator = foundation_model("mace-mp-0-small")

ethanol = load_from_pubchem("ethanol")
result = AC.energy_forces(ethanol, calculator)
result.energy # eV
result.forces # eV/Å
```

The first call to `foundation_model` downloads the converted checkpoint as a
Julia artifact. The example runs in Julia with the default Float64 calculator.

You can use the calculator in [Molly](https://github.com/JuliaMolSim/Molly.jl) to perform molecular dynamics in Julia.

With [AtomsCalculators](https://github.com/JuliaMolSim/AtomsCalculators.jl) interface also supports
[i-PI](https://ipi-code.org/) interface with [IPICalculator.jl](https://github.com/JuliaMolSim/IPICalculator.jl).
This allows the calculator be used as an [ASE](https://ase-lib.org/) calculator in python.

You can use AtomsSystems to buil

## Benchmarks and documentation

- [CPU MACE benchmark guide](benchmark/cpu_mace/README.md) covers the test
  structures and how to reproduce the measurements.
- [MACE performance and accuracy results](benchmark/cpu_mace/results/2026-12-13-fp32-splines-9950x/results.md)
  compare direct and spline evaluation in Float64 and Float32 with
  Torch-MACE and Symmetrix-XL on a Ryzen 9 9950X.
- [ACE interface](docs/ace_interface.md), [neighbour evaluation](docs/neighbour_evaluation.md)
  and [implementation status](docs/implementation/STATUS.md) cover the rest
  of the package.

<details>
<summary>API reference and advanced examples</summary>

The experimental [CPU site-chunk interface](docs/site_chunks.md) provides
bounded scatter buffers, named reductions, two-pass site features and opt-in
threaded scalar ACE evaluation. See [the runnable example](examples/site_chunks.jl).
