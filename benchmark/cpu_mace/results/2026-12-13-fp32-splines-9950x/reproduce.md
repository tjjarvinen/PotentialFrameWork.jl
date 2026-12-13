# Reproduce the CPU MACE spline precision run

Run from the repository root with the [CPU MACE benchmark environment](../../README.md#run-locally). Provide the original MP-0 Medium Torch checkpoint as `medium.model` and the released PFW files as `medium.h5` and `0b3.h5`. The PFW process verifies its Medium checkpoint and the fixed input geometries against the Torch FP64 reference and saves its own direct FP64 numerical results and exact image edges for the external comparisons.

```sh
export OMP_NUM_THREADS=1 OMP_PROC_BIND=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export SYMMETRIX_BACKEND=cpu
export JULIA_LOAD_PATH="$PWD:$bench_project:@stdlib"
export SYMMETRIX_JIT_CACHE="$run_dir/symmetrix-jit"
python_exe=${PYTHON_EXE:-python3.13}
mkdir -p "$run_dir"
"$python_exe" -m pip install symmetrix-xl==0.2.0
taskset -c 10 "$python_exe" -B benchmark/cpu_mace/torch_baseline.py reference \
  mace-mp-0-medium "$models/medium.model" "$run_dir/ref-medium.h5" \
  --cases diamond64 water0000 cu_compressed
taskset -c 10 julia --threads=1 benchmark/cpu_mace/spline_precision.jl \
  "$models/medium.h5" "$models/0b3.h5" "$run_dir/ref-medium.h5" "$run_dir" 3
taskset -c 10 "$python_exe" -B benchmark/cpu_mace/spline_external.py torch \
  "$models/medium.model" "$run_dir/direct-fp64.h5" "$run_dir/torch-fp32.json"
for entry in 'float32 2048' 'float64 65536'; do
  read -r dtype points <<< "$entry"
  taskset -c 10 "$python_exe" -B benchmark/cpu_mace/spline_external.py symmetrix \
    "$models/medium.model" "$run_dir/direct-fp64.h5" "$run_dir/symmetrix-$dtype.json" \
    --dtype "$dtype" --points "$points"
done
```

The measured run used the existing hash-verified Torch FP64 graph reference. The direct PFW FP64 numerical reference and all warm timing rows were generated in this session. Use a fresh private `SYMMETRIX_JIT_CACHE` to reproduce cold specialization. The Python runner regenerates its compact JSON exports before evaluation.

```sh
julia --threads=1 test/mace.jl
JULIA_LOAD_PATH="$julia110_project:@stdlib" julia +1.10 --threads=1 test/mace.jl
for test in validate_off23_small validate_off23_small_periodic; do
  julia --threads=1 "examples/mace/$test.jl" "$off23_dir"
done
for short in small medium 0b3; do
  julia --threads=1 examples/mace/validate_foundation.jl \
    "$models/$short.h5" "$reference_dir/foundation-$short.h5"
done
julia --threads=1 benchmark/cpu_mace/verify_fp64.jl fd "$models/medium.h5"
```

See the [foundation checkpoint setup](../../../../docs/implementation/CPU-MACE-MILESTONE-4.md) and [Julia 1.10 environment recipe](../2026-12-13-fp32-9950x/reproduce.md) for the validator inputs.

The separate cold direct-FP64 diagnostic used logical CPU 6.

```sh
taskset -c 6 julia --threads=1 -e '
include("benchmark/cpu_mace/spline_precision.jl")
BLAS.set_num_threads(1)
load = @timed M.load_model(ARGS[1])
sys = fixture("diamond64")
ws = M.MACEWorkspace()
cold = @timed AC.energy_forces_virial(sys, load.value; workspace=ws)
TOML.print(report_value, stdout,
    Dict("model_load"=>cost(load), "first_public_direct_fp64"=>cost(cold),
         "cpu_affinity"=>strip(read(`taskset -pc $(getpid())`,String))))
' "$models/medium.h5" > "$run_dir/cold-direct-fp64.toml"
```
