#!/usr/bin/env bash
# The model directory contains medium, small and 0b3 checkpoints as .model/.h5 pairs.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 CORE JULIA_PROJECT MODEL_DIR OUTPUT_DIR" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")/../.." && pwd)
core=$1 project=$2 models=$3 output=$4
python_exe=${PYTHON_EXE:-python}
julia_exe=${JULIA_EXE:-julia}
samples=${SAMPLES:-3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$output"
script="$root/benchmark/cpu_mace"
phase=${BASELINE_PHASE:-all}
for row in 'mace-mp-0-small small' 'mace-mp-0-medium medium' 'mace-mp-0b3-medium 0b3'; do
    read -r id name <<< "$row"
    if [[ $phase == all || $phase == reference ]]; then
        taskset -c "$core" "$python_exe" -B "$script/torch_baseline.py" reference "$id" \
            "$models/$name.model" "$output/ref-$name.h5"
    fi
    if [[ $phase == all || $phase == timing || $phase == parity ]]; then
        taskset -c "$core" "$julia_exe" --threads=1 --project="$project" "$script/pfw_baseline.jl" parity "$id" \
            "$models/$name.h5" "$output/ref-$name.h5" "$output/parity-$name.toml" "$samples"
    fi
    if [[ $phase == all || $phase == timing ]]; then
        taskset -c "$core" "$julia_exe" --threads=1 --project="$project" "$script/pfw_baseline.jl" timing "$id" \
            "$models/$name.h5" "$output/ref-$name.h5" "$output/pfw-$name.toml" "$samples"
        taskset -c "$core" "$python_exe" -B "$script/torch_baseline.py" timing "$id" \
            "$models/$name.model" "$output/torch-$name.json" --samples "$samples"
    fi
done
