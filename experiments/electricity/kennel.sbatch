#!/bin/bash
#SBATCH --job-name=electricity
#SBATCH --partition=standard,long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:00:00
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the study worktree}"
commit="${1:?Expected launch commit}"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRANSFORMER_CLUSTER=kennel
python_cmd="scaffolds/transformer/.venv/bin/python"
# Each Slurm array can start at a different position in the study's run list.
offset="${2:-0}"
[[ $offset =~ ^[0-9]+$ ]] || { echo "Expected a nonnegative array offset" >&2; exit 2; }
run_id=$("$python_cmd" -c 'import sys, yaml
with open("experiments/electricity/sweep.yaml") as stream:
    print(yaml.safe_load(stream)["run_ids"][int(sys.argv[1]) + int(sys.argv[2])])' \
    "${SLURM_ARRAY_TASK_ID:?Expected array index}" "$offset")
run="experiments/electricity/runs/$run_id"
exec >> "$run/training.log" 2>&1
echo "Run $run_id job $SLURM_JOB_ID array ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID on $HOSTNAME"
git cat-file -e "$commit:$run/config.yaml"
job_tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/electricity-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf "$job_tmp"' EXIT
export TMPDIR="$job_tmp"
if grep -q '^baselines:' "$run/config.yaml"; then
    export JAX_PLATFORMS=cpu
else
    source scaffolds/transformer/launchers/kennel_runtime.sh
    python_cmd="scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
    CUDA_HOME=$(transformer_cuda_home "$python_cmd")
    export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
    export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
    export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/electricity/$TRANSFORMER_CUDA_ENVIRONMENT"
    nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version --format=csv
fi
"$python_cmd" -m experiments.electricity.run "$run" "$commit" "${FORECAST_DATA_ROOT:-/data/cl/u/rafah/home/datasets}"
