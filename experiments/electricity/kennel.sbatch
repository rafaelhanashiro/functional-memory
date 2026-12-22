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
# Slurm caps the task index at 1000. Offset local array indices into study membership.
index=$((${2:-0} + ${SLURM_ARRAY_TASK_ID:?Expected array index}))
run_id=$("$python_cmd" -c 'import yaml,sys; print(yaml.safe_load(open("experiments/electricity/sweep.yaml"))["run_ids"][int(sys.argv[1])])' "$index")
run="experiments/electricity/runs/$run_id"
git cat-file -e "$commit:$run/config.yaml"
python3 scaffolds/launch/frozen.py check --launch-commit "$commit" --experiment electricity --scaffold transformer
source scaffolds/launch/kennel_checkpoints.sh
kennel_prepare_checkpoints "$python_cmd" "$run"
exec >> "$run/training.log" 2>&1
echo "Run $run_id job $SLURM_JOB_ID array ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID on $HOSTNAME"
job_tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/electricity-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf "$job_tmp"' EXIT
export TMPDIR="$job_tmp"
if grep -q '^baselines:' "$run/config.yaml"; then
    export JAX_PLATFORMS=cpu
elif grep -q '^implementation: native_fla' "$run/config.yaml"; then
    source experiments/electricity/native_runtime.sh
else
    source scaffolds/transformer/launchers/kennel_runtime.sh
    python_cmd="scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
    CUDA_HOME=$(transformer_cuda_home "$python_cmd")
    export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
    export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
    export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/electricity/$TRANSFORMER_CUDA_ENVIRONMENT"
    if [[ ${FORECAST_B1:-0} == 1 ]]; then
        source scaffolds/transformer/launchers/forecast_b1.sh
    fi
    nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version --format=csv
fi
"$python_cmd" -m experiments.electricity.run "$run" "$commit" "${FORECAST_DATA_ROOT:-/data/cl/u/rafah/home/datasets}"
"$python_cmd" -m scaffolds.launch.kennel_checkpoints finish "$run"
