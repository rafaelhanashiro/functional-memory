#!/bin/bash
#SBATCH --job-name=etth1
#SBATCH --partition=standard,long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:30:00
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the study worktree}"
commit="${1:?Expected launch commit}"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRANSFORMER_CLUSTER=kennel
python_cmd="scaffolds/transformer/.venv/bin/python"
run_id=$("$python_cmd" -c 'import yaml,sys; print(yaml.safe_load(open("experiments/etth1/sweep.yaml"))["run_ids"][int(sys.argv[1])])' "${SLURM_ARRAY_TASK_ID:?Expected array index}")
run="experiments/etth1/runs/$run_id"
git cat-file -e "$commit:$run/config.yaml"
python3 scaffolds/launch/frozen.py check --launch-commit "$commit" --experiment etth1 --scaffold transformer
source scaffolds/launch/kennel_checkpoints.sh
kennel_prepare_checkpoints "$python_cmd" "$run"
exec >> "$run/training.log" 2>&1
echo "Run $run_id job $SLURM_JOB_ID array ${SLURM_ARRAY_JOB_ID}_$SLURM_ARRAY_TASK_ID on $HOSTNAME"
job_tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/etth1-${SLURM_JOB_ID}-XXXXXX")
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
    export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/etth1/$TRANSFORMER_CUDA_ENVIRONMENT"
    if [[ ${FORECAST_B1:-0} == 1 ]]; then
        source scaffolds/transformer/launchers/forecast_b1.sh
    fi
    nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version --format=csv
fi
"$python_cmd" -m experiments.etth1.run "$run" "$commit" "${ETTH1_CSV:-/data/cl/u/rafah/home/datasets/etth1/ETTh1.csv}"
"$python_cmd" -m scaffolds.launch.kennel_checkpoints finish "$run"
