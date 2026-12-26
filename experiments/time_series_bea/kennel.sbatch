#!/bin/bash
#SBATCH --job-name=ts-bea
#SBATCH --partition=long
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the study worktree}"
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRANSFORMER_CLUSTER=kennel
source scaffolds/transformer/launchers/kennel_runtime.sh
py="scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
CUDA_HOME=$(transformer_cuda_home "$py")
export CUDA_HOME PATH="$CUDA_HOME/bin:$PATH"
export JAX_PLATFORMS=cuda JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/time_series_bea/$TRANSFORMER_CUDA_ENVIRONMENT"
source scaffolds/transformer/launchers/forecast_b1.sh
nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version --format=csv
run="experiments/time_series_bea/runs/${1:?run ID}"
commit="${2:?launch commit}"
data="${3:?data root}"
git cat-file -e "$commit:$run/config.yaml"
python3 scaffolds/launch/frozen.py check --launch-commit "$commit" --experiment time_series_bea --scaffold transformer
source scaffolds/launch/kennel_checkpoints.sh
kennel_prepare_checkpoints "$py" "$run"
exec >> "$run/training.log" 2>&1
job_tmp=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/time-series-bea-${SLURM_JOB_ID}-XXXXXXXX")
export TMPDIR="$job_tmp"
trap 'code=$?; rm -rf -- "$job_tmp"; "$py" -m scaffolds.launch.finalize --run "$run" --exit-code "$code"' EXIT
echo "Starting $run $SLURM_JOB_ID on $HOSTNAME"
"$py" -m experiments.time_series_bea.run "$run" "$commit" "$data"
"$py" -m scaffolds.launch.kennel_checkpoints finish "$run"
