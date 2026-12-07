#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the experiment worktree root}"
run="${1:?Expected the run directory}"
commit="${2:?Expected the launch commit}"
git cat-file -e "$commit:$run/config.yaml"
python3 -m scaffolds.launch.frozen check --launch-commit "$commit" --experiment bottom_up --scaffold transformer
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source scaffolds/transformer/launchers/kennel_runtime.sh
python_cmd="scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
export CUDA_HOME="$(transformer_cuda_home "$python_cmd")"
export PATH="$CUDA_HOME/bin:$PATH"
export JAX_PLATFORMS=cuda
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
job_tmp="${SLURM_TMPDIR:-/tmp}/fm-continuous-icl-${SLURM_JOB_ID:-$$}"
mkdir -p "$job_tmp"
trap 'rm -rf "$job_tmp"' EXIT
export TMPDIR="$job_tmp"
cache_dir=".cache/bottom_up/continuous_icl_tests"
mkdir -p "$cache_dir"
gpu_tag=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | tr ' /' '__')
marker="$cache_dir/${commit}_${TRANSFORMER_CUDA_ENVIRONMENT}_${gpu_tag}.passed"
if [[ ! -f "$marker" ]]; then
  "$python_cmd" -m pytest -q -o "cache_dir=$job_tmp/pytest_cache" experiments/bottom_up/tests/test_continuous_icl.py
  touch "$marker"
fi
export CONTINUOUS_ICL_TESTED=1
exec "$python_cmd" -m experiments.bottom_up.run_continuous_icl "$run" "$commit"
