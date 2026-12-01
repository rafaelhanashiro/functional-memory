#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
set -euo pipefail
cd "${1:?frozen worktree}"
python3 scaffolds/launch/frozen.py check --launch-commit "${2:?launch commit}" --experiment transformer_pp --scaffold transformer
run="${3:?run directory}"
parent="${4:?parent run directory}"
export PYTHONPATH="$PWD" JAX_PLATFORMS=cuda OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false WANDB_MODE=disabled
source scaffolds/transformer/launchers/kennel_runtime.sh
py="$PWD/scaffolds/transformer/.venv/bin/python"
CUDA_HOME="$(transformer_cuda_home "$py")"
export CUDA_HOME TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas" TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"
TMPDIR="$(mktemp -d "/tmp/static-predictions.${SLURM_JOB_ID}.XXXXXX")"
export TMPDIR JAX_COMPILATION_CACHE_DIR="$PWD/.cache/transformer_pp/jax" XDG_CACHE_HOME="$PWD/.cache/transformer_pp/xdg"
trap 'rm -rf -- "$TMPDIR"' EXIT
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader
"$py" -m experiments.transformer_pp.evaluate_static_first_token_predictions "$run" "$parent"
