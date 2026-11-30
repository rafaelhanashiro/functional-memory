#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
set -euo pipefail

ROOT=${1:?experiment worktree}
COMMIT=${2:?frozen execution commit}
RUN=${3:?registered run directory}
PARENT=${4:?parent run directory}
cd "$ROOT"
python3 scaffolds/launch/frozen.py check --launch-commit "$COMMIT" --experiment transformer_pp --scaffold transformer
git cat-file -e "$COMMIT:$RUN/config.yaml"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cuda OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
source scaffolds/transformer/launchers/kennel_runtime.sh
PYTHON="$ROOT/scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
CUDA_HOME="$(transformer_cuda_home "$PYTHON")"
export CUDA_HOME TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas" TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"
REPLAY_TMP="$(mktemp -d "${SLURM_TMPDIR:-/tmp}/static-rows-${SLURM_JOB_ID}.XXXXXX")"
export TMPDIR="$REPLAY_TMP"
trap 'rm -rf -- "$REPLAY_TMP"' EXIT
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader
"$PYTHON" -m experiments.transformer_pp.evaluate_static_spike_rows --run "$RUN" --parent "$PARENT"
