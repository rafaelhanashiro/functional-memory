#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --gres=gpu:a6000:1
#SBATCH --mem=8G
#SBATCH --time=00:15:00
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
"$python_cmd" -m pytest -q experiments/bottom_up/tests/test_fixed_scores.py
export FIXED_SCORES_TESTED=1
exec "$python_cmd" -m experiments.bottom_up.run_fixed_scores "$run" "$commit"
