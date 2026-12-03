#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:a6000:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the worktree root}"
run="${1:?Expected an experiments/bottom_up/runs directory}"
commit="${2:?Expected the launch commit}"
git cat-file -e "$commit:$run/config.yaml"
mkdir -p "$run/.runtime"
exec 9>"$run/.runtime/bit_pattern_games.lock"
flock -n 9 || { echo "An allocation is already executing $run" >&2; exit 1; }
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export TRANSFORMER_CLUSTER=kennel TRANSFORMER_GPU_TYPE=A6000 SHARED_TRANSFORMER_SOURCE_COMMIT="$commit"
source scaffolds/transformer/launchers/kennel_runtime.sh
py="scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
export CUDA_HOME="$(transformer_cuda_home "$py")"
export PATH="$CUDA_HOME/bin:$PATH" JAX_PLATFORMS=cuda,cpu
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
python3 -m scaffolds.launch.frozen check --launch-commit "$commit" --experiment bottom_up --scaffold transformer
status=0
"$py" -m experiments.bottom_up.run_bit_pattern_games "$run" "$commit" || status=$?
# The worker has closed its model and W&B handles and finished writing its log.
"$py" -m scaffolds.launch.finalize --run "$run" --exit-code "$status"
exit "$status"
