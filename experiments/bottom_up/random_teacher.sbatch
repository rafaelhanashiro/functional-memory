#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=24G
#SBATCH --gres=gpu:a6000:1
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the study worktree}"
mode=$1
commit=$2
shift 2
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRANSFORMER_CLUSTER=kennel TRANSFORMER_GPU_TYPE=A6000 SHARED_TRANSFORMER_SOURCE_COMMIT="$commit"
source scaffolds/transformer/launchers/kennel_runtime.sh
py="scaffolds/transformer/$TRANSFORMER_ENVIRONMENT_DIR/bin/python"
lock_digest=$(sha256sum scaffolds/transformer/uv.lock | cut -c1-12)
local_env="/tmp/$(id -u)-fm-random-teacher-$lock_digest"
if [[ -O "$local_env" && ! -L "$local_env" && -f "$local_env/ready" ]]; then
  py="$local_env/env/bin/python"
fi
py="${RANDOM_TEACHER_PYTHON:-$py}"
export CUDA_HOME="$(transformer_cuda_home "$py")"
export PATH="$CUDA_HOME/bin:$PATH"
export JAX_PLATFORMS=cuda,cpu
export JAX_DEFAULT_MATMUL_PRECISION=highest NVIDIA_TF32_OVERRIDE=0
if [[ "$mode" == build ]]; then
  git diff --quiet "$commit" -- scaffolds/transformer
  exec "$py" -m scaffolds.transformer.data.corpora.random_teacher_v1.build "$@"
fi
[[ "$mode" == train ]]
python3 -m scaffolds.launch.frozen check --launch-commit "$commit" --experiment bottom_up --scaffold transformer
exec "$py" -m experiments.bottom_up.random_teacher "$1" "$commit"
