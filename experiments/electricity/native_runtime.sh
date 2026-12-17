# Sourced from a one-GPU Slurm allocation in this worktree.
export TRANSFORMER_CUDA_ENVIRONMENT=native_fla_cuda13 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OPENBLAS_CORETYPE=Haswell
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 FLA_CACHE_RESULTS=1
python_cmd="$PWD/scaffolds/transformer/native_fla/.venv/bin/python"
CUDA_HOME=$("$python_cmd" -c 'import sysconfig; print(sysconfig.get_path("purelib")+"/nvidia/cu13")')
test -x "$CUDA_HOME/bin/ptxas"
export CUDA_HOME TRITON_PTXAS_PATH="$CUDA_HOME/bin/ptxas" TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
export TRITON_CACHE_DIR="$PWD/.cache/electricity/native_fla/${gpu// /_}"
mkdir -p "$TRITON_CACHE_DIR"
nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version --format=csv
