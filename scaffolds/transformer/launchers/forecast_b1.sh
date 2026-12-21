#!/usr/bin/env bash
# Source after the CUDA environment is selected, before initializing JAX.
export TRITON_PTXAS_PATH="${CUDA_HOME:?}/bin/ptxas" TRITON_PTXAS_BLACKWELL_PATH="$CUDA_HOME/bin/ptxas"
export EJKERNEL_TRITON_CACHE_DIR="$PWD/.cache/transformer/triton"
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_enable_command_buffer="
