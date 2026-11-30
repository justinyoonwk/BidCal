#!/usr/bin/env bash
# Run a command inside the WSL experiment environment.
# Usage (from Windows Git Bash): wsl.exe -d Ubuntu-20.04 -- bash /mnt/c/Users/donggyu/Desktop/BidCal/scripts/run.sh python -m ...
set -e
ulimit -c 0   # a crashed TF process once wrote a 15GB dump to C: via wsl-capture-crash
cd "$(dirname "$0")/.."
source "$HOME/bidcal_env/bin/activate"
export JAVA_HOME="$HOME/bidcal_tools/jdk"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export TF_CPP_MIN_LOG_LEVEL=2
# TF 2.15 pip wheels resolve libdevice via a broken relative path; point XLA at it explicitly
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$HOME/bidcal_env/lib/python3.10/site-packages/nvidia/cuda_nvcc"
export PYTHONUNBUFFERED=1
exec "$@"
