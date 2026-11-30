#!/usr/bin/env bash
# Run a command inside the WSL experiment environment.
# Usage (from Windows Git Bash): wsl.exe -d Ubuntu-20.04 -- bash /mnt/c/Users/donggyu/Desktop/BidCal/scripts/run.sh python -m ...
set -e
cd "$(dirname "$0")/.."
source "$HOME/bidcal_env/bin/activate"
export JAVA_HOME="$HOME/bidcal_tools/jdk"
export PATH="$JAVA_HOME/bin:$PATH"
export PYTHONPATH="$PWD/src:$PYTHONPATH"
export TF_CPP_MIN_LOG_LEVEL=2
export PYTHONUNBUFFERED=1
exec "$@"
