#!/usr/bin/env bash
# Run from Windows Git Bash. Launches a long job in WSL with nohup; the wsl.exe process stays
# alive for the whole job, so the WSL VM is not shut down underneath it.
# Usage: bash scripts/bg.sh <name> <command...>   -> logs/<name>.log
name="$1"; shift
cd "$(dirname "$0")/.."
MSYS_NO_PATHCONV=1 nohup wsl.exe -d Ubuntu-20.04 -- bash /mnt/c/Users/donggyu/Desktop/BidCal/scripts/run.sh "$@" > "logs/${name}.log" 2>&1 &
echo "started $name pid=$!"
