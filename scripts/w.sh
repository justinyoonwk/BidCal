#!/usr/bin/env bash
# Foreground helper from Git Bash: bash scripts/w.sh python -c "..."
MSYS_NO_PATHCONV=1 exec wsl.exe -d Ubuntu-20.04 -- bash /mnt/c/Users/donggyu/Desktop/BidCal/scripts/run.sh "$@"
