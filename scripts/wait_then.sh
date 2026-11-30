#!/usr/bin/env bash
# Usage: bash scripts/wait_then.sh <pid> <command...>   (waits for a WSL pid to exit)
pid="$1"; shift
while kill -0 "$pid" 2>/dev/null; do sleep 30; done
echo "pid $pid finished $(date +%T)"
exec "$@"
