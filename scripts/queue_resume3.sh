#!/usr/bin/env bash
# Restart after the second WSL VM crash (03:20). Idempotent: finished runs are skipped.
bash scripts/queue_rest.sh
bash scripts/queue_followup.sh
echo "=== resume3 done $(date +%T)"
