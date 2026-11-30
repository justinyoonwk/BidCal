#!/usr/bin/env bash
# Sequential chain after the WSL VM crash (02:04): never two memory-heavy jobs at once.
echo "=== $(date +%T) p3 analysis"; python -m bidcal.calibration.analysis > logs/p3_analysis.log 2>&1 || echo "FAILED: p3 analysis"
bash scripts/queue_rest.sh
bash scripts/queue_followup.sh
echo "=== resume2 done $(date +%T)"
