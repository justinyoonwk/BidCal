#!/usr/bin/env bash
# Serving measurements. Must run with nothing else on the machine (CPU contention invalidated
# the first attempt). CPU only.
export CUDA_VISIBLE_DEVICES=-1
run() { echo "=== $(date +%T) $*"; "$@" || echo "FAILED: $*"; }
[ -f results/tables/p6_export_deepfm.json ] || run python -m bidcal.serving.export --ckpt p2_deepfm/seed0 --model deepfm --name deepfm
[ -f results/tables/p6_export_dcnv2.json ] || run python -m bidcal.serving.export --ckpt p2_dcnv2/seed0 --model dcnv2 --name dcnv2
run python -m bidcal.serving.latency
run python -m bidcal.serving.loadtest --workers 1 --qps 50,100,200,400,800 --seconds 10
run python -m bidcal.serving.loadtest --workers 4 --qps 100,200,400,800,1600 --seconds 10
echo "=== serving done $(date +%T)"
