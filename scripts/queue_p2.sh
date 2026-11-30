#!/usr/bin/env bash
# Phase 2 experiment queue. Runs strictly one GPU job at a time.
# Launch from Git Bash: bash scripts/bg.sh queue_p2 bash scripts/queue_p2.sh
set -u
T="python -m bidcal.train.ctr_train --skip-existing"
run() { echo "=== $(date +%T) $*"; $T "$@" || echo "FAILED: $*"; }

# --- learning-rate check on valid only (seed 0); test is not used for this choice
run --model lr --tag p2_tune_lr_lr1e-3 --lr 1e-3 --eval-days 5
run --model lr --tag p2_tune_lr_lr5e-3 --lr 5e-3 --eval-days 5
run --model deepfm --tag p2_tune_deepfm_lr3e-4 --lr 3e-4 --eval-days 5
run --model deepfm --tag p2_tune_deepfm_lr1e-3 --lr 1e-3 --eval-days 5

# --- main comparison: full train days 0-4, 3 seeds, preds saved, bootstrap CI on test
LR_LR=$(python scripts/pick_lr.py p2_tune_lr_lr1e-3 p2_tune_lr_lr5e-3 1e-3 5e-3)
DFM_LR=$(python scripts/pick_lr.py p2_tune_deepfm_lr3e-4 p2_tune_deepfm_lr1e-3 3e-4 1e-3)
echo "chosen lr: LR=$LR_LR DeepFM/DCN=$DFM_LR"
run --model lr --tag p2_main_lr --lr "$LR_LR" --seeds 0,1,2 --save-preds --n-boot 200
run --model deepfm --tag p2_main_deepfm --lr "$DFM_LR" --seeds 0,1,2 --save-preds --n-boot 200 --save-model p2_deepfm
run --model dcnv2 --tag p2_main_dcnv2 --lr "$DFM_LR" --seeds 0,1,2 --save-preds --n-boot 200 --save-model p2_dcnv2

# --- ablations (seed 0, single seed; train-frac 0.5 to fit the time budget)
for d in 4 8 32; do
  run --model deepfm --tag p2_abl_dim${d} --dim $d --train-frac 0.5 --lr "$DFM_LR"
done
run --model deepfm --tag p2_abl_dim16 --dim 16 --train-frac 0.5 --lr "$DFM_LR"
for c in 0 1 2 4; do
  run --model dcnv2 --tag p2_abl_cross${c} --n-cross $c --train-frac 0.5 --lr "$DFM_LR"
done
run --model dcnv2 --tag p2_abl_cross3 --n-cross 3 --train-frac 0.5 --lr "$DFM_LR"
for b in 12 14 16 20; do
  run --model deepfm --tag p2_abl_hash${b} --buckets $((1 << b)) --train-frac 0.5 --lr "$DFM_LR"
done
run --model deepfm --tag p2_abl_hash18 --buckets $((1 << 18)) --train-frac 0.5 --lr "$DFM_LR"

# --- loss design (DeepFM, full data, seed 0, preds saved for calibration analysis)
run --model deepfm --tag p2_loss_wbce5 --loss wbce --pos-weight 5 --save-preds --lr "$DFM_LR"
run --model deepfm --tag p2_loss_wbce30 --loss wbce --pos-weight 30 --save-preds --lr "$DFM_LR"
run --model deepfm --tag p2_loss_focal1 --loss focal --gamma 1 --save-preds --lr "$DFM_LR"
run --model deepfm --tag p2_loss_focal2 --loss focal --gamma 2 --save-preds --lr "$DFM_LR"
echo "=== queue done $(date +%T)"
