#!/usr/bin/env bash
# GPU queue after Phase 2 (one GPU job at a time). Run from WSL via scripts/bg.sh.
set -u
run() { echo "=== $(date +%T) $*"; "$@" || echo "FAILED: $*"; }
DFM_LR=$(python scripts/pick_lr.py p2_tune_deepfm_lr3e-4 p2_tune_deepfm_lr1e-3 3e-4 1e-3)
echo "DeepFM lr from valid: $DFM_LR"

# ---- Phase 3: negative downsampling (rate 1.0 = p2_main_deepfm)
for r in 0.5 0.1 0.03; do
  run python -m bidcal.train.ctr_train --skip-existing --model deepfm --tag p3_ds_${r} --neg-rate $r \
      --seeds 0,1,2 --save-preds --lr "$DFM_LR"
done

# ---- Phase 5: bidding simulation (iPinYou season 2)
for a in 1458 3386 3358; do
  [ -f results/tables/p5_$a/summary.json ] || run python -m bidcal.bidding.experiments --advertiser $a
done

# ---- Phase 4: CVR / multi-task on Ali-CCP (test split only; no tuning on it)
M="python -m bidcal.train.mtl_train --eval test --skip-existing"
run $M --arch separate   --objective clicked --tag p4_naive          --seeds 0,1,2
run $M --arch shared_emb --objective entire  --tag p4_esmm           --seeds 0,1,2
run $M --arch shared_emb --objective clicked --tag p4_shared_clicked --seeds 0,1,2
run $M --arch separate   --objective entire  --tag p4_separate_entire --seeds 0,1,2
run $M --arch shared_bottom --objective entire --tag p4_sharedbottom --seeds 0
run $M --arch mmoe       --objective entire  --tag p4_mmoe           --seeds 0
run $M --arch separate   --objective clicked --tag p4_naive_frac0.1  --seeds 0,1,2 --train-frac 0.1
run $M --arch shared_emb --objective entire  --tag p4_esmm_frac0.1   --seeds 0,1,2 --train-frac 0.1

# ---- Phase 6: freshness
[ -f results/tables/p6_incremental.csv ] || run python -m bidcal.train.freshness
# ---- Phase 6: export + serving (CPU only; runs last so nothing else competes for CPU)
export CUDA_VISIBLE_DEVICES=-1
[ -f results/tables/p6_export_deepfm.json ] || run python -m bidcal.serving.export --ckpt p2_deepfm/seed0 --model deepfm --name deepfm
[ -f results/tables/p6_export_dcnv2.json ] || run python -m bidcal.serving.export --ckpt p2_dcnv2/seed0 --model dcnv2 --name dcnv2
run python -m bidcal.serving.latency
run python -m bidcal.serving.loadtest --workers 1 --qps 50,100,200,400,800,1600
run python -m bidcal.serving.loadtest --workers 4 --qps 50,100,200,400,800,1600
echo "=== queue_rest done $(date +%T)"
