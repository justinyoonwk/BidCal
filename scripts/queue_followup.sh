#!/usr/bin/env bash
# Re-run Phase 5 for advertisers that ran before the calibrated-baseline change.
for a in 1458 3386; do
  mv results/tables/p5_$a results/tables/p5_${a}_v1_uncalibrated_baseline 2>/dev/null
  echo "=== $(date +%T) p5 rerun $a"; python -m bidcal.bidding.experiments --advertiser $a || echo "FAILED: p5 $a"
done
echo "=== followup done $(date +%T)"
