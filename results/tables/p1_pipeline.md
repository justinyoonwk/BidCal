## Phase 1 pipeline (local Spark local[12], WSL2, data on /mnt/c)

| stage | rows | seconds | rows/s |
|---|---|---|---|
| spark ingest | 42,285,050 | 250.0 | 169,128 |
| spark vocab | 29,690,315 | 45.1 | 658,567 |
| spark features | 42,285,050 | 235.7 | 179,402 |
| spark export | 42,285,050 | 1.3 | 33,565,852 |
| beam features (DirectRunner(multi_processing), 8 workers, day6_one_file) | 1,600,746 | 138.8 | 11,536 |

Skew check (Spark vs Beam, day 6, pmod(row_key,100)==0): joined 71,615 rows, id mismatches 0, label mismatches 0, max |dense diff| 0.0, rows fully equal 71,615
