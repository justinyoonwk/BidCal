## Phase 1 pipeline (local Spark local[12], WSL2, data on /mnt/c)

| stage | rows | seconds | rows/s |
|---|---|---|---|
| ingest | 42,285,050 | 250.0 | 169,128 |
| vocab | 29,690,315 | 45.1 | 658,567 |
| features | 42,285,050 | 235.7 | 179,402 |
| export | 42,285,050 | 1.3 | 33,565,852 |
| beam (DirectRunner, skew sample) | 71,615 | 8.0 | 8,935 |

Skew check (Spark vs Beam, day 6, pmod(row_key,100)==0): joined 71,615 rows, id mismatches 0, label mismatches 0, max |dense diff| 0.0, rows fully equal 71,615
