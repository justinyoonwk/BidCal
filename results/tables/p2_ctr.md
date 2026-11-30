# Phase 2: CTR models on Criteo (train days 0-4, valid day 5, test day 6)

## Learning-rate check (seed 0, valid day 5 only; test not used)

| run | valid AUC | valid logloss |
|---|---|---|
| p2_tune_deepfm_lr1e-3 | 0.7742 | 0.13037 |
| p2_tune_deepfm_lr3e-4 | 0.7778 | 0.13036 |
| p2_tune_lr_lr1e-3 | 0.7669 | 0.13125 |
| p2_tune_lr_lr5e-3 | 0.7511 | 0.13585 |


## Main comparison (mean ± std over seeds; CI = 200 Poisson bootstrap reps of the test day, seed 0)

| model | seeds | params | train samples/s | train s | test AUC | AUC 95% CI (seed 0) | logloss | NE | ECE | calib |
|---|---|---|---|---|---|---|---|---|---|---|
| dcnv2 | 3 | 43,702,480 | 302,566 | 98 | 0.7799 ± 0.0002 | [0.7790, 0.7808] | 0.12254 ± 0.00024 | 0.8728 ± 0.0017 | 0.00253 ± 0.00203 | 0.944 ± 0.095 |
| deepfm | 3 | 45,096,565 | 343,100 | 87 | 0.7795 ± 0.0002 | [0.7787, 0.7805] | 0.12261 ± 0.00025 | 0.8734 ± 0.0018 | 0.00247 ± 0.00207 | 0.945 ± 0.092 |
| lr | 3 | 2,619,154 | 854,747 | 35 | 0.7687 ± 0.0006 | [0.7679, 0.7697] | 0.12402 ± 0.00008 | 0.8834 ± 0.0005 | 0.00093 ± 0.00046 | 1.014 ± 0.028 |


## Paired bootstrap differences (seed 0 predictions, same resampled rows, 200 reps)

| comparison | dAUC 95% CI | dlogloss 95% CI |
|---|---|---|
| deepfm - lr | [0.0104, 0.0111] | [-0.00113, -0.00104] |
| dcnv2 - lr | [0.0107, 0.0113] | [-0.00121, -0.00113] |
| dcnv2 - deepfm | [0.0001, 0.0004] | [-0.00011, -0.00006] |


## Ablations (50% of train days 0-4, single seed 0)


### DeepFM embedding size

| embedding dim | params | valid AUC | test AUC | test logloss | test ECE | train samples/s |
|---|---|---|---|---|---|---|
| 4 | 13,479,697 | 0.7712 | 0.7731 | 0.12345 | 0.00225 | 488,886 |
| 8 | 24,018,653 | 0.7721 | 0.7737 | 0.12335 | 0.00217 | 428,547 |
| 16 | 45,096,565 | 0.7725 | 0.7744 | 0.12327 | 0.00233 | 320,625 |
| 32 | 87,252,389 | 0.7731 | 0.7749 | 0.12316 | 0.00203 | 209,677 |


### DCN-v2 cross layers

| cross layers | params | valid AUC | test AUC | test logloss | test ECE | train samples/s |
|---|---|---|---|---|---|---|
| 0 | 42,483,262 | 0.7706 | 0.7726 | 0.12353 | 0.00230 | 351,570 |
| 1 | 42,889,668 | 0.7711 | 0.7730 | 0.12349 | 0.00263 | 329,335 |
| 2 | 43,296,074 | 0.7718 | 0.7737 | 0.12338 | 0.00249 | 306,893 |
| 3 | 43,702,480 | 0.7720 | 0.7739 | 0.12337 | 0.00275 | 297,928 |
| 4 | 44,108,886 | 0.7732 | 0.7751 | 0.12316 | 0.00236 | 279,818 |


### DeepFM hash buckets

| hash bucket cap B | params | valid AUC | test AUC | test logloss | test ECE | train samples/s |
|---|---|---|---|---|---|---|
| 2^12 | 1,855,093 | 0.7688 | 0.7709 | 0.12376 | 0.00212 | 626,057 |
| 2^14 | 5,267,061 | 0.7715 | 0.7734 | 0.12342 | 0.00229 | 601,224 |
| 2^16 | 16,129,653 | 0.7723 | 0.7741 | 0.12330 | 0.00214 | 511,836 |
| 2^18 | 45,096,565 | 0.7725 | 0.7745 | 0.12326 | 0.00227 | 336,914 |
| 2^20 | 67,378,805 | 0.7724 | 0.7742 | 0.12329 | 0.00221 | 269,041 |


## Loss design (DeepFM, full train, seed 0)

| loss | test AUC | logloss | ECE | calib |
|---|---|---|---|---|
| BCE (p2_main_deepfm seed 0) | 0.7797 | 0.12291 | 0.00483 | 0.847 |
| focal1 | 0.7798 | 0.16527 | 0.07363 | 3.327 |
| focal2 | 0.7790 | 0.24650 | 0.15722 | 5.969 |
| wbce30 | 0.7796 | 0.54397 | 0.35008 | 12.065 |
| wbce5 | 0.7800 | 0.18016 | 0.08978 | 3.838 |
