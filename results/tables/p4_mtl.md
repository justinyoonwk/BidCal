# Phase 4: CVR and multi-task on Ali-CCP (provided train/test split; test only)

cvr(clicked) = pCVR vs purchase on clicked test impressions; ctcvr = pCTR x pCVR vs click&purchase on all test impressions. mean ± std over seeds.

| run | arch | CVR objective | train frac | seeds | CTR AUC | CVR AUC (clicked) | CTCVR AUC | CTCVR logloss | CTCVR calib | CVR calib (clicked) | mean pCVR clicked / unclicked | samples/s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p4_esmm | shared_emb | entire | 1.0 | 3 | 0.6285 ± 0.0003 | 0.6618 ± 0.0054 | 0.6424 ± 0.0018 | 0.002131 ± 0.000062 | 2.074 ± 0.485 | 1.603 ± 0.324 | 0.0089 / 0.0099 | 374,221 |
| p4_esmm_frac0.1 | shared_emb | entire | 0.1 | 3 | 0.6025 ± 0.0009 | 0.6266 ± 0.0020 | 0.5978 ± 0.0084 | 0.002062 ± 0.000041 | 1.274 ± 0.695 | 1.108 ± 0.456 | 0.0061 / 0.0067 | 106,218 |
| p4_mmoe | mmoe | entire | 1.0 | 1 | 0.6284 | 0.6547 | 0.6376 | 0.002097 | 1.882 | 1.457 | 0.0080 / 0.0087 | 267,674 |
| p4_naive | separate | clicked | 1.0 | 3 | 0.6286 ± 0.0002 | 0.6509 ± 0.0050 | 0.6397 ± 0.0017 | 0.002120 ± 0.000050 | 2.062 ± 0.376 | 1.655 ± 0.255 | 0.0091 / 0.0098 | 271,686 |
| p4_naive_frac0.1 | separate | clicked | 0.1 | 3 | 0.6031 ± 0.0003 | 0.6085 ± 0.0018 | 0.5972 ± 0.0039 | 0.002114 ± 0.000054 | 1.696 ± 0.805 | 1.502 ± 0.545 | 0.0083 / 0.0086 | 97,870 |
| p4_separate_entire | separate | entire | 1.0 | 3 | 0.6286 ± 0.0003 | 0.6485 ± 0.0059 | 0.6411 ± 0.0023 | 0.002155 ± 0.000071 | 2.277 ± 0.512 | 1.796 ± 0.289 | 0.0099 / 0.0103 | 256,348 |
| p4_shared_clicked | shared_emb | clicked | 1.0 | 3 | 0.6266 ± 0.0001 | 0.6601 ± 0.0097 | 0.6428 ± 0.0030 | 0.002138 ± 0.000085 | 2.181 ± 0.577 | 1.712 ± 0.334 | 0.0095 / 0.0103 | 381,860 |
| p4_sharedbottom | shared_bottom | entire | 1.0 | 1 | 0.6293 | 0.6694 | 0.6459 | 0.002040 | 1.505 | 1.186 | 0.0066 / 0.0072 | 325,186 |
