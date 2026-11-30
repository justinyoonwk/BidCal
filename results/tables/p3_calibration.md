# Phase 3: calibration and negative downsampling

All numbers: Criteo test day 6 (7,204,072 rows), models trained on days 0-4, calibrators fitted on valid day 5. DeepFM, 1 epoch.

## Negative downsampling (mean ± std over seeds)

corrected = q = p / (p + (1 - p) / w)

| neg rate w | seeds | train rows | train s | AUC | logloss raw | logloss corrected | NE corrected | ECE raw | ECE corrected | calib raw | calib corrected |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 29,690,315 | 87 | 0.7795 ± 0.0002 | 0.1226 ± 0.0003 | 0.1226 ± 0.0003 | 0.8734 ± 0.0018 | 0.0025 ± 0.0021 | 0.0025 ± 0.0021 | 0.945 ± 0.092 | 0.945 ± 0.092 |
| 0.5 | 3 | 15,325,797 | 47 | 0.7793 ± 0.0002 | 0.1295 ± 0.0011 | 0.1226 ± 0.0001 | 0.8730 ± 0.0005 | 0.0239 ± 0.0021 | 0.0020 ± 0.0005 | 1.755 ± 0.066 | 0.949 ± 0.040 |
| 0.1 | 3 | 3,833,766 | 12 | 0.7773 ± 0.0003 | 0.2808 ± 0.0041 | 0.1229 ± 0.0000 | 0.8754 ± 0.0003 | 0.1788 ± 0.0038 | 0.0013 ± 0.0005 | 6.652 ± 0.119 | 1.039 ± 0.016 |
| 0.03 | 3 | 1,822,877 | 6 | 0.7727 ± 0.0005 | 0.6052 ± 0.0135 | 0.1237 ± 0.0001 | 0.8808 ± 0.0004 | 0.3815 ± 0.0071 | 0.0009 ± 0.0003 | 13.058 ± 0.225 | 1.010 ± 0.033 |


## Post-hoc calibration (fit on valid, test metrics; ECE 95% CI from 50 Poisson bootstrap replicates; seed 0)

| base model | calibration | AUC | logloss | ECE | calib (pred/actual) |
|---|---|---|---|---|---|
| DeepFM BCE | none | 0.7797 | 0.12291 | 0.00483 [0.00468, 0.00490] | 0.847 |
| DeepFM BCE | platt | 0.7797 | 0.12244 | 0.00181 [0.00174, 0.00196] | 1.057 |
| DeepFM BCE | temperature | 0.7797 | 0.12244 | 0.00183 [0.00176, 0.00198] | 1.058 |
| DeepFM BCE | isotonic | 0.7797 | 0.12244 | 0.00181 [0.00174, 0.00196] | 1.057 |
| DeepFM BCE, neg rate 0.1 (uncorrected) | none | 0.7773 | 0.27663 | 0.17506 [0.17497, 0.17523] | 6.533 |
| DeepFM BCE, neg rate 0.1 (uncorrected) | downsample formula | 0.7773 | 0.12285 | 0.00069 [0.00065, 0.00083] | 1.021 |
| DeepFM BCE, neg rate 0.1 (uncorrected) | platt | 0.7773 | 0.12291 | 0.00192 [0.00185, 0.00206] | 1.061 |
| DeepFM BCE, neg rate 0.1 (uncorrected) | temperature | 0.7773 | 0.21098 | 0.08581 [0.08572, 0.08596] | 3.655 |
| DeepFM BCE, neg rate 0.1 (uncorrected) | isotonic | 0.7773 | 0.12293 | 0.00192 [0.00185, 0.00206] | 1.061 |
| DeepFM weighted BCE (pos x5) | none | 0.78 | 0.18016 | 0.08978 [0.08968, 0.08994] | 3.838 |
| DeepFM weighted BCE (pos x5) | downsample formula | 0.78 | 0.12234 | 0.00062 [0.00050, 0.00070] | 0.98 |
| DeepFM weighted BCE (pos x5) | platt | 0.78 | 0.1224 | 0.00183 [0.00176, 0.00199] | 1.058 |
| DeepFM weighted BCE (pos x5) | temperature | 0.78 | 0.13936 | 0.02921 [0.02913, 0.02932] | 1.754 |
| DeepFM weighted BCE (pos x5) | isotonic | 0.78 | 0.1224 | 0.00183 [0.00176, 0.00198] | 1.058 |
| DeepFM weighted BCE (pos x30) | none | 0.7796 | 0.54397 | 0.35008 [0.34996, 0.35028] | 12.065 |
| DeepFM weighted BCE (pos x30) | downsample formula | 0.7796 | 0.12253 | 0.00124 [0.00116, 0.00134] | 0.963 |
| DeepFM weighted BCE (pos x30) | platt | 0.7796 | 0.12256 | 0.00187 [0.00179, 0.00202] | 1.059 |
| DeepFM weighted BCE (pos x30) | temperature | 0.7796 | 0.54248 | 0.34191 [0.34179, 0.34212] | 11.807 |
| DeepFM weighted BCE (pos x30) | isotonic | 0.7795 | 0.12256 | 0.00187 [0.00180, 0.00202] | 1.059 |
| DeepFM focal (gamma 2) | none | 0.779 | 0.2465 | 0.15722 [0.15714, 0.15738] | 5.969 |
| DeepFM focal (gamma 2) | platt | 0.779 | 0.12258 | 0.00186 [0.00179, 0.00201] | 1.059 |
| DeepFM focal (gamma 2) | temperature | 0.779 | 0.12258 | 0.00193 [0.00186, 0.00208] | 1.061 |
| DeepFM focal (gamma 2) | isotonic | 0.779 | 0.12258 | 0.00185 [0.00178, 0.00201] | 1.059 |


## Seed variance of calibration (DeepFM BCE, 3 seeds, test; calibrators fitted on each seed's valid predictions)

| seed | calib raw | calib platt | calib temperature | calib isotonic | ECE raw | ECE platt | ECE temperature | ECE isotonic | AUC raw | AUC isotonic |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.847 | 1.057 | 1.058 | 1.057 | 0.00483 | 0.00181 | 0.00183 | 0.00181 | 0.7797 | 0.7797 |
| 1 | 1.029 | 1.055 | 1.058 | 1.055 | 0.00099 | 0.00173 | 0.00183 | 0.00173 | 0.7793 | 0.7792 |
| 2 | 0.959 | 1.049 | 1.060 | 1.049 | 0.00160 | 0.00155 | 0.00190 | 0.00155 | 0.7794 | 0.7794 |
| std | 0.092 | 0.004 | 0.001 | 0.004 | 0.00207 | 0.00013 | 0.00004 | 0.00013 | | |


## Segment calibration (DeepFM BCE seed 0, test; top values of selected fields; sorted by |log calib|)

| segment | test n | CTR | AUC in seg | calib raw | calib global Platt | calib segment Platt | ECE raw | ECE global Platt | ECE segment Platt |
|---|---|---|---|---|---|---|---|---|---|
| C13=e07cc34d | 451,039 | 0.0132 | 0.7742 | 0.706 | 0.966 | 1.065 | 0.0039 | 0.0007 | 0.0009 |
| C26=e1be5ef2 | 1,666,528 | 0.0199 | 0.7502 | 0.719 | 0.956 | 1.081 | 0.0056 | 0.0009 | 0.0016 |
| C19=cc7a7d35 | 1,720,109 | 0.0228 | 0.7720 | 0.759 | 0.979 | 1.079 | 0.0055 | 0.0006 | 0.0018 |
| C20=156cbe87 | 1,720,133 | 0.0228 | 0.7720 | 0.759 | 0.979 | 1.079 | 0.0055 | 0.0006 | 0.0018 |
| C19=0a1d513f | 273,426 | 0.0112 | 0.7783 | 0.781 | 1.069 | 1.131 | 0.0024 | 0.0009 | 0.0015 |
| C14=be4ee537 | 3,101,292 | 0.0266 | 0.7748 | 0.808 | 1.026 | 1.069 | 0.0051 | 0.0007 | 0.0018 |
| C16=4cdc3efa | 3,139,572 | 0.0268 | 0.7754 | 0.808 | 1.026 | 1.068 | 0.0051 | 0.0007 | 0.0018 |
| C17=d20856aa | 2,932,307 | 0.0267 | 0.7724 | 0.809 | 1.028 | 1.071 | 0.0051 | 0.0008 | 0.0019 |
| C13=f4fc3c5e | 683,632 | 0.0288 | 0.7763 | 0.818 | 1.034 | 1.042 | 0.0052 | 0.0010 | 0.0012 |
| C25=cdc3217e | 346,820 | 0.0223 | 0.7750 | 0.823 | 1.061 | 1.038 | 0.0039 | 0.0015 | 0.0009 |
| C9=e25a4c11 | 540,115 | 0.0216 | 0.7805 | 0.827 | 1.066 | 1.047 | 0.0037 | 0.0014 | 0.0010 |
| C16=2514f91d | 131,301 | 0.0311 | 0.7912 | 0.827 | 1.032 | 1.060 | 0.0054 | 0.0010 | 0.0019 |
| C14=521d9fcb | 419,467 | 0.0341 | 0.7845 | 0.829 | 1.032 | 1.022 | 0.0058 | 0.0019 | 0.0011 |
| C25=991321ea | 951,780 | 0.0285 | 0.7846 | 0.832 | 1.047 | 1.049 | 0.0048 | 0.0013 | 0.0014 |
| C26=ed10571d | 795,779 | 0.0317 | 0.7652 | 0.837 | 1.054 | 1.074 | 0.0052 | 0.0018 | 0.0023 |
