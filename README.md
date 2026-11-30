# BidCal

광고 CTR/CVR 예측, calibration, 입찰 시뮬레이션, 서빙까지 이어지는 end-to-end ML 시스템을 공개 데이터로 작게 재현하고 수치로 측정한 프로젝트다. 데모보다 측정, ablation, 실패 분석에 집중했다.

<!-- RESULTS_PENDING -->

## 문제 정의

| 질문 | Phase | 데이터 |
|---|---|---|
| 같은 feature 로직을 batch(Spark)와 Beam/서빙에서 똑같이 계산하는가 | 1 | Criteo 1TB 로그 7일 샘플 |
| 어떤 CTR 모델과 loss가 순위(AUC)와 확률(calibration)에 어떤 영향을 주는가 | 2 | Criteo |
| negative downsampling과 post-hoc calibration은 확률을 어떻게 바꾸고 고치는가 | 3 | Criteo |
| 클릭 샘플로만 학습한 CVR과 전체 공간 학습(ESMM)은 얼마나 다른가 | 4 | Ali-CCP |
| calibration 오차가 같은 예산에서 클릭, eCPC, 예산 소진에 어떻게 번지는가 | 5 | iPinYou season 2 |
| 모델이 오래되면 얼마나 나빠지는가, 서빙 비용 대비 AUC는 | 6 | Criteo |

## 구조

```
                    +-----------------------------+
 HF parquet ------> | Spark ingest (local[12])    | --> Iceberg criteo_raw (partition day)
 (7 days)           +-----------------------------+
                                  |
                    +-----------------------------+
                    | Spark vocab (train day 0-4) | --> Iceberg criteo_vocab
                    +-----------------------------+
                                  |
 criteo_spec.py --> | Spark features (native exprs)| --> Iceberg criteo_features --> manifest (snapshot id)
 (single spec)  \   +-----------------------------+                                    |
                 \                                                                     v
                  +-> Beam DirectRunner (transform_row) --skew check--      TF trainer (GPU, legacy Adam)
                  +-> FastAPI + ONNX Runtime (transform_row)                    |        |
                                                                              preds   SavedModel/ONNX
                                                                                |        |
                                               calibration analysis <-----------+        +--> latency, load test
 iPinYou logs --> CTR model --> auction replay (const / linear / pacing, error injection, censoring)
 Ali-CCP --> naive CVR / ESMM / shared-bottom / MMoE
```

## 재현 방법

```bash
# 1. 환경 (WSL2 Ubuntu, sudo 불필요)
bash scripts/setup_env.sh
# 2. 데이터
python scripts/download_criteo.py                       # HF criteo/CriteoClickLogs, 2.5GB
curl -L -o data/raw/aliccp/ali_ccp.zip https://huggingface.co/datasets/Jia-py/ERASE_Dataset/resolve/main/ali_ccp.zip
curl -L -o data/raw/ipinyou/ipinyou.contest.dataset.7z "https://www.dropbox.com/s/txz0ms0axqf7jrl/ipinyou.contest.dataset.7z?dl=1"
bash scripts/run.sh python scripts/prep_aliccp.py
bash scripts/run.sh python scripts/extract_ipinyou.py && bash scripts/run.sh python scripts/prep_ipinyou.py
# 3. Phase 1
bash scripts/run.sh python -m bidcal.pipeline.criteo_pipeline
bash scripts/run.sh python -m bidcal.pipeline.skew_check
bash scripts/run.sh python -m pytest tests/
# 4. Phase 2-6 (GPU 한 번에 하나)
bash scripts/run.sh bash scripts/queue_p2.sh
bash scripts/run.sh bash scripts/queue_rest.sh
bash scripts/run.sh python -m bidcal.calibration.analysis
# 5. 표
bash scripts/run.sh python scripts/make_tables.py p1 p2 p4 p5 p6
```
