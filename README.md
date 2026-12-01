# BidCal

광고 CTR/CVR 예측, calibration, 입찰 시뮬레이션, 서빙까지 이어지는 end-to-end ML 시스템을 공개 데이터로 작게 재현하고 수치로 측정한 프로젝트다. 데모보다 측정, ablation, 실패 분석에 집중했다.

모든 실험은 로컬 한 대(WSL2 Ubuntu 20.04, RTX 3090 1개, 16 logical CPU, 메모리 한도 15GB)에서 돌렸다. GCP 등 유료 클라우드는 쓰지 않았다. 표는 모두 `scripts/make_tables.py`가 `results/`의 실행 결과 JSON/CSV에서 생성하며, 아래 수치는 그 표에서 옮겼다. 입찰 결과는 로그 replay 시뮬레이션이다.

## 결과 요약

| Phase | 질문 | 결과 (측정값) | 표 |
|---|---|---|---|
| 1 | Spark와 Beam의 feature가 같은가 | 71,615행 비교, id 불일치 0, dense 최대 차이 0.0. Spark 4,230만 행 ingest 169k rows/s, feature 179k rows/s. Beam DirectRunner 11.5k rows/s | `results/tables/p1_pipeline.md` |
| 2 | 모델 비교 (seed 3개) | test AUC: LR 0.7687, DeepFM 0.7795, DCN-v2 0.7799. DeepFM-LR paired 95% CI [0.0104, 0.0111], DCN-v2-DeepFM [0.0001, 0.0004]로 seed std 수준 | `results/tables/p2_ctr.md` |
| 2 | loss 설계 | AUC는 모두 약 0.780인데 calib(예측/실제)은 BCE 0.85, focal γ2 5.97, pos×30 12.07 | 같은 표 |
| 3 | downsampling | neg rate 0.1: 학습 시간 87s -> 12s, AUC -0.0022, calib 6.65 -> 보정식 후 1.04 | `results/tables/p3_calibration.md` |
| 3 | post-hoc calibration | temperature는 덧셈 이동을 못 고침(ds 0.1에서 calib 3.66). 알려진 이동은 보정식이 Platt보다 ECE가 낮음(0.00069 vs 0.0019). Platt은 seed 간 calib std를 0.092 -> 0.004로 줄임 | 같은 표 |
| 4 | naive CVR vs ESMM | CVR AUC 0.6509 -> 0.6618 (+0.011, 10% 데이터에서 +0.018). 2x2 분해 결과 개선은 embedding 공유에서 나오고, 전체 공간 목적함수만으로는 변화 없음 | `results/tables/p4_mtl.md` |
| 5 | calibration 오차와 입찰 (시뮬레이션) | 1458, 예산 1/8, pacing 없음: pCTR ×1 215 클릭 -> ×2 162, ×4 137, 예산 소진 시점 40% -> 22%. pacing 사용 시 ×0.25~×4 모두 449~455 클릭 | `results/tables/p5_bidding.md` |
| 5 | censoring | 이긴 경매만으로 학습하면 비싼 가격 4분위 calib 0.99 -> 0.76 (3386), 시장가 CDF는 naive 0.56 vs 실제 0.34, Kaplan-Meier 0.34 | 같은 표 |
| 6 | freshness | 모델 나이 하루당 AUC 약 -0.0009. warm-start가 재학습보다 AUC +0.0004~0.0009, 시간 1/5 (seed 1개) | `results/tables/p6_freshness_serving.md` |
| 6 | 서빙 | ONNX fp32 batch 1 0.042ms (TF SavedModel 1.07ms). raw 행 포함 0.21ms. API 400 QPS: 1 worker p50 2.7ms / p99 8.0ms, 4 worker(서버 TCP_NODELAY) p50 2.5ms / p99 5.8ms. 800 QPS에서는 둘 다 포화. DCN-v2 int8은 calib 0.85 -> 1.56으로 깨짐 | 같은 표 |

### 그림

- `results/figures/p3_reliability.png`: downsampling, loss별 reliability diagram
- `results/figures/p5_injection_clicks.png`: pCTR 배율 주입에 따른 클릭 (static linear vs pacing, 광고주 3개)
- `results/figures/p5_censoring_price_cdf.png`: 시장가 CDF, 전체 로그 vs 이긴 경매만 vs Kaplan-Meier
- `results/figures/p6_staleness.png`: 모델 나이별 AUC 차이
- `results/figures/p6_cost_curve.png`: 지연/파라미터 수 vs AUC

![injection](results/figures/p5_injection_clicks.png)
![cost](results/figures/p6_cost_curve.png)

## 핵심 관찰

1. **순위와 확률은 따로 움직인다.** loss와 downsampling을 바꾼 DeepFM들은 AUC가 0.001 안에서 같지만 calib은 0.85에서 13까지 퍼진다. 입찰가가 pCTR에 비례하는 한 이 차이는 그대로 지출 차이가 된다.
2. **원인을 아는 이동은 식으로, 모르는 이동은 데이터로 보정한다.** downsampling과 class weight는 logit에 상수를 더하는 이동이라 식 하나로 정확히 되돌아간다. Platt은 valid 날의 base rate까지 같이 학습해 test에 옮긴다(day 5 CTR 0.0340, day 6 0.0316 -> calib 약 1.05).
3. **pacing은 전역 calibration 오차를 흡수하지만 segment 오차와 순간 소진은 못 막는다.** 1458에서 ×4 오차도 pacing이 흡수했지만, 3358에서 ×4는 첫 시간 slot에서 예산을 다 썼다(57 클릭 vs 206). segment별 반대 방향 오차는 AUC 자체를 떨어뜨린다(3386: 0.7725 -> 0.7448).
4. **ESMM의 이득은 이 데이터에서 sparsity 쪽이다.** SSB 효과는 클릭된 샘플만 라벨이 있는 평가로는 보이지 않는다.
5. **서빙 지연의 대부분은 모델 밖에 있었다.** batch 1에서 모델은 0.04ms, feature 변환 0.17ms, HTTP 왕복 약 1.3ms다. uvicorn multi-worker의 44ms 지연은 서버 소켓의 TCP_NODELAY 누락 때문이었고, 설정 후 1.38ms가 됐다.

## 한계

- **로컬 실행.** 모든 처리를 노트북급 한 대에서 했다. Spark는 local mode, Beam은 DirectRunner다. 분산 환경의 처리량, shuffle 비용, Dataflow 실행은 측정하지 않았다.
- **데이터.** Criteo는 Kaggle 대회판이 아니라 Criteo 1TB 로그의 HF 샘플 7일(4,230만 행)이다. Ali-CCP는 HF 미러의 전처리본으로, vocabulary가 test까지 포함해 만들어졌을 가능성이 있다. iPinYou는 season 2 광고주 3곳만 썼다.
- **입찰은 시뮬레이션이다.** 로그에 있는 노출(원래 광고주가 이긴 경매)만 replay하고, 로그 지불가를 시장가로 쓴다. 우리 입찰이 경쟁자 행동이나 시장가를 바꾸는 효과는 없다. 절대 클릭 수는 실제 성과 예측이 아니며 전략 간 상대 비교로만 읽어야 한다. censoring 실험도 가상의 logging 정책을 시뮬레이션한 것이다.
- **seed.** Phase 2 주 비교, loss 이외의 downsampling, Phase 4 2x2는 seed 3개다. ablation(train 50%), loss 설계, shared-bottom/MMoE, Phase 5 전체, Phase 6 freshness는 seed 1개다.
- **freshness.** 데이터가 7일이라 주 단위 이상의 변화는 측정할 수 없다. vocabulary가 day 0-4로 고정되어 새 id의 효과는 일부만 반영된다.
- **서빙.** 부하 클라이언트가 서버와 같은 머신의 단일 asyncio 프로세스라 높은 QPS의 포화 지점에는 클라이언트 한계가 섞여 있다.
- **하지 않은 것.** PyTorch 비교, distillation, GCP 실행. 선택 항목이었고 시간 안에 핵심 실험을 먼저 끝내는 쪽을 택했다.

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
bash scripts/run.sh python scripts/make_figures.py
# 6. 서빙 (CPU)
bash scripts/run.sh bash scripts/queue_serving.sh
bash scripts/run.sh python -m bidcal.serving.loadtest --workers 4 --nodelay
```

문서: `PLAN.md`(계획), `DECISIONS.md`(판단 기록), `IMPLEMENTATION.md`(설계와 실패), `LEARNING.md`(개념 질문과 이 프로젝트 수치), `PROGRESS.md`(진행 보고).
