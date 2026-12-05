# Mini Production ML System: Credit-Card Customer Churn

End-to-end churn system (Option A, BITS Pilani WILP *ML Model Engineering*):
leak-free preprocessing -> class-weighted model -> serialized artifacts ->
FastAPI service + batch CLI -> latency/throughput profiling -> drift monitoring.

**Dataset:** Kaggle [`sakshigoyal7/credit-card-customers`](https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers)
(10,127 customers, ~16% `Attrited Customer`).
**Task:** predict which card holders will attrite. **Serving:** online (REST) + batch.

## Repository layout

```
README.md  requirements.txt  pytest.ini  Dockerfile
data/        BankChurners.csv (you download it, git-ignored)
artifacts/   model.joblib, preprocessor.joblib, baseline_logreg.joblib, metadata.json, reference_sample.csv.gz
reports/     metrics.json, benchmark.json, PR curve / confusion matrix / latency PNGs
src/
  config.py  baseline.py (heuristic rule = interpretable baseline AND serving fallback)
  data_pipeline.py   load, drop leaky cols, stratified split, clip bounds, preprocessor
  train.py           baselines, tuning, threshold selection, artifact export
  evaluate.py        PR-AUC, Recall@Precision, F1-macro, plots
  serving/  schemas.py  predictor.py  app.py  predict_batch.py  benchmark.py
  monitoring/drift.py    PSI + KS drift report
tests/       pipeline, schema, inference, batch-CLI and API tests
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. get the data: download BankChurners.csv from Kaggle into data/
#    (kaggle datasets download -d sakshigoyal7/credit-card-customers -p data --unzip)

# 2. train + evaluate (writes artifacts/ and reports/)
python -m src.train                       # add --min-precision 0.80 to change the precision floor

# 3. tests
python -m pytest -q

# 4a. online path
uvicorn src.serving.app:app --port 8000
curl -s localhost:8000/health
curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "clientnum": "708082083", "customer_age": 45, "total_trans_ct": 28, "total_trans_amt": 1500,
  "credit_limit": 7000, "contacts_count_12_mon": 4, "total_ct_chng_q4_q1": 0.4,
  "card_category": "Blue", "gender": "F"}'
curl -s localhost:8000/metrics

# 4b. batch path (raw Kaggle layout works; Attrition_Flag / Naive_Bayes_* columns are ignored)
python -m src.serving.predict_batch --input data/BankChurners.csv --output reports/scores.csv --id-col CLIENTNUM

# 5. profiling (start the API first for the HTTP numbers)
python -m src.serving.benchmark --url http://127.0.0.1:8000

# 6. drift monitoring
python -m src.monitoring.drift --simulate            # demo with a shifted batch
python -m src.monitoring.drift --current new_month.csv
```

**Google Colab:** open `notebooks/run_on_colab.ipynb` in Colab and *Run all*. It runs every step above
(train, tests, batch, API + latency, robustness, drift) and shows the results inline.

No data yet? `python -m src.train --synthetic` runs the whole pipeline on a
synthetic stand-in with the same schema, **for smoke-testing only; its metrics are not real.**

Docker (optional): `docker build -t churn . && docker run -p 8000:8000 churn` (needs `artifacts/` from step 2).

## Design decisions

| Topic | Decision |
|---|---|
| Split | **Stratified 60/20/20.** The data is a single snapshot with no timestamp, so a temporal cutoff is impossible; stratification preserves the 16% base rate in every partition. |
| Leakage | The Kaggle file ships two `Naive_Bayes_Classifier_*` columns that are pre-computed model outputs of the label; they are dropped on load. Imputer, scaler, one-hot encoder and winsorisation bounds are fitted on train only. |
| Baselines | (1) prior-only dummy, (2) interpretable rule: `total_trans_ct < 55 and (ct_chng_q4_q1 < 0.6 or contacts >= 4)`, (3) class-balanced logistic regression. |
| Model | `HistGradientBoostingClassifier(class_weight="balanced")`, tuned over a small grid on validation PR-AUC. No oversampling. |
| Threshold | Chosen on **validation**: highest recall subject to precision >= 0.80 (`--min-precision`). Test is touched once. |
| Metrics | PR-AUC, Recall@Precision>=0.80, F1-macro (plus ROC-AUC, precision, recall). Accuracy is not used: "never churn" scores ~84%. |
| Score meaning | Class weighting inflates scores, so the API returns `churn_score` (a ranking score), not a calibrated probability. |
| Robustness | Missing -> imputed; unseen category -> encoder ignores it + `unseen_category:<col>` warning; extreme value -> clipped to train 0.1/99.9 pct + `clipped:<col>` warning; impossible values (negative, NaN, absurd) -> HTTP 422. |
| Fallback | If artifacts fail to load or scoring raises, the heuristic rule answers and `fallback_used=true` is returned (never a 500 for a scoring failure). |

## Monitoring plan

| Signal | Metric | Warn | Alert / action |
|---|---|---|---|
| Feature drift | PSI per feature vs `reference_sample.csv.gz` (10 quantile bins; category frequencies for categoricals) | PSI >= 0.10 | PSI >= 0.25 or KS stat >= 0.20 on any top-5 important feature -> page owner |
| Score drift | PSI + KS on `churn_score` | PSI >= 0.10 | PSI >= 0.25 for 3 consecutive daily windows -> trigger retraining |
| Data quality | missing-rate per feature, unseen-category rate, clipped rate (from response warnings) | missing rate +5 pp | +10 pp or unseen rate > 2% -> investigate upstream |
| System | p50/p95/p99 latency, 4xx/5xx rate, `fallback_predictions` (`/metrics`) | p95 > 100 ms, 5xx > 0.5% | p99 > 250 ms, 5xx > 2%, any sustained fallback > 1% -> alert |
| Model quality | monthly PR-AUC / Recall@P once true attrition labels arrive (labels lag ~1-3 months) | PR-AUC -5% vs test | -10% -> retrain and champion/challenger compare |

Retraining: scheduled quarterly, or immediately on the score-drift alert; new model ships only if
validation PR-AUC >= current champion and tests pass.

## Limitations
* Dataset is one snapshot, so no temporal validation or true drift history; drift demo uses a simulated shift.
* Thresholds in the monitoring table are proposals, not tuned on production traffic.
* Single-record latency is dominated by pandas/scikit-learn overhead; an ONNX / numpy-only path would be faster.
