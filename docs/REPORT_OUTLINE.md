# PDF report outline (6-10 pages) -> where each item comes from

File name: `MLME_Assignment_<Student_ID>_<Full_Name>.pdf`. Put the GitHub link on the title page AND in Section 6.

| # | Section | Content | Source in repo |
|---|---|---|---|
| 0 | Title page | Name, ID, course, **clickable repo link** | - |
| 1 | Problem formulation | Business goal (retention campaign for card holders likely to attrite), target `Attrition_Flag == Attrited Customer`, 19 input features, batch + online serving, cost of FN vs FP | README "Design decisions" |
| 2 | Data & leak-free split | 10,127 rows / 16% positive; stratified 60/20/20 (no timestamp -> temporal split impossible); Naive_Bayes columns dropped as leakage; fit-on-train-only table (clip bounds, imputer, scaler, encoder) | `src/data_pipeline.py`, `reports/metrics.json` ("split") |
| 3 | Modelling | Baselines (dummy, rule, logistic) vs class-weighted HGB; tuning grid; threshold tuned on validation with precision floor; **metric table** (PR-AUC, Recall@P, F1-macro) + PR-curve + confusion matrix + feature importance | `python -m src.train` output, `reports/*.png` |
| 4 | System architecture | Diagram: raw data -> pipeline -> artifacts -> {FastAPI, batch CLI} -> predictor (with fallback) -> responses; /metrics -> monitoring; reference sample -> drift job | draw in draw.io / PowerPoint |
| 5 | Operational analysis | Latency p50/p95/p99 (in-process **and** HTTP), batch throughput at 1k/10k/100k, robustness table (missing / unseen / outlier / malformed -> behaviour), fallback behaviour, monitoring table (PSI, KS, thresholds, retraining trigger) | `reports/benchmark.json`, `latency_hist.png`, README "Monitoring plan", `python -m src.monitoring.drift --simulate` |
| 6 | Code repository & reproducibility | Repo link, exact commands (README Quickstart), test summary (`pytest -q`), limitations | README |

Tip: use tables/figures, not code dumps. Report the numbers from YOUR run on the real Kaggle file.
