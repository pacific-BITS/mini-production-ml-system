"""Feature / score drift monitoring (PSI + Kolmogorov-Smirnov).

  python -m src.monitoring.drift --current new_month.csv   # compare to training reference
  python -m src.monitoring.drift --simulate                # demo with an artificially shifted batch

PSI rule of thumb: < 0.10 stable, 0.10-0.25 moderate shift (WARN), >= 0.25 major (ALERT).
KS is reported alongside; on large samples its p-value is almost always tiny, so
ALERT/WARN decisions are driven by PSI and the KS statistic, not the p-value.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..config import ARTIFACTS_DIR, REPORTS_DIR
from ..data_pipeline import CATEGORICAL, NUMERIC, load_bankchurners, prepare_frame

PSI_WARN, PSI_ALERT = 0.10, 0.25
KS_ALERT = 0.20
EPS = 1e-4


def psi_numeric(expected, actual, bins: int = 10) -> float:
    e = pd.Series(expected).dropna().to_numpy()
    a = pd.Series(actual).dropna().to_numpy()
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.clip(np.histogram(e, edges)[0] / len(e), EPS, None)
    pa = np.clip(np.histogram(a, edges)[0] / len(a), EPS, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_categorical(expected, actual) -> float:
    e = pd.Series(expected).fillna("__missing__").value_counts(normalize=True)
    a = pd.Series(actual).fillna("__missing__").value_counts(normalize=True)
    cats = e.index.union(a.index)
    pe = np.clip(e.reindex(cats).fillna(0).to_numpy(), EPS, None)
    pa = np.clip(a.reindex(cats).fillna(0).to_numpy(), EPS, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def _status(psi: float, ks: float | None = None) -> str:
    if np.isnan(psi):
        return "NO_DATA"
    if psi >= PSI_ALERT or (ks is not None and ks >= KS_ALERT):
        return "ALERT"
    return "WARN" if psi >= PSI_WARN else "OK"


def drift_report(ref: pd.DataFrame, cur: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in NUMERIC:
        ks = ks_2samp(ref[c].dropna(), cur[c].dropna()) if cur[c].notna().any() else None
        psi = psi_numeric(ref[c], cur[c])
        rows.append((c, "numeric", psi, ks.statistic if ks else np.nan, ks.pvalue if ks else np.nan,
                     ref[c].isna().mean(), cur[c].isna().mean(), _status(psi, ks.statistic if ks else None)))
    for c in CATEGORICAL:
        psi = psi_categorical(ref[c], cur[c])
        rows.append((c, "categorical", psi, np.nan, np.nan, ref[c].isna().mean(), cur[c].isna().mean(), _status(psi)))
    if "score" in ref.columns and "score" in cur.columns:
        ks = ks_2samp(ref["score"], cur["score"])
        psi = psi_numeric(ref["score"], cur["score"])
        rows.append(("MODEL_SCORE", "score", psi, ks.statistic, ks.pvalue, 0.0, 0.0, _status(psi, ks.statistic)))
    return pd.DataFrame(rows, columns=["feature", "type", "psi", "ks_stat", "ks_pvalue",
                                       "missing_ref", "missing_cur", "status"])


def simulate_shift(ref: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Illustrative production shift: customers become less active and more often contacted."""
    rng = np.random.default_rng(seed)
    cur = ref.sample(len(ref), replace=True, random_state=seed).reset_index(drop=True)
    cur["total_trans_ct"] = (cur["total_trans_ct"] * 0.72).round()
    cur["total_trans_amt"] = cur["total_trans_amt"] * 0.75
    cur["contacts_count_12_mon"] = cur["contacts_count_12_mon"] + rng.poisson(1.0, len(cur))
    cur.loc[rng.random(len(cur)) < 0.08, "credit_limit"] = np.nan  # upstream data-quality issue
    return cur


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", help="CSV of recent production data (raw BankChurners layout)")
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()

    ref = pd.read_csv(ARTIFACTS_DIR / "reference_sample.csv.gz")
    if a.simulate:
        cur = simulate_shift(ref)
    elif a.current:
        from ..serving.predictor import ChurnPredictor

        raw = load_bankchurners(a.current) if "attrition_flag" in pd.read_csv(a.current, nrows=1).columns.str.lower() \
            else pd.read_csv(a.current)
        cur = prepare_frame(raw)
        cur["score"] = ChurnPredictor().predict(raw)["churn_score"].to_numpy()
    else:
        ap.error("pass --current <csv> or --simulate")
    if a.simulate:
        from ..serving.predictor import ChurnPredictor

        cur["score"] = ChurnPredictor().predict(cur)["churn_score"].to_numpy()

    rep = drift_report(ref, cur)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rep.to_csv(REPORTS_DIR / ("drift_report_simulated.csv" if a.simulate else "drift_report.csv"), index=False)
    print(rep.round(4).to_string(index=False))
    n_alert = int((rep["status"] == "ALERT").sum())
    print(f"\n{n_alert} feature(s) in ALERT, {(rep['status'] == 'WARN').sum()} in WARN")


if __name__ == "__main__":
    main()
