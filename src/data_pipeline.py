"""Ingestion, leak-free splitting and preprocessing for the BankChurners data.

Dataset: Kaggle 'credit-card-customers' (sakshigoyal7), 10,127 customers,
~16% 'Attrited Customer'. It is a single snapshot with no timestamp, so the
split is STRATIFIED (the handout's rule for cross-sectional data).

Leakage rules enforced here:
  * The two pre-computed ``Naive_Bayes_Classifier_*`` columns shipped in the
    Kaggle file are model outputs that encode the label -> dropped on load.
  * ``avg_open_to_buy`` is kept (it is credit_limit - revolving balance, known
    at scoring time) but note it is a deterministic combination of two others.
  * Every fitted transform (clip bounds, imputers, scaler, encoder) is fitted
    on TRAIN only and merely applied to validation / test / inference data.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import DEFAULT_DATA_PATH, SYNTHETIC_DATA_PATH

logger = logging.getLogger(__name__)

ID_COL = "clientnum"
TARGET = "churn"  # 1 = Attrited Customer

NUMERIC = [
    "customer_age",
    "dependent_count",
    "months_on_book",
    "total_relationship_count",
    "months_inactive_12_mon",
    "contacts_count_12_mon",
    "credit_limit",
    "total_revolving_bal",
    "avg_open_to_buy",
    "total_amt_chng_q4_q1",
    "total_trans_amt",
    "total_trans_ct",
    "total_ct_chng_q4_q1",
    "avg_utilization_ratio",
]
CATEGORICAL = ["gender", "education_level", "marital_status", "income_category", "card_category"]
FEATURES = NUMERIC + CATEGORICAL


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_bankchurners(path: str | Path) -> pd.DataFrame:
    """Read the raw Kaggle CSV and return the project schema (lower-case columns)."""
    raw = pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    leaky = [c for c in raw.columns if c.startswith("naive_bayes")]
    if leaky:
        logger.info("dropping leaky pre-computed columns: %s", leaky)
    df = raw.drop(columns=leaky)
    if "attrition_flag" in df.columns:
        df[TARGET] = (df["attrition_flag"].astype(str).str.strip() == "Attrited Customer").astype(int)
        df = df.drop(columns=["attrition_flag"])
    missing = [c for c in [ID_COL, TARGET] + FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"dataset is missing expected columns: {missing}")
    return df[[ID_COL] + FEATURES + [TARGET]]


def generate_synthetic(n_rows: int = 10_127, seed: int = 42, target_rate: float = 0.16) -> pd.DataFrame:
    """STAND-IN with the BankChurners schema/marginals, for tests and offline dev.

    Not the real data: use it only to exercise the pipeline. Real metrics must
    come from the Kaggle file.
    """
    rng = np.random.default_rng(seed)

    def pick(values, probs):
        p = np.array(probs, dtype=float)
        return rng.choice(values, n_rows, p=p / p.sum())

    age = np.clip(rng.normal(46, 8, n_rows), 26, 73).astype(int)
    months_on_book = np.clip(rng.normal(36, 8, n_rows), 13, 56).astype(int)
    rel = rng.integers(1, 7, n_rows)
    inactive = np.clip(rng.poisson(2.3, n_rows), 0, 6)
    contacts = np.clip(rng.poisson(2.4, n_rows), 0, 6)
    limit = np.round(np.clip(rng.lognormal(np.log(7500), 0.8, n_rows), 1438, 34516), 0)
    bal = np.round(np.clip(rng.beta(1.2, 1.5, n_rows) * 2517, 0, 2517), 0)
    bal = np.where(rng.random(n_rows) < 0.24, 0, bal)
    bal = np.minimum(bal, np.floor(limit * 0.99))  # a balance can never exceed the credit limit
    trans_ct = np.clip(rng.normal(65, 23, n_rows), 10, 139).astype(int)
    trans_amt = np.round(np.clip(trans_ct * rng.lognormal(np.log(55), 0.45, n_rows), 510, 18484), 0)
    amt_chng = np.round(np.clip(rng.normal(0.76, 0.22, n_rows), 0, 3.4), 3)
    ct_chng = np.round(np.clip(rng.normal(0.71, 0.24, n_rows), 0, 3.7), 3)

    base = (
        -0.065 * (trans_ct - 65)
        - 0.35 * (rel - 4)
        + 0.45 * (inactive - 2)
        + 0.35 * (contacts - 2)
        - 1.5 * (ct_chng - 0.7)
        - 1.0 * (bal / 1000 - 1.16)
        + rng.normal(0, 0.8, n_rows)
    )
    lo, hi = -20.0, 20.0  # bisect intercept so the mean churn probability == target_rate
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(base + mid)))).mean() > target_rate:
            hi = mid
        else:
            lo = mid
    churn = (rng.random(n_rows) < 1 / (1 + np.exp(-(base + mid)))).astype(int)

    return pd.DataFrame(
        {
            ID_COL: 708_000_000 + np.arange(n_rows),
            "customer_age": age,
            "gender": pick(["F", "M"], [0.53, 0.47]),
            "dependent_count": rng.integers(0, 6, n_rows),
            "education_level": pick(
                ["Graduate", "High School", "Unknown", "Uneducated", "College", "Post-Graduate", "Doctorate"],
                [0.31, 0.20, 0.15, 0.15, 0.10, 0.05, 0.04],
            ),
            "marital_status": pick(["Married", "Single", "Unknown", "Divorced"], [0.46, 0.39, 0.07, 0.07]),
            "income_category": pick(
                ["Less than $40K", "$40K - $60K", "$80K - $120K", "$60K - $80K", "Unknown", "$120K +"],
                [0.35, 0.18, 0.15, 0.14, 0.11, 0.07],
            ),
            "card_category": pick(["Blue", "Silver", "Gold", "Platinum"], [0.93, 0.055, 0.0115, 0.002]),
            "months_on_book": months_on_book,
            "total_relationship_count": rel,
            "months_inactive_12_mon": inactive,
            "contacts_count_12_mon": contacts,
            "credit_limit": limit,
            "total_revolving_bal": bal,
            "avg_open_to_buy": limit - bal,
            "total_amt_chng_q4_q1": amt_chng,
            "total_trans_amt": trans_amt,
            "total_trans_ct": trans_ct,
            "total_ct_chng_q4_q1": ct_chng,
            "avg_utilization_ratio": np.round(bal / limit, 3),
            TARGET: churn,
        }
    )


def load_dataset(path: str | Path | None = None, allow_synthetic: bool = False) -> pd.DataFrame:
    """Load the real BankChurners CSV. Never silently falls back to fake data."""
    path = Path(path) if path else DEFAULT_DATA_PATH
    if path.exists():
        return load_bankchurners(path)
    if allow_synthetic:
        logger.warning("%s not found -> using SYNTHETIC stand-in data (metrics are NOT real)", path)
        df = generate_synthetic()
        SYNTHETIC_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(SYNTHETIC_DATA_PATH, index=False)
        return df
    raise FileNotFoundError(
        f"{path} not found. Download BankChurners.csv from "
        "https://www.kaggle.com/datasets/sakshigoyal7/credit-card-customers into data/ "
        "(or pass --synthetic to smoke-test the pipeline)."
    )


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def split_data(df: pd.DataFrame, seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Stratified 60/20/20 split (single-snapshot, imbalanced data)."""
    train, rest = train_test_split(df, test_size=0.4, stratify=df[TARGET], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest[TARGET], random_state=seed)
    info = {
        "strategy": "stratified 60/20/20 on target (seed=%d)" % seed,
        "rows": {"train": len(train), "val": len(val), "test": len(test)},
        "churn_rate": {k: float(v[TARGET].mean()) for k, v in [("train", train), ("val", val), ("test", test)]},
    }
    return train.copy(), val.copy(), test.copy(), info


# --------------------------------------------------------------------------
# Cleaning / preprocessing
# --------------------------------------------------------------------------
def prepare_frame(df: pd.DataFrame, clip_bounds: Dict[str, Tuple[float, float]] | None = None) -> pd.DataFrame:
    """Coerce raw input into the model's feature frame.

    * missing columns -> NaN, numerics coerced (garbage -> NaN)
    * None / '' / whitespace categoricals -> NaN
    * optional winsorisation using bounds fitted on TRAIN only
    """
    out = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    for c in CATEGORICAL:
        if c in df.columns:
            s = df[c].astype("object").map(lambda v: v.strip() if isinstance(v, str) else v)
            s = s.map(lambda v: np.nan if (v is None or v == "") else v)
            out[c] = s.where(s.notna(), np.nan)
        else:
            out[c] = np.nan
    if clip_bounds:
        for c, (lo, hi) in clip_bounds.items():
            out[c] = out[c].clip(lo, hi)
    return out


def fit_clip_bounds(train_frame: pd.DataFrame, lo_q: float = 0.001, hi_q: float = 0.999):
    """0.1% / 99.9% winsorisation bounds, computed on TRAIN only."""
    return {
        c: (float(train_frame[c].quantile(lo_q)), float(train_frame[c].quantile(hi_q)))
        for c in NUMERIC
        if train_frame[c].notna().sum() > 0
    }


def build_preprocessor() -> ColumnTransformer:
    """Unfitted preprocessing pipeline; fit on TRAIN only."""
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)],
        remainder="drop",
        verbose_feature_names_out=False,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write a synthetic BankChurners-schema CSV (for smoke tests)")
    ap.add_argument("--rows", type=int, default=10_127)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(SYNTHETIC_DATA_PATH))
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    d = generate_synthetic(a.rows, a.seed)
    d.to_csv(a.out, index=False)
    print(f"wrote {len(d)} rows to {a.out}; churn rate {d[TARGET].mean():.3%}")
