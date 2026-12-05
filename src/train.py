"""Train baselines + production model, tune the threshold, serialise artifacts.

Usage:  python -m src.train                # real data/BankChurners.csv
        python -m src.train --synthetic    # smoke test on stand-in data
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline

from . import evaluate as ev
from .baseline import heuristic_rule
from .config import ARTIFACTS_DIR, REPORTS_DIR
from .data_pipeline import (
    CATEGORICAL,
    FEATURES,
    ID_COL,
    TARGET,
    build_preprocessor,
    fit_clip_bounds,
    load_dataset,
    prepare_frame,
    split_data,
)

logger = logging.getLogger("train")


def run(
    df: pd.DataFrame | None = None,
    data_path=None,
    artifacts_dir=ARTIFACTS_DIR,
    reports_dir=REPORTS_DIR,
    min_precision: float = 0.80,
    quick: bool = False,
    seed: int = 42,
    allow_synthetic: bool = False,
) -> dict:
    artifacts_dir, reports_dir = Path(artifacts_dir), Path(reports_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = load_dataset(data_path, allow_synthetic=allow_synthetic)
    train, val, test, split_info = split_data(df, seed)
    logger.info("split: %s", split_info)

    # ---- leak-free preprocessing: everything fitted on TRAIN only ----------
    bounds = fit_clip_bounds(prepare_frame(train))
    Xtr, Xva, Xte = (prepare_frame(d, bounds) for d in (train, val, test))
    ytr, yva, yte = (d[TARGET].to_numpy() for d in (train, val, test))
    pre = build_preprocessor()
    Ztr = pre.fit_transform(Xtr)
    Zva, Zte = pre.transform(Xva), pre.transform(Xte)

    # ---- baselines ----------------------------------------------------------
    prior = float(ytr.mean())
    dummy = DummyClassifier(strategy="prior").fit(Ztr, ytr)
    logreg = LogisticRegression(class_weight="balanced", max_iter=2000).fit(Ztr, ytr)
    scores = {
        "dummy_prior": (dummy.predict_proba(Zva)[:, 1], dummy.predict_proba(Zte)[:, 1], 0.5),
        "heuristic_rule": (heuristic_rule(Xva).astype(float), heuristic_rule(Xte).astype(float), 0.5),
    }
    lr_va, lr_te = logreg.predict_proba(Zva)[:, 1], logreg.predict_proba(Zte)[:, 1]
    scores["logreg_balanced"] = (lr_va, lr_te, ev.pick_threshold(yva, lr_va, min_precision))

    # ---- production model: class-weighted gradient boosting, tuned on VAL ---
    grid = {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31], "l2_regularization": [0.0, 1.0]}
    combos = list(itertools.product(*grid.values()))
    if quick:
        combos = combos[:1]
    best = None
    for lr, leaves, l2 in combos:
        m = HistGradientBoostingClassifier(
            learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2,
            max_iter=200, class_weight="balanced", random_state=seed,
        ).fit(Ztr, ytr)
        ap = average_precision_score(yva, m.predict_proba(Zva)[:, 1])
        logger.info("HGB lr=%s leaves=%s l2=%s -> val PR-AUC %.4f", lr, leaves, l2, ap)
        if best is None or ap > best[0]:
            best = (ap, m, dict(learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2))
    _, model, best_params = best
    hgb_va, hgb_te = model.predict_proba(Zva)[:, 1], model.predict_proba(Zte)[:, 1]
    threshold = ev.pick_threshold(yva, hgb_va, min_precision)  # tuned on VAL, never on test
    scores["hgb_balanced"] = (hgb_va, hgb_te, threshold)

    # ---- test-set evaluation ------------------------------------------------
    metrics = {name: ev.full_metrics(yte, te, thr, min_precision) for name, (_, te, thr) in scores.items()}
    ev.plot_pr_curves(yte, {n: s[1] for n, s in scores.items() if n != "dummy_prior"}, reports_dir / "pr_curves.png")
    ev.plot_confusion(metrics["hgb_balanced"], reports_dir / "confusion_matrix.png",
                      f"HGB @ threshold {threshold:.3f} (test)")
    importance = {}
    if not quick:
        pipe = Pipeline([("prep", pre), ("model", model)])
        pos = np.random.default_rng(seed).choice(len(Xte), min(3000, len(Xte)), replace=False)
        pi = permutation_importance(pipe, Xte.iloc[pos], yte[pos],
                                    scoring="average_precision", n_repeats=3, random_state=seed)
        importance = dict(zip(FEATURES, map(float, pi.importances_mean)))
        ev.plot_importance(list(importance), list(importance.values()), reports_dir / "feature_importance.png")

    # ---- serialise artifacts ------------------------------------------------
    joblib.dump(pre, artifacts_dir / "preprocessor.joblib")
    joblib.dump(model, artifacts_dir / "model.joblib")
    joblib.dump(logreg, artifacts_dir / "baseline_logreg.joblib")
    ref = Xtr.sample(min(5000, len(Xtr)), random_state=seed).copy()
    ref["score"] = model.predict_proba(pre.transform(prepare_frame(ref, bounds)))[:, 1]
    ref.to_csv(artifacts_dir / "reference_sample.csv.gz", index=False)

    meta = {
        "model_version": "churn-hgb-" + datetime.now(timezone.utc).strftime("%Y%m%d"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "features": FEATURES,
        "categorical": CATEGORICAL,
        "threshold": threshold,
        "min_precision": min_precision,
        "train_churn_rate": prior,
        "clip_bounds": bounds,
        "categories": {c: sorted(map(str, train[c].dropna().unique())) for c in CATEGORICAL},
        "best_params": best_params,
        "split": split_info,
        "test_metrics": metrics["hgb_balanced"],
        "id_col": ID_COL,
    }
    (artifacts_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    (reports_dir / "metrics.json").write_text(
        json.dumps({"split": split_info, "metrics": metrics, "importance": importance}, indent=2)
    )
    return {"meta": meta, "metrics": metrics, "importance": importance}


def _print_table(metrics: dict, min_precision: float) -> None:
    key = f"recall_at_precision_{min_precision:.2f}"
    print(f"\n{'model':18s} {'PR-AUC':>7s} {'ROC-AUC':>8s} {'R@P>=' + format(min_precision, '.2f'):>9s} "
          f"{'prec':>6s} {'recall':>7s} {'F1-mac':>7s}")
    for name, m in metrics.items():
        print(f"{name:18s} {m['pr_auc']:7.3f} {m['roc_auc']:8.3f} {m[key]:9.3f} "
              f"{m['precision']:6.3f} {m['recall']:7.3f} {m['f1_macro']:7.3f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="path to BankChurners.csv (default data/BankChurners.csv)")
    ap.add_argument("--min-precision", type=float, default=0.80,
                    help="precision floor used to pick the decision threshold on validation")
    ap.add_argument("--synthetic", action="store_true", help="use synthetic stand-in data if CSV is missing")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    out = run(data_path=a.data, min_precision=a.min_precision, quick=a.quick, allow_synthetic=a.synthetic)
    _print_table(out["metrics"], a.min_precision)
    print("\nthreshold:", round(out["meta"]["threshold"], 4), "| artifacts ->", ARTIFACTS_DIR)
