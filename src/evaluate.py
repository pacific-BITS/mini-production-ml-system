"""Metrics, thresholding and plots.

Metric rationale (attrition ~16% positives):
  * PR-AUC (average precision): threshold-free, sensitive to the minority class.
  * Recall @ Precision>=P: the business question -- "if the retention team can
    only tolerate P precision on its call list, how many churners do we catch?"
  * F1-macro: balances both classes at the chosen operating threshold.
Accuracy is deliberately NOT used (a 'never churn' model scores ~84%).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def recall_at_precision(y, s, min_precision: float) -> float:
    p, r, _ = precision_recall_curve(y, s)
    ok = p[:-1] >= min_precision
    return float(r[:-1][ok].max()) if ok.any() else 0.0


def pick_threshold(y, s, min_precision: float) -> float:
    """Max-recall threshold subject to precision >= min_precision (tuned on VALIDATION)."""
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]
    ok = np.where(p >= min_precision)[0]
    if len(ok):
        return float(t[ok[np.argmax(r[ok])]])
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.argmax(f1)])


def full_metrics(y, s, thr: float, min_precision: float) -> Dict:
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(s)) > 1 else 0.5,
        f"recall_at_precision_{min_precision:.2f}": recall_at_precision(y, s, min_precision),
        "threshold": float(thr),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1_churn": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "base_rate": float(y.mean()),
    }


# ----------------------------------------------------------------------- plots
def plot_pr_curves(y, scores: Dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(y, s):.3f})")
    ax.axhline(np.mean(y), ls=":", c="gray", label=f"base rate {np.mean(y):.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curves (test set)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(m: Dict, path: Path, title: str) -> None:
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black")
    ax.set_xticks([0, 1], ["No churn", "Churn"])
    ax.set_yticks([0, 1], ["No churn", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_importance(names, means, path: Path) -> None:
    order = np.argsort(means)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(np.array(names)[order], np.array(means)[order])
    ax.set_xlabel("Drop in PR-AUC when feature is shuffled")
    ax.set_title("Permutation importance (test sample)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    """Re-evaluate the saved production model on the held-out test split."""
    import joblib

    from .config import ARTIFACTS_DIR
    from .data_pipeline import TARGET, load_dataset, prepare_frame, split_data

    meta = json.loads((ARTIFACTS_DIR / "metadata.json").read_text())
    pre = joblib.load(ARTIFACTS_DIR / "preprocessor.joblib")
    model = joblib.load(ARTIFACTS_DIR / "model.joblib")
    _, _, test, _ = split_data(load_dataset())
    X = prepare_frame(test, {k: tuple(v) for k, v in meta["clip_bounds"].items()})
    s = model.predict_proba(pre.transform(X))[:, 1]
    mp = meta["min_precision"]
    print(json.dumps(full_metrics(test[TARGET], s, meta["threshold"], mp), indent=2))


if __name__ == "__main__":
    main()
