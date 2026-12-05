"""Framework-independent scoring core shared by the REST API and the batch CLI.

Graceful degradation: if artifacts are missing/corrupt or scoring raises, the
predictor falls back to the interpretable heuristic rule and flags the row with
``fallback_used=True`` instead of failing the request.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ..baseline import heuristic_rule
from ..config import ARTIFACTS_DIR
from ..data_pipeline import CATEGORICAL, prepare_frame

logger = logging.getLogger(__name__)

FALLBACK_POSITIVE_SCORE = 0.75  # score emitted when the heuristic rule fires


class ChurnPredictor:
    def __init__(self, artifacts_dir: str | Path | None = None):
        artifacts_dir = Path(artifacts_dir or os.environ.get("CHURN_ARTIFACTS_DIR") or ARTIFACTS_DIR)
        self.model = None
        self.pre = None
        self.meta = {
            "model_version": "fallback-heuristic",
            "threshold": 0.5,
            "train_churn_rate": 0.16,
            "clip_bounds": {},
            "categories": {},
        }
        try:
            meta = json.loads((artifacts_dir / "metadata.json").read_text())
            self.pre = joblib.load(artifacts_dir / "preprocessor.joblib")
            self.model = joblib.load(artifacts_dir / "model.joblib")
            self.meta = meta
            logger.info("loaded model %s from %s", meta["model_version"], artifacts_dir)
        except Exception:  # noqa: BLE001 - service must still start in degraded mode
            logger.exception("could not load artifacts from %s; running in FALLBACK mode", artifacts_dir)
        self.clip_bounds = {k: tuple(v) for k, v in self.meta.get("clip_bounds", {}).items()}

    @property
    def loaded(self) -> bool:
        return self.model is not None and self.pre is not None

    @property
    def model_version(self) -> str:
        return self.meta["model_version"]

    @property
    def threshold(self) -> float:
        return float(self.meta["threshold"])

    # ------------------------------------------------------------------
    def _warnings(self, raw: pd.DataFrame, clipped: pd.DataFrame) -> list[list[str]]:
        masks: dict[str, np.ndarray] = {}
        for c in CATEGORICAL:
            known = set(self.meta.get("categories", {}).get(c, []))
            if known:
                masks[f"unseen_category:{c}"] = (~raw[c].isin(known) & raw[c].notna()).to_numpy()
        for c in self.clip_bounds:
            masks[f"clipped:{c}"] = (raw[c].notna() & (raw[c] != clipped[c])).to_numpy()
        out: list[list[str]] = [[] for _ in range(len(raw))]
        for name, m in masks.items():
            for i in np.flatnonzero(m):
                out[i].append(name)
        return out

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Vectorised scoring. Returns churn_score, churn_flag, fallback_used, warnings."""
        raw = prepare_frame(df)
        clipped = prepare_frame(df, self.clip_bounds)
        warnings = self._warnings(raw, clipped)
        fallback = False
        try:
            if not self.loaded:
                raise RuntimeError("model artifacts not loaded")
            score = self.model.predict_proba(self.pre.transform(clipped))[:, 1]
            if not np.all(np.isfinite(score)):
                raise ValueError("model produced non-finite scores")
            flag = score >= self.threshold
        except Exception:  # noqa: BLE001
            logger.exception("model scoring failed -> heuristic fallback for %d rows", len(df))
            rule = heuristic_rule(clipped).astype(bool)
            score = np.where(rule, FALLBACK_POSITIVE_SCORE, float(self.meta["train_churn_rate"]))
            flag = rule
            fallback = True
        return pd.DataFrame(
            {
                "churn_score": score.astype(float),
                "churn_flag": flag.astype(bool),
                "fallback_used": fallback,
                "warnings": warnings,
            },
            index=df.index,
        )
