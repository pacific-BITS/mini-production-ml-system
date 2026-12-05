import json

import numpy as np
import pandas as pd

from src.data_pipeline import FEATURES, TARGET
from src.serving import predict_batch
from src.serving.predictor import ChurnPredictor


def test_artifacts_written(trained_dir):
    for f in ["model.joblib", "preprocessor.joblib", "baseline_logreg.joblib", "metadata.json"]:
        assert (trained_dir / f).exists()
    meta = json.loads((trained_dir / "metadata.json").read_text())
    assert 0 < meta["threshold"] < 1 and meta["features"] == FEATURES


def test_scores_valid_and_aligned(trained_dir, synth_df):
    p = ChurnPredictor(trained_dir)
    out = p.predict(synth_df.head(200))
    assert p.loaded and len(out) == 200
    assert out["churn_score"].between(0, 1).all() and not out["fallback_used"].any()
    assert (out["churn_flag"] == (out["churn_score"] >= p.threshold)).all()


def test_robustness_missing_unseen_outlier(trained_dir, synth_df):
    p = ChurnPredictor(trained_dir)
    rows = synth_df[FEATURES].head(3).copy()
    rows.loc[rows.index[0], FEATURES[:6]] = np.nan  # many missing values
    rows.loc[rows.index[1], "card_category"] = "Diamond"  # unseen category
    rows.loc[rows.index[2], "credit_limit"] = 9e8  # extreme outlier
    out = p.predict(rows)
    assert np.isfinite(out["churn_score"]).all() and not out["fallback_used"].any()
    assert "unseen_category:card_category" in out["warnings"].iloc[1]
    assert "clipped:credit_limit" in out["warnings"].iloc[2]


def test_fallback_when_model_raises(trained_dir, synth_df, monkeypatch):
    p = ChurnPredictor(trained_dir)

    def boom(*a, **k):
        raise RuntimeError("simulated scoring failure")

    monkeypatch.setattr(p.model, "predict_proba", boom)
    out = p.predict(synth_df.head(50))
    assert out["fallback_used"].all() and out["churn_score"].between(0, 1).all()


def test_fallback_when_artifacts_missing(tmp_path, synth_df):
    p = ChurnPredictor(tmp_path / "does_not_exist")
    assert not p.loaded
    out = p.predict(synth_df.head(20))
    assert out["fallback_used"].all()


def test_batch_cli_end_to_end(trained_dir, synth_df, tmp_path):
    inp, outp = tmp_path / "in.csv", tmp_path / "out.csv"
    synth_df.drop(columns=[TARGET]).head(300).to_csv(inp, index=False)
    rc = predict_batch.main(["--input", str(inp), "--output", str(outp),
                             "--artifacts", str(trained_dir), "--chunksize", "100"])
    assert rc == 0
    out = pd.read_csv(outp)
    assert len(out) == 300 and list(out["clientnum"]) == list(synth_df["clientnum"].head(300))
    assert {"churn_score", "churn_flag", "fallback_used", "warnings"} <= set(out.columns)


def test_batch_cli_errors(tmp_path, trained_dir):
    assert predict_batch.main(["--input", str(tmp_path / "nope.csv"), "--output", str(tmp_path / "o.csv")]) == 2
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"x": [1]}).to_csv(bad, index=False)
    assert predict_batch.main(["--input", str(bad), "--output", str(tmp_path / "o.csv"),
                               "--artifacts", str(trained_dir)]) == 2
