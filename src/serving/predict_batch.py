"""Batch scoring CLI.

  python -m src.serving.predict_batch --input new_customers.csv --output scores.csv

Accepts the raw Kaggle BankChurners layout (any column case; Attrition_Flag and
Naive_Bayes_* columns are ignored) or the project's lower-case schema. Scores in
vectorised chunks and writes one output row per input record, keyed by id.
"""
import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from ..data_pipeline import ID_COL
from .predictor import ChurnPredictor

logger = logging.getLogger("predict_batch")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Batch churn scoring")
    ap.add_argument("--input", required=True, help="CSV of customers to score")
    ap.add_argument("--output", required=True, help="CSV to write")
    ap.add_argument("--id-col", default=ID_COL, help="record id column (case-insensitive)")
    ap.add_argument("--artifacts", default=None, help="artifact directory (default ./artifacts)")
    ap.add_argument("--chunksize", type=int, default=50_000)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    in_path, out_path = Path(a.input), Path(a.output)
    if not in_path.exists():
        logger.error("input file not found: %s", in_path)
        return 2
    predictor = ChurnPredictor(a.artifacts)
    if not predictor.loaded:
        logger.warning("model artifacts unavailable -> scoring with heuristic FALLBACK")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    id_col = a.id_col.lower()
    t0, total, fallback_rows, first = time.perf_counter(), 0, 0, True
    try:
        for chunk in pd.read_csv(in_path, chunksize=a.chunksize):
            chunk.columns = [c.strip().lower() for c in chunk.columns]
            if id_col not in chunk.columns:
                logger.error("id column %r not found in input (columns: %s)", id_col, list(chunk.columns)[:8])
                return 2
            res = predictor.predict(chunk)
            out = pd.DataFrame(
                {
                    id_col: chunk[id_col].to_numpy(),
                    "churn_score": res["churn_score"].round(6).to_numpy(),
                    "churn_flag": res["churn_flag"].astype(int).to_numpy(),
                    "fallback_used": res["fallback_used"].astype(int).to_numpy(),
                    "warnings": res["warnings"].map(";".join).to_numpy(),
                }
            )
            out.to_csv(out_path, mode="w" if first else "a", header=first, index=False)
            first = False
            total += len(out)
            fallback_rows += int(out["fallback_used"].sum())
            logger.info("scored %d rows so far", total)
    except Exception:  # noqa: BLE001
        logger.exception("batch scoring failed")
        return 1
    dt = time.perf_counter() - t0
    logger.info(
        "DONE rows=%d fallback_rows=%d elapsed=%.2fs throughput=%.0f rec/s -> %s",
        total, fallback_rows, dt, total / max(dt, 1e-9), out_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
