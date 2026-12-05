"""Empirical profiling: API latency percentiles and batch throughput.

  python -m src.serving.benchmark                       # in-process latency + batch throughput
  python -m src.serving.benchmark --url http://127.0.0.1:8000   # also real HTTP latency

Run the HTTP mode against a running `uvicorn src.serving.app:app` for the
numbers that include network + framework overhead.
"""
import argparse
import json
import platform
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ..config import REPORTS_DIR  # noqa: E402
from ..data_pipeline import FEATURES, generate_synthetic  # noqa: E402
from .predictor import ChurnPredictor  # noqa: E402
from .schemas import CustomerFeatures  # noqa: E402


def pct(lat_ms) -> dict:
    a = np.asarray(lat_ms, dtype=float)
    return {
        "n": int(a.size),
        "mean_ms": float(a.mean()),
        "p50_ms": float(np.percentile(a, 50)),
        "p95_ms": float(np.percentile(a, 95)),
        "p99_ms": float(np.percentile(a, 99)),
        "max_ms": float(a.max()),
    }


def _payloads(n: int, seed: int = 11) -> list[dict]:
    df = generate_synthetic(max(n, 200), seed=seed)[FEATURES].head(n)
    recs = df.astype(object).where(df.notna(), None).to_dict("records")
    return [{k: (v.item() if hasattr(v, "item") else v) for k, v in r.items()} for r in recs]


def bench_inproc(pred: ChurnPredictor, n: int = 2000, warmup: int = 50):
    payloads = _payloads(n + warmup)
    lat = []
    for i, p in enumerate(payloads):
        t0 = time.perf_counter()
        req = CustomerFeatures(**p)  # schema validation, as in the API
        pred.predict(pd.DataFrame([req.model_dump(exclude={"clientnum"})]))
        if i >= warmup:
            lat.append((time.perf_counter() - t0) * 1000)
    return pct(lat), lat


def bench_http(url: str, n: int = 1000, warmup: int = 50):
    import requests

    payloads = _payloads(n + warmup)
    lat, errors = [], 0
    with requests.Session() as s:
        for i, p in enumerate(payloads):
            t0 = time.perf_counter()
            r = s.post(f"{url.rstrip('/')}/predict", json=p, timeout=10)
            ms = (time.perf_counter() - t0) * 1000
            if i >= warmup:
                lat.append(ms)
                errors += r.status_code != 200
    out = pct(lat)
    out["error_rate"] = errors / max(len(lat), 1)
    return out


def bench_batch(pred: ChurnPredictor, sizes=(1_000, 10_000, 100_000), repeats: int = 3) -> dict:
    df = generate_synthetic(max(sizes), seed=7)[FEATURES]
    pred.predict(df.head(500))  # warm-up
    out = {}
    for n in sizes:
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            pred.predict(df.iloc[:n])
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        out[str(n)] = {"median_seconds": med, "records_per_sec": n / med}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None, help="base URL of a running API for HTTP latency")
    ap.add_argument("--n", type=int, default=2000)
    a = ap.parse_args()

    pred = ChurnPredictor()
    print(f"model: {pred.model_version} (loaded={pred.loaded})")
    inproc, lat = bench_inproc(pred, a.n)
    result = {
        "host": {"python": platform.python_version(), "machine": platform.machine(), "system": platform.system()},
        "inprocess_single_record": inproc,
        "batch": bench_batch(pred),
    }
    if a.url:
        result["http_predict"] = bench_http(a.url, min(a.n, 1000))
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "benchmark.json").write_text(json.dumps(result, indent=2))

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.hist(lat, bins=60)
    for q, c in ((50, "green"), (95, "orange"), (99, "red")):
        ax.axvline(np.percentile(lat, q), color=c, ls="--", label=f"p{q}={np.percentile(lat, q):.1f} ms")
    ax.set_xlabel("latency per request (ms)")
    ax.set_ylabel("count")
    ax.set_title("In-process single-record scoring latency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "latency_hist.png", dpi=150)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
