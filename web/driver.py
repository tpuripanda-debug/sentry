"""Browser driver for the live demo.

Runs inside Pyodide (CPython compiled to WebAssembly). It calls the same
`sentry.pipeline.run` that produces EVALUATION.md, unmodified, on a scaled
down Config (the 2M-event headline run needs more memory than a browser
tab should take). Every number on the page comes from this run.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import uuid

import duckdb

from sentry import pipeline
from sentry.config import FULL

_last_alerts = None


def _scaled(n_orders: int, seed: int):
    f = n_orders / FULL.n_normal_orders
    ep = lambda n: max(2, round(n * f * 4))  # keep enough episodes to score at small scale
    return dataclasses.replace(
        FULL,
        seed=seed,
        n_normal_orders=n_orders,
        trading_days=max(2, round(FULL.trading_days * f * 4)),
        n_spoofing_episodes=ep(FULL.n_spoofing_episodes),
        n_layering_episodes=ep(FULL.n_layering_episodes),
        n_wash_episodes=ep(FULL.n_wash_episodes),
        n_cross_account_wash_episodes=ep(FULL.n_cross_account_wash_episodes),
        n_marking_close_episodes=ep(FULL.n_marking_close_episodes),
    )


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else x


def run(n_orders: int, seed: int) -> str:
    cfg = _scaled(int(n_orders), int(seed))

    # Keep a handle on the alerts table: pipeline.run closes its connection,
    # so read the sample alerts from a connection we own via a db path.
    db_path = os.path.join(os.environ.get("SENTRY_DEMO_DB_DIR", "/tmp"), f"sentry-demo-{uuid.uuid4().hex}.duckdb")
    try:
        result = pipeline.run(cfg, db_path)
        con = duckdb.connect(db_path, read_only=True)
        alerts = con.execute(
            "SELECT detector, trader_id, account_id, instrument, window_start, window_end, "
            "ROUND(score, 2) AS score, n_raw_hits FROM alerts ORDER BY window_start LIMIT 2000"
        ).df()
        con.close()
    finally:
        for suffix in ("", ".wal"):
            if os.path.exists(db_path + suffix):
                os.remove(db_path + suffix)

    sample = []
    per_det = {}
    for _, a in alerts.iterrows():
        if per_det.get(a.detector, 0) >= 4:
            continue
        per_det[a.detector] = per_det.get(a.detector, 0) + 1
        sample.append({k: str(a[k]) for k in alerts.columns})

    ev = result["eval_df"]
    return json.dumps({
        "n_events": int(result["n_events"]),
        "n_episodes": int(result["n_ground_truth_episodes"]),
        "n_accounts": int(result["n_accounts"]),
        "n_components": int(result["n_graph_components"]),
        "timings": {k: float(v) for k, v in result["timings"].items()},
        "eval": [
            {
                "detector": r.detector,
                "episodes": int(r.n_ground_truth_episodes),
                "alerts": int(r.n_alerts),
                "caught": int(r.episodes_caught),
                "missed": int(r.episodes_missed),
                "precision": _num(float(r.precision)),
                "recall": _num(float(r.recall)),
                "f1": _num(float(r.f1)),
            }
            for r in ev.itertuples()
        ],
        "delta": {k: _num(float(v)) if isinstance(v, float) else int(v) for k, v in result["delta"].items()},
        "sample_alerts": sample,
    })
