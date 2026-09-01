"""End-to-end pipeline: generate -> load -> baseline -> graph -> detect -> evaluate.

Run as: python -m sentry.pipeline --scale full --db data/sentry.duckdb
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from sentry.config import FULL, TINY, Config
from sentry import generator, db, baseline, graph, evaluate
from sentry.detectors import spoofing, layering, wash_trading, cross_account_wash, marking_close


def run(cfg: Config, db_path: str, evaluation_md_path: str | None = None) -> dict:
    timings = {}

    t0 = time.time()
    events_df, truth_df, meta_df = generator.generate(cfg)
    timings["generate_s"] = time.time() - t0
    n_events = len(events_df)

    t0 = time.time()
    con = db.connect(db_path)
    db.load(con, events_df, truth_df, meta_df)
    timings["load_s"] = time.time() - t0

    t0 = time.time()
    baseline.compute_baselines(con, cfg)
    timings["baseline_s"] = time.time() - t0

    t0 = time.time()
    G = graph.build_account_graph(con, cfg, meta_df)
    timings["graph_s"] = time.time() - t0

    t0 = time.time()
    n_spoof = spoofing.run(con, cfg, append=False)
    n_layer = layering.run(con, cfg, append=True)
    n_wash = wash_trading.run(con, cfg, append=True)
    n_cross = cross_account_wash.run(con, cfg, append=True)
    n_mark = marking_close.run(con, cfg, append=True)
    timings["detect_s"] = time.time() - t0

    alerts_df = con.execute("SELECT * FROM alerts").df()

    t0 = time.time()
    eval_df = evaluate.evaluate(alerts_df, truth_df)
    delta = evaluate.single_vs_graph_delta(alerts_df, truth_df)
    timings["evaluate_s"] = time.time() - t0

    timings["total_pipeline_s"] = sum(timings.values())

    result = dict(
        n_events=n_events,
        n_ground_truth_episodes=len(truth_df),
        n_accounts=len(meta_df),
        n_graph_components=G.graph.get("n_components", 0),
        alert_counts=dict(spoofing=n_spoof, layering=n_layer, wash_trading=n_wash,
                           wash_trading_cross_account=n_cross, marking_the_close=n_mark),
        timings=timings,
        eval_df=eval_df,
        delta=delta,
    )

    if evaluation_md_path:
        write_evaluation_md(evaluation_md_path, cfg, result)

    con.close()
    return result


def write_evaluation_md(path: str, cfg: Config, result: dict) -> None:
    eval_df: pd.DataFrame = result["eval_df"]
    delta = result["delta"]
    timings = result["timings"]

    lines = []
    lines.append("# EVALUATION.md")
    lines.append("")
    lines.append("These numbers were produced by `./run_pipeline.sh` against the generated,")
    lines.append("synthetic labelled dataset described below. They are measured, not tuned to")
    lines.append("a target -- see README.md for what this does and does not prove.")
    lines.append("")
    lines.append("## Dataset")
    lines.append("")
    lines.append(f"- Total events generated: **{result['n_events']:,}**")
    lines.append(f"- Ground-truth abuse episodes injected: **{result['n_ground_truth_episodes']:,}**")
    lines.append(f"- Accounts (incl. liquidity-provider counterparties): **{result['n_accounts']:,}**")
    lines.append(f"- Account-linkage graph connected components (size >= 2): **{result['n_graph_components']:,}**")
    lines.append("")
    lines.append("## Pipeline timing (this run)")
    lines.append("")
    lines.append("| stage | seconds |")
    lines.append("|---|---|")
    for k, v in timings.items():
        lines.append(f"| {k} | {v:.2f} |")
    lines.append("")
    lines.append("## Detector precision / recall / F1 (against injected ground truth)")
    lines.append("")
    lines.append("| detector | ground-truth episodes | alerts raised | episodes caught | episodes missed | precision | recall | F1 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for _, r in eval_df.iterrows():
        def fmt(x):
            return "n/a" if pd.isna(x) else f"{x:.3f}"
        lines.append(f"| {r.detector} | {r.n_ground_truth_episodes} | {r.n_alerts} | {r.episodes_caught} | "
                      f"{r.episodes_missed} | {fmt(r.precision)} | {fmt(r.recall)} | {fmt(r.f1)} |")
    lines.append("")
    lines.append("## Single-account vs. graph-linked detection (the explicit delta)")
    lines.append("")
    lines.append(f"- Cross-account wash-trading episodes injected: **{delta['n_cross_account_episodes']}**")
    lines.append(f"- Caught by the single-account wash detector alone: **{delta['caught_by_single_account_detector']}** "
                 f"(recall {delta['recall_single_account']:.3f})")
    lines.append(f"- Caught once the account-linkage graph is used: **{delta['caught_by_graph_detector']}** "
                 f"(recall {delta['recall_graph']:.3f})")
    lines.append(f"- Delta attributable to the graph: **+{delta['delta_episodes']} episodes**")
    lines.append("")
    lines.append("## Honesty notes")
    lines.append("")
    lines.append("- Numbers above come directly from this run's `eval_df` / `delta` dict -- nothing here is hand-edited.")
    lines.append("- Any detector at 0 ground-truth episodes or 0 alerts shows `n/a` for the affected ratio rather than a fabricated number.")
    lines.append("- Re-run `./run_pipeline.sh` to reproduce; the seed is fixed in `sentry/config.py` so results are deterministic run-to-run on the same code.")
    lines.append("")

    Path(path).write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["tiny", "full"], default="full")
    ap.add_argument("--db", default="data/sentry.duckdb")
    ap.add_argument("--eval-md", default="EVALUATION.md")
    args = ap.parse_args()

    cfg = TINY if args.scale == "tiny" else FULL
    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    result = run(cfg, args.db, args.eval_md)

    print(f"events: {result['n_events']:,}")
    print(f"ground truth episodes: {result['n_ground_truth_episodes']:,}")
    print(f"total pipeline time: {result['timings']['total_pipeline_s']:.2f}s")
    print()
    print(result["eval_df"].to_string(index=False))
    print()
    print("cross-account delta:", result["delta"])


if __name__ == "__main__":
    main()
