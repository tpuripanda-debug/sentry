"""Evaluation harness: match detector alerts against injected ground truth
and compute precision/recall/F1 per detector, honestly.

Matching rule for a (ground-truth episode, alert) pair to count as a hit:
  * same abuse type as the detector targets,
  * the alert's trader_id equals the episode's trader_id, OR (for the
    cross-account episodes, which have no single trader_id) the alert's
    account_id appears in the episode's accounts_involved list,
  * the alert's time window overlaps the episode's time window widened by
    `time_tolerance_s` on each side (detector windows are built from the
    exact triggering events and can be a few seconds tighter/looser than
    the full episode span).

A ground-truth episode counts as caught (recall numerator) if at least one
alert from the matching detector hits it. An alert counts as a true
positive (precision numerator) if it hits at least one ground-truth
episode of its own type; otherwise it's a false positive.
"""
from __future__ import annotations

import pandas as pd

DETECTOR_TO_ABUSE_TYPE = {
    "spoofing": "spoofing",
    "layering": "layering",
    "wash_trading": "wash_trading",
    "wash_trading_cross_account": "wash_trading_cross_account",
    "marking_the_close": "marking_the_close",
}


def _windows_overlap(a_start, a_end, b_start, b_end, tol_s: float) -> bool:
    tol = pd.Timedelta(seconds=tol_s)
    return (a_start - tol) <= b_end and (b_start - tol) <= a_end


def _episode_matches_alert(ep: pd.Series, al: pd.Series, tol_s: float) -> bool:
    if not _windows_overlap(ep.start_ts, ep.end_ts, al.window_start, al.window_end, tol_s):
        return False
    if ep.trader_id is not None and ep.trader_id != -1:
        return ep.trader_id == al.trader_id
    # cross-account episode: match on account membership
    accounts = {int(x) for x in str(ep.accounts_involved).split(",") if x != ""}
    return al.account_id in accounts


def evaluate(alerts_df: pd.DataFrame, truth_df: pd.DataFrame, time_tolerance_s: float = 15.0) -> pd.DataFrame:
    rows = []
    for detector, abuse_type in DETECTOR_TO_ABUSE_TYPE.items():
        det_alerts = alerts_df[alerts_df["detector"] == detector].reset_index(drop=True)
        det_truth = truth_df[truth_df["abuse_type"] == abuse_type].reset_index(drop=True)

        hit_episode = [False] * len(det_truth)
        hit_alert = [False] * len(det_alerts)
        for ei, ep in det_truth.iterrows():
            for ai, al in det_alerts.iterrows():
                if _episode_matches_alert(ep, al, time_tolerance_s):
                    hit_episode[ei] = True
                    hit_alert[ai] = True

        tp_episodes = sum(hit_episode)
        fn_episodes = len(det_truth) - tp_episodes
        tp_alerts = sum(hit_alert)
        fp_alerts = len(det_alerts) - tp_alerts

        precision = tp_alerts / len(det_alerts) if len(det_alerts) else float("nan")
        recall = tp_episodes / len(det_truth) if len(det_truth) else float("nan")
        f1 = (2 * precision * recall / (precision + recall)
              if precision == precision and recall == recall and (precision + recall) > 0 else float("nan"))

        rows.append(dict(
            detector=detector, abuse_type=abuse_type,
            n_ground_truth_episodes=len(det_truth), n_alerts=len(det_alerts),
            episodes_caught=tp_episodes, episodes_missed=fn_episodes,
            true_positive_alerts=tp_alerts, false_positive_alerts=fp_alerts,
            precision=precision, recall=recall, f1=f1,
        ))
    return pd.DataFrame(rows)


def single_vs_graph_delta(alerts_df: pd.DataFrame, truth_df: pd.DataFrame, time_tolerance_s: float = 15.0) -> dict:
    """The headline comparison: how many cross-account wash episodes does the
    single-account detector (wash_trading) catch vs the graph-aware detector
    (wash_trading_cross_account), on the SAME set of cross-account truth
    episodes. This isolates exactly what the account-linkage graph adds.
    """
    cross_truth = truth_df[truth_df["abuse_type"] == "wash_trading_cross_account"].reset_index(drop=True)
    single_alerts = alerts_df[alerts_df["detector"] == "wash_trading"].reset_index(drop=True)
    graph_alerts = alerts_df[alerts_df["detector"] == "wash_trading_cross_account"].reset_index(drop=True)

    def caught_count(det_alerts):
        caught = 0
        for _, ep in cross_truth.iterrows():
            for _, al in det_alerts.iterrows():
                if _episode_matches_alert(ep, al, time_tolerance_s):
                    caught += 1
                    break
        return caught

    n_total = len(cross_truth)
    caught_single = caught_count(single_alerts)
    caught_graph = caught_count(graph_alerts)
    return dict(
        n_cross_account_episodes=n_total,
        caught_by_single_account_detector=caught_single,
        caught_by_graph_detector=caught_graph,
        recall_single_account=caught_single / n_total if n_total else float("nan"),
        recall_graph=caught_graph / n_total if n_total else float("nan"),
        delta_episodes=caught_graph - caught_single,
    )
