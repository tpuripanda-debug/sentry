from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sentry.config import TINY  # noqa: E402
from sentry import db, baseline  # noqa: E402


def make_db(events_df: pd.DataFrame, meta_df: pd.DataFrame | None = None):
    events_df = events_df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    events_df.insert(0, "event_id", range(len(events_df)))
    truth_df = pd.DataFrame(columns=[
        "episode_id", "abuse_type", "trader_id", "account_id", "cluster_id",
        "instrument", "start_ts", "end_ts", "accounts_involved",
    ])
    if meta_df is None:
        traders = events_df["trader_id"].unique()
        meta_df = pd.DataFrame([
            dict(account_id=int(t), trader_id=int(t), email_hash=f"u{t}", phone_hash=f"u{t}",
                 ip_hash=f"u{t}", true_cluster_id=-1)
            for t in traders
        ] + [dict(account_id=999, trader_id=999, email_hash="lp999", phone_hash="lp999",
                   ip_hash="lp999", true_cluster_id=-1)])
    con = db.connect(":memory:")
    db.load(con, events_df, truth_df, meta_df)
    baseline.compute_baselines(con, TINY)
    return con, meta_df


@pytest.fixture
def cfg():
    return TINY
