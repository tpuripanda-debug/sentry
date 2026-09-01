"""Spoofing detector.

Pattern: a trader posts a large, non-marketable order away from touch, an
opposite-side execution happens almost immediately after, and the large
order gets cancelled at high speed right around that execution -- the
large order was never meant to trade, it was there to move the book.

Implementation: a single pass of LEAD() window functions over each
trader+instrument's own event timeline (ordered by time) looks two events
ahead of every ADD to see whether the immediate next event is an opposite
-side TRADE and the one after that is a CANCEL of the same order, all
within a short total elapsed time. "Large" is not a hardcoded quantity --
it's qty_z from order_baseline (this trader's own rolling robust z-score
for order size on this instrument), so a trader whose normal size is small
doesn't need to post as many shares to look anomalous, and a trader who
normally posts big size does.
"""
from __future__ import annotations

import duckdb

from sentry.config import Config
from sentry.detectors.cluster import cluster_alerts

RAW_SQL = """
CREATE OR REPLACE TEMP TABLE spoofing_raw AS
WITH seq AS (
    SELECT *,
        LEAD(event_type, 1) OVER w AS next1_type,
        LEAD(side, 1)       OVER w AS next1_side,
        LEAD(ts, 1)         OVER w AS next1_ts,
        LEAD(event_type, 2) OVER w AS next2_type,
        LEAD(order_id, 2)   OVER w AS next2_order,
        LEAD(ts, 2)         OVER w AS next2_ts
    FROM events
    WINDOW w AS (PARTITION BY trader_id, instrument ORDER BY ts, event_id)
),
candidates AS (
    SELECT s.trader_id, s.account_id, s.instrument, s.order_id,
           s.ts AS window_start, s.next2_ts AS window_end,
           ob.qty_z AS score
    FROM seq s
    JOIN order_baseline ob ON ob.order_id = s.order_id
    WHERE s.event_type = 'ADD'
      AND s.next1_type = 'TRADE' AND s.next1_side IS NOT NULL AND s.next1_side <> s.side
      AND s.next2_type = 'CANCEL' AND s.next2_order = s.order_id
      AND s.next2_ts IS NOT NULL
      AND DATE_DIFF('millisecond', s.ts, s.next2_ts) < {max_episode_ms}
      AND ob.qty_z > {qty_z_threshold}
)
SELECT * FROM candidates
"""


def run(con: duckdb.DuckDBPyConnection, cfg: Config, append: bool = False) -> int:
    con.execute(RAW_SQL.format(max_episode_ms=8000, qty_z_threshold=cfg.z_alert_threshold))
    n = cluster_alerts(con, "spoofing_raw", "spoofing", gap_seconds=30, append=append,
                        partition_cols=("trader_id", "instrument"))
    return n
