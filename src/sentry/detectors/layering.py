"""Layering detector.

Pattern: multiple resting orders stacked at different price levels on one
side (never meant to fill), a real execution happens on the OPPOSITE side,
and the stacked levels are pulled right after -- the stack existed to
pressure the book into that fill, not to trade themselves.

Implementation: anchor on every TRADE, then join the same trader+instrument
order lifecycle for orders on the opposite side (i.e. same side as the
potential stack) added in the preceding time window. If there are several
(>=3) such orders and most of them get cancelled shortly after the trade,
that's a layering island. The count/cancel-rate is compared with
order_baseline's rolling qty_z so an unusually large stack (vs this
trader's own normal order sizes) scores higher.
"""
from __future__ import annotations

import duckdb

from sentry.config import Config
from sentry.detectors.cluster import cluster_alerts

RAW_SQL = """
CREATE OR REPLACE TEMP TABLE layering_raw AS
WITH trades AS (
    SELECT event_id AS trade_event_id, trader_id, account_id, instrument, side, ts AS trade_ts
    FROM events WHERE event_type = 'TRADE'
),
stack AS (
    SELECT t.trade_event_id, t.trader_id, t.account_id, t.instrument, t.trade_ts,
           ol.order_id, ol.ts_add, ol.ts_terminal, ol.terminal_type, ob.qty_z
    FROM trades t
    JOIN order_lifecycle ol
      ON ol.trader_id = t.trader_id AND ol.instrument = t.instrument AND ol.side <> t.side
     AND ol.ts_add BETWEEN t.trade_ts - INTERVAL {pre_window_s} SECOND AND t.trade_ts
    JOIN order_baseline ob ON ob.order_id = ol.order_id
),
agg AS (
    SELECT trade_event_id, trader_id, account_id, instrument, trade_ts,
           MIN(ts_add) AS first_add_ts,
           COUNT(*) AS n_stacked,
           SUM(CASE WHEN terminal_type = 'CANCEL'
                     AND ts_terminal BETWEEN trade_ts AND trade_ts + INTERVAL {post_window_s} SECOND
                    THEN 1 ELSE 0 END) AS n_cancelled_after,
           MAX(ts_terminal) AS last_terminal_ts,
           AVG(qty_z) AS avg_qty_z,
           STRING_AGG(DISTINCT CAST(order_id AS VARCHAR), ',') AS stacked_order_ids
    FROM stack
    GROUP BY trade_event_id, trader_id, account_id, instrument, trade_ts
)
SELECT trader_id, account_id, instrument,
       CAST(trade_event_id AS BIGINT) AS order_id,
       first_add_ts AS window_start, last_terminal_ts AS window_end,
       (n_cancelled_after * 1.0 / NULLIF(n_stacked, 0)) * (1.0 + GREATEST(avg_qty_z, 0)) AS score
FROM agg
WHERE n_stacked >= {min_levels}
  AND (n_cancelled_after * 1.0 / NULLIF(n_stacked, 0)) >= {min_cancel_completion}
"""


def run(con: duckdb.DuckDBPyConnection, cfg: Config, append: bool = True) -> int:
    con.execute(RAW_SQL.format(pre_window_s=5, post_window_s=5, min_levels=3, min_cancel_completion=0.75))
    n = cluster_alerts(con, "layering_raw", "layering", gap_seconds=30, append=append,
                        partition_cols=("trader_id", "instrument"))
    return n
