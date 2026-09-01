"""Single-account wash trading detector.

Pattern: an account trades with itself (its own two orders cross) so
volume/turnover is manufactured with no real change in beneficial
ownership. This is the baseline "one account at a time" view -- deliberately
kept separate from the cross-account/graph detector so the evaluation can
show, with real numbers, what the graph adds on top of it.

Implementation: flag TRADE events where account_id = contra_account_id,
then confirm (via a RANGE time-window function) that the account's net
signed position in that instrument over the surrounding minute is close to
zero despite the traded volume -- a round trip, not a directional trade
that happened to self-cross once by coincidence.
"""
from __future__ import annotations

import duckdb

from sentry.config import Config
from sentry.detectors.cluster import cluster_alerts

RAW_SQL = """
CREATE OR REPLACE TEMP TABLE wash_raw AS
WITH trades AS (
    SELECT *,
        SUM(CASE WHEN side = 'BUY' THEN qty ELSE -qty END)
            OVER (PARTITION BY account_id, instrument ORDER BY ts
                  RANGE BETWEEN INTERVAL {net_window_s} SECOND PRECEDING AND CURRENT ROW) AS net_signed_qty_window,
        SUM(qty) OVER (PARTITION BY account_id, instrument ORDER BY ts
                       RANGE BETWEEN INTERVAL {net_window_s} SECOND PRECEDING AND CURRENT ROW) AS gross_qty_window
    FROM events
    WHERE event_type = 'TRADE'
)
SELECT trader_id, account_id, instrument, order_id, ts AS window_start, ts AS window_end,
       1.0 - (ABS(net_signed_qty_window) * 1.0 / NULLIF(gross_qty_window, 0)) AS score
FROM trades
WHERE account_id = contra_account_id
  AND gross_qty_window > 0
  AND (ABS(net_signed_qty_window) * 1.0 / NULLIF(gross_qty_window, 0)) <= {max_net_fraction}
"""


def run(con: duckdb.DuckDBPyConnection, cfg: Config, append: bool = True) -> int:
    con.execute(RAW_SQL.format(net_window_s=60, max_net_fraction=0.2))
    n = cluster_alerts(con, "wash_raw", "wash_trading", gap_seconds=60, append=append,
                        partition_cols=("trader_id", "instrument"))
    return n
