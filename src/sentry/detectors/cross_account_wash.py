"""Cross-account wash trading detector -- the graph-dependent one.

Pattern: the SAME real-world entity operates two (or more) accounts, under
different trader logins, that trade with each other. Looked at one account
at a time each side looks like a normal, unremarkable, roughly-balanced
book -- neither account self-trades, so `wash_trading.py` (single-account)
never fires on either of them. The only way to see it is to know the two
accounts are linked and then look at trading BETWEEN them.

Implementation: requires `account_clusters` (built by graph.py from shared
KYC-style metadata + repeated-counterparty edges, see graph.py) to already
exist in the database. Joins every TRADE to both sides' cluster id and
flags trades between two *different* accounts in the *same* cluster, using
the same net-signed-position-over-a-rolling-window logic as the single
-account detector to confirm it's a round trip and not a one-off.
"""
from __future__ import annotations

import duckdb

from sentry.config import Config
from sentry.detectors.cluster import cluster_alerts

RAW_SQL = """
CREATE OR REPLACE TEMP TABLE cross_wash_raw AS
WITH linked_trades AS (
    SELECT e.*, c1.cluster_id AS cluster_id
    FROM events e
    JOIN account_clusters c1 ON c1.account_id = e.account_id
    JOIN account_clusters c2 ON c2.account_id = e.contra_account_id
    WHERE e.event_type = 'TRADE'
      AND e.account_id <> e.contra_account_id
      AND c1.cluster_id = c2.cluster_id
      AND c1.cluster_id >= 0
),
netted AS (
    SELECT *,
        SUM(CASE WHEN side = 'BUY' THEN qty ELSE -qty END)
            OVER (PARTITION BY cluster_id, instrument ORDER BY ts
                  RANGE BETWEEN INTERVAL {net_window_s} SECOND PRECEDING AND CURRENT ROW) AS net_signed_qty_window,
        SUM(qty) OVER (PARTITION BY cluster_id, instrument ORDER BY ts
                       RANGE BETWEEN INTERVAL {net_window_s} SECOND PRECEDING AND CURRENT ROW) AS gross_qty_window
    FROM linked_trades
)
SELECT -1 AS trader_id, account_id, cluster_id, instrument, order_id, ts AS window_start, ts AS window_end,
       1.0 - (ABS(net_signed_qty_window) * 1.0 / NULLIF(gross_qty_window, 0)) AS score
FROM netted
WHERE gross_qty_window > 0
  AND (ABS(net_signed_qty_window) * 1.0 / NULLIF(gross_qty_window, 0)) <= {max_net_fraction}
"""


def run(con: duckdb.DuckDBPyConnection, cfg: Config, append: bool = True) -> int:
    has_clusters = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'account_clusters'"
    ).fetchone()[0]
    if not has_clusters:
        raise RuntimeError("account_clusters not built yet -- run graph.build_account_graph() first")
    con.execute(RAW_SQL.format(net_window_s=60, max_net_fraction=0.2))
    n = cluster_alerts(con, "cross_wash_raw", "wash_trading_cross_account", gap_seconds=60, append=append,
                        partition_cols=("cluster_id", "instrument"))
    return n
