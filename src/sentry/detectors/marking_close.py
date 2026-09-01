"""Marking-the-close detector (optional 4th pattern).

Pattern: a trader executes a cluster of trades in the closing minutes of
the session, walking the price in one consistent direction, to influence
the closing print (used as a mark for valuations, indices, or margin).

Implementation: a MAX(ts) OVER (window function, partitioned by
instrument+day) locates each instrument's own last trade of the day so
"near the close" is derived from the data, not a hardcoded wall-clock
time. A LAG(price)/LAG(side) window function over each trader's own trades
that day checks whether consecutive trades keep pushing price the same
direction; a run of several same-direction trades right before the
instrument's close is flagged.
"""
from __future__ import annotations

import duckdb

from sentry.config import Config
from sentry.detectors.cluster import cluster_alerts

RAW_SQL = """
CREATE OR REPLACE TEMP TABLE marking_close_raw AS
WITH trades AS (
    SELECT *, DATE_TRUNC('day', ts) AS trade_day
    FROM events WHERE event_type = 'TRADE'
),
day_end AS (
    SELECT *, MAX(ts) OVER (PARTITION BY instrument, trade_day) AS instrument_day_end
    FROM trades
),
near_close AS (
    SELECT *, DATE_DIFF('second', ts, instrument_day_end) AS secs_to_close
    FROM day_end
    WHERE DATE_DIFF('second', ts, instrument_day_end) <= {close_window_s}
),
seq AS (
    SELECT *,
        LAG(price) OVER (PARTITION BY trader_id, instrument, trade_day ORDER BY ts) AS prev_price,
        LAG(side)  OVER (PARTITION BY trader_id, instrument, trade_day ORDER BY ts) AS prev_side
    FROM near_close
),
scored AS (
    SELECT *,
        CASE WHEN prev_price IS NOT NULL AND side = prev_side
                  AND ((side = 'BUY' AND price > prev_price) OR (side = 'SELL' AND price < prev_price))
             THEN 1 ELSE 0 END AS is_directional
    FROM seq
),
agg AS (
    SELECT trader_id, account_id, instrument, trade_day,
           MIN(ts) AS window_start, MAX(ts) AS window_end,
           COUNT(*) AS n_trades, SUM(is_directional) AS n_directional
    FROM scored
    GROUP BY trader_id, account_id, instrument, trade_day
)
SELECT trader_id, account_id, instrument,
       CAST(EPOCH_MS(window_start) AS BIGINT) AS order_id,
       window_start, window_end,
       (n_directional * 1.0 / NULLIF(n_trades, 0)) AS score
FROM agg
WHERE n_trades >= {min_trades} AND (n_directional * 1.0 / NULLIF(n_trades, 0)) >= {min_directional_frac}
"""


def run(con: duckdb.DuckDBPyConnection, cfg: Config, append: bool = True) -> int:
    con.execute(RAW_SQL.format(close_window_s=300, min_trades=3, min_directional_frac=0.6))
    n = cluster_alerts(con, "marking_close_raw", "marking_the_close", gap_seconds=600, append=append,
                        partition_cols=("trader_id", "instrument"))
    return n
