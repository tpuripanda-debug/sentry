"""Per-trader / per-instrument statistical baselining.

Builds three tables entirely with SQL window functions:
  1. order_lifecycle   -- one row per order: add/terminal timestamps, side,
                           price, qty, cancel flag, lifetime in seconds.
  2. bucket_stats       -- per trader x instrument x 5-minute bucket:
                           order count, cancel rate, order-to-trade ratio,
                           average quote lifetime.
  3. bucket_baseline    -- rolling (trailing-window) median + MAD of each
                           bucket_stats metric, computed PER TRADER PER
                           INSTRUMENT via a window frame (ROWS BETWEEN N
                           PRECEDING AND 1 PRECEDING, so a bucket is never
                           scored against itself), turned into a robust
                           z-score: (x - rolling_median) / (1.4826*MAD).

This is what makes "large" / "fast" / "high cancel rate" relative to each
trader's own normal behaviour instead of a single hardcoded global
threshold -- a trader who always cancels 80% of orders needs a much bigger
spike than one who cancels 5% to trip the same z-score.
"""
from __future__ import annotations

import duckdb

from sentry.config import Config

ORDER_LIFECYCLE_SQL = """
CREATE OR REPLACE TABLE order_lifecycle AS
WITH adds AS (
    SELECT order_id, trader_id, account_id, instrument, side, price AS add_price,
           qty AS add_qty, ts AS ts_add
    FROM events WHERE event_type = 'ADD'
),
terminal AS (
    SELECT order_id, event_type AS terminal_type, ts AS ts_terminal,
           ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY ts DESC) AS rn
    FROM events WHERE event_type IN ('CANCEL', 'TRADE')
)
SELECT a.order_id, a.trader_id, a.account_id, a.instrument, a.side,
       a.add_price, a.add_qty, a.ts_add,
       t.terminal_type, t.ts_terminal,
       DATE_DIFF('millisecond', a.ts_add, t.ts_terminal) / 1000.0 AS lifetime_seconds,
       CASE WHEN t.terminal_type = 'CANCEL' THEN 1 ELSE 0 END AS is_cancel,
       CASE WHEN t.terminal_type = 'TRADE' THEN 1 ELSE 0 END AS is_trade
FROM adds a
JOIN terminal t ON a.order_id = t.order_id AND t.rn = 1
"""

BUCKET_STATS_SQL = """
CREATE OR REPLACE TABLE bucket_stats AS
SELECT
    trader_id, instrument,
    time_bucket(INTERVAL '5 minutes', ts_add) AS bucket,
    COUNT(*) AS n_orders,
    SUM(is_cancel) AS n_cancels,
    SUM(is_trade) AS n_trades,
    SUM(is_cancel) * 1.0 / COUNT(*) AS cancel_rate,
    COUNT(*) * 1.0 / NULLIF(SUM(is_trade), 0) AS order_to_trade_ratio,
    AVG(lifetime_seconds) AS avg_lifetime_seconds
FROM order_lifecycle
GROUP BY trader_id, instrument, time_bucket(INTERVAL '5 minutes', ts_add)
"""

# rolling window: trailing 12 buckets (~1 hour) preceding the current one,
# per trader per instrument, ordered by time -- never includes itself.
# NB: DuckDB (like standard SQL) won't let one window-function call be
# nested inside another window-function call in the same SELECT, so the
# rolling-median and rolling-MAD stages are split into two CTE layers: stage
# 1 materializes the trailing rolling median as a plain column, stage 2
# takes |x - that column| (ordinary row-wise arithmetic, not a window call)
# and rolls MEDIAN() OVER the same window frame on top of it.
BUCKET_BASELINE_SQL = """
CREATE OR REPLACE TABLE bucket_baseline AS
WITH medians AS (
    SELECT *,
        MEDIAN(cancel_rate) OVER w AS roll_med_cancel,
        MEDIAN(order_to_trade_ratio) OVER w AS roll_med_ratio,
        MEDIAN(avg_lifetime_seconds) OVER w AS roll_med_life,
        COUNT(*) OVER w AS n_prior_buckets
    FROM bucket_stats
    WINDOW w AS (PARTITION BY trader_id, instrument ORDER BY bucket
                 ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING)
),
deviations AS (
    SELECT *,
        ABS(cancel_rate - roll_med_cancel) AS abs_dev_cancel,
        ABS(order_to_trade_ratio - roll_med_ratio) AS abs_dev_ratio,
        ABS(avg_lifetime_seconds - roll_med_life) AS abs_dev_life
    FROM medians
),
mads AS (
    SELECT *,
        MEDIAN(abs_dev_cancel) OVER w AS roll_mad_cancel,
        MEDIAN(abs_dev_ratio) OVER w AS roll_mad_ratio,
        MEDIAN(abs_dev_life) OVER w AS roll_mad_life
    FROM deviations
    WINDOW w AS (PARTITION BY trader_id, instrument ORDER BY bucket
                 ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING)
)
SELECT *,
    (cancel_rate - roll_med_cancel) / NULLIF(1.4826 * roll_mad_cancel, 0) AS cancel_rate_z,
    (order_to_trade_ratio - roll_med_ratio) / NULLIF(1.4826 * roll_mad_ratio, 0) AS ratio_z,
    (avg_lifetime_seconds - roll_med_life) / NULLIF(1.4826 * roll_mad_life, 0) AS lifetime_z
FROM mads
"""

# order-level rolling baseline (finer grain than the 5-min bucket): trailing
# 50 orders per trader+instrument, used to size-check individual orders
# (qty_z) and score individual order lifetimes (lifetime_z_order).
ORDER_BASELINE_SQL = """
CREATE OR REPLACE TABLE order_baseline AS
WITH medians AS (
    SELECT *,
        MEDIAN(add_qty) OVER w AS roll_med_qty,
        MEDIAN(lifetime_seconds) OVER w AS roll_med_life_o,
        COUNT(*) OVER w AS n_prior_orders
    FROM order_lifecycle
    WINDOW w AS (PARTITION BY trader_id, instrument ORDER BY ts_add
                 ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING)
),
deviations AS (
    SELECT *,
        ABS(add_qty - roll_med_qty) AS abs_dev_qty,
        ABS(lifetime_seconds - roll_med_life_o) AS abs_dev_life_o
    FROM medians
),
mads AS (
    SELECT *,
        MEDIAN(abs_dev_qty) OVER w AS roll_mad_qty,
        MEDIAN(abs_dev_life_o) OVER w AS roll_mad_life_o
    FROM deviations
    WINDOW w AS (PARTITION BY trader_id, instrument ORDER BY ts_add
                 ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING)
)
SELECT *,
    (add_qty - roll_med_qty) / NULLIF(1.4826 * roll_mad_qty, 0) AS qty_z,
    (lifetime_seconds - roll_med_life_o) / NULLIF(1.4826 * roll_mad_life_o, 0) AS lifetime_z_order
FROM mads
"""


def compute_baselines(con: duckdb.DuckDBPyConnection, cfg: Config) -> None:
    con.execute(ORDER_LIFECYCLE_SQL)
    con.execute(BUCKET_STATS_SQL)
    con.execute(BUCKET_BASELINE_SQL)
    con.execute(ORDER_BASELINE_SQL)
