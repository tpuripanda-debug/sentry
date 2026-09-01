"""Shared 'gaps and islands' alert clustering.

Every detector below can fire once per qualifying order/trade event, which
would produce several raw hits inside a single abuse episode (e.g. a
spoofing episode with 4 repeats fires 4 raw candidate rows). Ground truth is
per-episode, so before scoring we collapse raw hits that are close together
in time for the same trader+instrument into one alert -- the standard SQL
"gaps and islands" pattern: order rows by time, mark a new island whenever
the gap since the previous row exceeds a threshold, then take a running
SUM() OVER (a window function) of those markers as the island id.
"""
from __future__ import annotations

import duckdb


def cluster_alerts(con: duckdb.DuckDBPyConnection, raw_table: str, detector: str, gap_seconds: float,
                    out_table: str = "alerts", append: bool = True,
                    partition_cols: tuple[str, ...] = ("trader_id", "instrument")) -> int:
    part = ", ".join(partition_cols)
    sql = f"""
    WITH ordered AS (
        SELECT *,
            LAG(window_end) OVER (PARTITION BY {part} ORDER BY window_start) AS prev_end
        FROM {raw_table}
    ),
    marked AS (
        SELECT *,
            CASE WHEN prev_end IS NULL
                 OR DATE_DIFF('second', prev_end, window_start) > {gap_seconds}
                 THEN 1 ELSE 0 END AS is_new_island
        FROM ordered
    ),
    islands AS (
        SELECT *, SUM(is_new_island) OVER (PARTITION BY {part} ORDER BY window_start
                                            ROWS UNBOUNDED PRECEDING) AS island_id
        FROM marked
    )
    SELECT '{detector}' AS detector,
           FIRST(trader_id ORDER BY window_start) AS trader_id,
           FIRST(account_id ORDER BY window_start) AS account_id,
           instrument,
           MIN(window_start) AS window_start, MAX(window_end) AS window_end,
           MAX(score) AS score, COUNT(*) AS n_raw_hits,
           STRING_AGG(DISTINCT CAST(order_id AS VARCHAR), ',') AS evidence_order_ids
    FROM islands
    GROUP BY {part}, island_id
    """
    df = con.execute(sql).df()
    table_exists = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [out_table]
    ).fetchone()[0]
    if len(df) == 0:
        if not table_exists:
            # still materialize an empty, correctly-typed alerts table so
            # downstream SELECTs (evaluation, tests) don't have to special
            # -case "no alerts raised yet"
            con.execute(f"CREATE OR REPLACE TABLE {out_table} AS SELECT * FROM ({sql}) LIMIT 0")
        return 0
    con.register("cluster_stage", df)
    if append and table_exists:
        con.execute(f"INSERT INTO {out_table} SELECT * FROM cluster_stage")
    else:
        con.execute(f"CREATE OR REPLACE TABLE {out_table} AS SELECT * FROM cluster_stage")
    con.unregister("cluster_stage")
    return len(df)
