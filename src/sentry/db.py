"""DuckDB loading helpers. DuckDB is used (not Postgres) because it's
embedded/file-based -- no server to stand up -- while giving full SQL window
function support (LAG/LEAD, ROWS BETWEEN, PARTITION BY) at the scale this
project needs. Swapping to Postgres would only mean changing the connection
string; every detector query below is standard SQL.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd


def connect(db_path: str | Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(db_path))
    return con


def load(con: duckdb.DuckDBPyConnection, events_df: pd.DataFrame, truth_df: pd.DataFrame, meta_df: pd.DataFrame) -> None:
    con.register("events_stage", events_df)
    con.execute("CREATE OR REPLACE TABLE events AS SELECT * FROM events_stage")
    con.unregister("events_stage")

    con.register("truth_stage", truth_df)
    con.execute("CREATE OR REPLACE TABLE ground_truth AS SELECT * FROM truth_stage")
    con.unregister("truth_stage")

    con.register("meta_stage", meta_df)
    con.execute("CREATE OR REPLACE TABLE account_metadata AS SELECT * FROM meta_stage")
    con.unregister("meta_stage")

    con.execute("CREATE INDEX IF NOT EXISTS idx_events_trader ON events(trader_id, instrument, ts)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_events_account ON events(account_id, ts)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_events_order ON events(order_id)")
