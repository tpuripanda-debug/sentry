"""Account-linkage graph.

Builds a networkx graph over accounts using only observable data (never the
generator's hidden `true_cluster_id` ground truth):
  1. Shared KYC-style attributes -- accounts that share an email_hash or
     ip_hash get an edge (this is the kind of thing a real surveillance
     team would pull from onboarding/KYC data).
  2. Repeated counterparty trading -- accounts that trade with each other
     unusually often (>= a minimum trade count, or making up a large share
     of one account's trading) get an edge, computed straight from the
     `events` table.

Connected components of this graph become "entity clusters": groups of
accounts inferred to be economically related. `account_clusters` is written
back to DuckDB so cross_account_wash.py can join against it.
"""
from __future__ import annotations

import duckdb
import networkx as nx
import pandas as pd

from sentry.config import Config


def _shared_attribute_edges(meta_df: pd.DataFrame) -> list[tuple[int, int]]:
    edges = []
    for col in ("email_hash", "ip_hash"):
        for _, group in meta_df.groupby(col):
            if len(group) < 2:
                continue
            ids = group["account_id"].tolist()
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    edges.append((ids[i], ids[j]))
    return edges


def _counterparty_edges(con: duckdb.DuckDBPyConnection, cfg: Config, lp_account_ids: set[int]) -> list[tuple[int, int, int]]:
    df = con.execute("""
        SELECT LEAST(account_id, contra_account_id) AS a,
               GREATEST(account_id, contra_account_id) AS b,
               COUNT(*) AS n_trades
        FROM events
        WHERE event_type = 'TRADE' AND account_id <> contra_account_id
        GROUP BY 1, 2
    """).df()
    if df.empty:
        return []
    df = df[~df["a"].isin(lp_account_ids) & ~df["b"].isin(lp_account_ids)]

    # per-account total trade counts, to evaluate the "share of one account's
    # trades that hit this counterparty" condition
    totals = con.execute("""
        SELECT account_id, COUNT(*) AS n
        FROM events WHERE event_type = 'TRADE'
        GROUP BY account_id
    """).df().set_index("account_id")["n"].to_dict()

    edges = []
    for _, row in df.iterrows():
        a, b, n = int(row.a), int(row.b), int(row.n_trades)
        share_a = n / totals.get(a, 1)
        share_b = n / totals.get(b, 1)
        if n >= cfg.counterparty_edge_min_trades or max(share_a, share_b) >= cfg.counterparty_edge_share_threshold:
            edges.append((a, b, n))
    return edges


def build_account_graph(con: duckdb.DuckDBPyConnection, cfg: Config, meta_df: pd.DataFrame) -> nx.Graph:
    lp_account_ids = set(meta_df.loc[meta_df["email_hash"].str.startswith("lp"), "account_id"].tolist())

    real_accounts = meta_df.loc[~meta_df["account_id"].isin(lp_account_ids), "account_id"].tolist()

    G = nx.Graph()
    G.add_nodes_from(real_accounts)

    for a, b in _shared_attribute_edges(meta_df[meta_df["account_id"].isin(real_accounts)]):
        G.add_edge(a, b, kind="shared_attribute")

    for a, b, n in _counterparty_edges(con, cfg, lp_account_ids):
        if G.has_edge(a, b):
            G[a][b]["kind"] = "shared_attribute+counterparty"
            G[a][b]["n_trades"] = n
        else:
            G.add_edge(a, b, kind="counterparty", n_trades=n)

    components = [c for c in nx.connected_components(G) if len(c) >= 2]
    rows = []
    for cluster_id, members in enumerate(components):
        for m in members:
            rows.append(dict(account_id=int(m), cluster_id=cluster_id))
    clusters_df = pd.DataFrame(rows, columns=["account_id", "cluster_id"])

    con.register("clusters_stage", clusters_df)
    con.execute("CREATE OR REPLACE TABLE account_clusters AS SELECT * FROM clusters_stage")
    con.unregister("clusters_stage")

    G.graph["n_components"] = len(components)
    return G
