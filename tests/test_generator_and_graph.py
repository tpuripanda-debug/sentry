import pandas as pd

from sentry.config import TINY
from sentry import generator, db, baseline, graph


def test_generator_produces_labelled_events_matching_ground_truth():
    events_df, truth_df, meta_df = generator.generate(TINY)
    assert len(events_df) > 0
    assert len(truth_df) > 0
    # every event with an episode_id >= 0 must reference a real episode
    labelled = events_df[events_df["episode_id"] >= 0]
    assert set(labelled["episode_id"]).issubset(set(truth_df["episode_id"]))
    # every abuse_type in the events must be one the truth table also uses
    assert set(labelled["abuse_type"]) - {""} <= set(truth_df["abuse_type"])
    # event_id is a dense 0..n-1 range and events are time-sorted
    assert list(events_df["event_id"]) == list(range(len(events_df)))
    assert events_df["ts"].is_monotonic_increasing


def test_graph_recovers_injected_entity_clusters():
    events_df, truth_df, meta_df = generator.generate(TINY)
    con = db.connect(":memory:")
    db.load(con, events_df, truth_df, meta_df)
    baseline.compute_baselines(con, TINY)
    G = graph.build_account_graph(con, TINY, meta_df)

    cross_truth = truth_df[truth_df["abuse_type"] == "wash_trading_cross_account"]
    clusters = con.execute("SELECT * FROM account_clusters").df()
    found_any_pair_linked = False
    for _, ep in cross_truth.iterrows():
        a, b = [int(x) for x in ep["accounts_involved"].split(",")]
        ca = clusters.loc[clusters.account_id == a, "cluster_id"]
        cb = clusters.loc[clusters.account_id == b, "cluster_id"]
        if len(ca) and len(cb) and ca.iloc[0] == cb.iloc[0]:
            found_any_pair_linked = True
    assert found_any_pair_linked, "graph should link at least one injected cross-account wash pair"
