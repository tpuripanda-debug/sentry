from tests.conftest import make_db
from tests import fixtures
from sentry.detectors import wash_trading, cross_account_wash
from sentry import graph
from sentry.config import TINY


def test_known_wash_fires(cfg):
    events_df = fixtures.wash_positive()
    con, _ = make_db(events_df)
    n = wash_trading.run(con, cfg, append=False)
    assert n >= 1
    alerts = con.execute("SELECT * FROM alerts WHERE detector='wash_trading'").df()
    assert (alerts["account_id"] == 5).any()


def test_benign_lookalike_does_not_fire(cfg):
    events_df = fixtures.wash_benign_lookalike()
    con, _ = make_db(events_df)
    n = wash_trading.run(con, cfg, append=False)
    assert n == 0


def test_cross_account_wash_fires_and_single_account_misses_it(cfg):
    events_df, meta_df = fixtures.cross_account_wash_positive()
    con, meta_df = make_db(events_df, meta_df)
    graph.build_account_graph(con, cfg, meta_df)

    n_single = wash_trading.run(con, cfg, append=False)
    single_alerts = con.execute("SELECT * FROM alerts").df()
    assert len(single_alerts) == 0, "single-account detector should NOT catch cross-account wash trades"

    n_cross = cross_account_wash.run(con, cfg, append=False)
    cross_alerts = con.execute("SELECT * FROM alerts WHERE detector='wash_trading_cross_account'").df()
    assert len(cross_alerts) >= 1, "graph-aware detector should catch it"


def test_unlinked_accounts_do_not_trigger_cross_account_detector(cfg):
    events_df, meta_df = fixtures.cross_account_benign_lookalike()
    con, meta_df = make_db(events_df, meta_df)
    graph.build_account_graph(con, cfg, meta_df)
    clusters = con.execute("SELECT * FROM account_clusters").df()
    assert clusters.empty, "unrelated accounts trading once should not form a cluster"
