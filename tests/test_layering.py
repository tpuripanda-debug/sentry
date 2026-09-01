from tests.conftest import make_db
from tests import fixtures
from sentry.detectors import layering


def test_known_layering_fires(cfg):
    events_df = fixtures.layering_positive()
    con, _ = make_db(events_df)
    n = layering.run(con, cfg, append=False)
    assert n >= 1
    alerts = con.execute("SELECT * FROM alerts WHERE detector='layering'").df()
    assert (alerts["trader_id"] == 3).any()


def test_benign_lookalike_does_not_fire(cfg):
    events_df = fixtures.layering_benign_lookalike()
    con, _ = make_db(events_df)
    n = layering.run(con, cfg, append=False)
    assert n == 0
