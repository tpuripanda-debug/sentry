from tests.conftest import make_db
from tests import fixtures
from sentry.detectors import marking_close


def test_known_marking_the_close_fires(cfg):
    events_df = fixtures.marking_close_positive()
    con, _ = make_db(events_df)
    n = marking_close.run(con, cfg, append=False)
    assert n >= 1
    alerts = con.execute("SELECT * FROM alerts WHERE detector='marking_the_close'").df()
    assert (alerts["trader_id"] == 20).any()


def test_benign_two_way_trading_does_not_fire(cfg):
    events_df = fixtures.marking_close_benign_lookalike()
    con, _ = make_db(events_df)
    n = marking_close.run(con, cfg, append=False)
    assert n == 0
