from tests.conftest import make_db
from tests import fixtures
from sentry.detectors import spoofing


def test_known_spoof_fires(cfg):
    events_df = fixtures.spoofing_positive()
    con, _ = make_db(events_df)
    n = spoofing.run(con, cfg, append=False)
    assert n >= 1
    alerts = con.execute("SELECT * FROM alerts WHERE detector='spoofing'").df()
    assert len(alerts) >= 1
    assert (alerts["trader_id"] == 1).any()


def test_benign_lookalike_does_not_fire(cfg):
    events_df = fixtures.spoofing_benign_lookalike()
    con, _ = make_db(events_df)
    n = spoofing.run(con, cfg, append=False)
    assert n == 0
