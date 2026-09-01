"""Hand-built minimal event fixtures, one pair (positive / benign lookalike)
per abuse pattern. These are constructed directly -- not via the synthetic
generator -- so each test is an independent, human-readable check of what
the SQL actually does.
"""
from __future__ import annotations

import pandas as pd

BASE_TS = pd.Timestamp("2025-03-03 10:00:00")


def _row(ts, event_type, order_id, trader_id, account_id, instrument, side, price, qty,
         contra_order_id=None, contra_account_id=None):
    return dict(ts=ts, event_type=event_type, order_id=order_id, trader_id=trader_id,
                account_id=account_id, instrument=instrument, side=side, price=price, qty=qty,
                contra_order_id=contra_order_id, contra_account_id=contra_account_id,
                episode_id=-1, abuse_type="")


def background_orders(trader_id: int, instrument: str, n: int = 60, start_order_id: int = 1000,
                       qty: int = 100, start_ts: pd.Timestamp = None):
    """n small, boring ADD->CANCEL or ADD->TRADE orders, spaced minutes apart,
    used purely to seed enough rolling-window history for order_baseline /
    bucket_baseline so a subsequent test event gets a meaningful z-score
    instead of a NULL one (empty rolling window).
    """
    start_ts = start_ts or (BASE_TS - pd.Timedelta(hours=6))
    rows = []
    oid = start_order_id
    t = start_ts
    for i in range(n):
        is_cancel = i % 3 != 0
        rows.append(_row(t, "ADD", oid, trader_id, trader_id, instrument, "BUY" if i % 2 == 0 else "SELL",
                          100.0, qty + (i % 5)))
        term_t = t + pd.Timedelta(seconds=20)
        if is_cancel:
            rows.append(_row(term_t, "CANCEL", oid, trader_id, trader_id, instrument, "BUY" if i % 2 == 0 else "SELL",
                              100.0, qty + (i % 5)))
        else:
            rows.append(_row(term_t, "TRADE", oid, trader_id, trader_id, instrument, "BUY" if i % 2 == 0 else "SELL",
                              100.0, qty + (i % 5), contra_order_id=90000 + i, contra_account_id=999))
        oid += 1
        t += pd.Timedelta(minutes=3)
    return rows, oid, t + pd.Timedelta(minutes=3)


def spoofing_positive(trader_id=1, instrument="INSTX"):
    bg, next_oid, t = background_orders(trader_id, instrument)
    spoof_price = 90.0  # away from the ~100 touch, non-marketable
    rows = list(bg)
    rows.append(_row(t, "ADD", next_oid, trader_id, trader_id, instrument, "BUY", spoof_price, 15000))
    trade_t = t + pd.Timedelta(milliseconds=500)
    rows.append(_row(trade_t, "TRADE", next_oid + 1, trader_id, trader_id, instrument, "SELL", 100.0, 100,
                      contra_order_id=99999, contra_account_id=999))
    cancel_t = trade_t + pd.Timedelta(milliseconds=200)
    rows.append(_row(cancel_t, "CANCEL", next_oid, trader_id, trader_id, instrument, "BUY", spoof_price, 15000))
    return pd.DataFrame(rows)


def spoofing_benign_lookalike(trader_id=2, instrument="INSTX"):
    """Large order, cancelled -- but slowly (minutes later, no adjacent
    opposite trade), which is just a trader changing their mind, not
    spoofing. Must NOT fire.
    """
    bg, next_oid, t = background_orders(trader_id, instrument)
    rows = list(bg)
    rows.append(_row(t, "ADD", next_oid, trader_id, trader_id, instrument, "BUY", 90.0, 15000))
    cancel_t = t + pd.Timedelta(minutes=10)
    rows.append(_row(cancel_t, "CANCEL", next_oid, trader_id, trader_id, instrument, "BUY", 90.0, 15000))
    return pd.DataFrame(rows)


def layering_positive(trader_id=3, instrument="INSTY"):
    bg, next_oid, t = background_orders(trader_id, instrument)
    rows = list(bg)
    oids = []
    for lvl in range(5):
        oid = next_oid + lvl
        oids.append(oid)
        price = 99.0 - lvl * 0.1
        rows.append(_row(t, "ADD", oid, trader_id, trader_id, instrument, "BUY", price, 3000))
        t += pd.Timedelta(milliseconds=150)
    trade_t = t
    rows.append(_row(trade_t, "TRADE", next_oid + 100, trader_id, trader_id, instrument, "SELL", 100.0, 400,
                      contra_order_id=88888, contra_account_id=999))
    t += pd.Timedelta(milliseconds=100)
    for oid in oids:
        rows.append(_row(t, "CANCEL", oid, trader_id, trader_id, instrument, "BUY", 99.0, 3000))
        t += pd.Timedelta(milliseconds=80)
    return pd.DataFrame(rows)


def layering_benign_lookalike(trader_id=4, instrument="INSTY"):
    """Several resting orders on one side that fill normally over time (no
    stack-then-pull-right-after-an-opposite-fill pattern). Must NOT fire.
    """
    bg, next_oid, t = background_orders(trader_id, instrument)
    rows = list(bg)
    for lvl in range(5):
        oid = next_oid + lvl
        price = 99.0 - lvl * 0.1
        rows.append(_row(t, "ADD", oid, trader_id, trader_id, instrument, "BUY", price, 3000))
        fill_t = t + pd.Timedelta(minutes=5 + lvl)
        rows.append(_row(fill_t, "TRADE", oid, trader_id, trader_id, instrument, "BUY", price, 3000,
                          contra_order_id=77000 + lvl, contra_account_id=999))
        t += pd.Timedelta(minutes=1)
    return pd.DataFrame(rows)


def wash_positive(trader_id=5, account_id=5, instrument="INSTZ"):
    rows = []
    t = BASE_TS
    for i in range(3):
        oid_a, oid_b = 5000 + 2 * i, 5001 + 2 * i
        rows.append(_row(t, "TRADE", oid_a, trader_id, account_id, instrument, "BUY", 50.0, 500,
                          contra_order_id=oid_b, contra_account_id=account_id))
        rows.append(_row(t, "TRADE", oid_b, trader_id, account_id, instrument, "SELL", 50.0, 500,
                          contra_order_id=oid_a, contra_account_id=account_id))
        t += pd.Timedelta(seconds=10)
    return pd.DataFrame(rows)


def wash_benign_lookalike(trader_id=6, account_id=6, instrument="INSTZ"):
    """Normal directional trading against an unrelated liquidity provider --
    never self-crosses. Must NOT fire.
    """
    rows = []
    t = BASE_TS
    for i in range(3):
        rows.append(_row(t, "TRADE", 6000 + i, trader_id, account_id, instrument, "BUY", 50.0 + i, 500,
                          contra_order_id=90000 + i, contra_account_id=999))
        t += pd.Timedelta(seconds=10)
    return pd.DataFrame(rows)


def cross_account_wash_positive(account_a=10, account_b=11, trader_a=10, trader_b=11, instrument="INSTW"):
    rows = []
    t = BASE_TS
    for i in range(3):
        oid_a, oid_b = 7000 + 2 * i, 7001 + 2 * i
        rows.append(_row(t, "TRADE", oid_a, trader_a, account_a, instrument, "BUY", 70.0, 400,
                          contra_order_id=oid_b, contra_account_id=account_b))
        rows.append(_row(t, "TRADE", oid_b, trader_b, account_b, instrument, "SELL", 70.0, 400,
                          contra_order_id=oid_a, contra_account_id=account_a))
        t += pd.Timedelta(seconds=8)
    meta = pd.DataFrame([
        dict(account_id=account_a, trader_id=trader_a, email_hash="shared_e1", phone_hash="p1", ip_hash="ip1", true_cluster_id=0),
        dict(account_id=account_b, trader_id=trader_b, email_hash="shared_e1", phone_hash="p2", ip_hash="ip2", true_cluster_id=0),
        dict(account_id=999, trader_id=999, email_hash="lp999", phone_hash="lp999", ip_hash="lp999", true_cluster_id=-1),
    ])
    return pd.DataFrame(rows), meta


def cross_account_benign_lookalike(account_a=12, account_b=13, trader_a=12, trader_b=13, instrument="INSTW"):
    """Two accounts that happen to share no metadata and only trade with
    each other once, incidentally, alongside a lot of unrelated trading --
    not linked, so the graph should not cluster them and the cross-account
    detector must NOT fire.
    """
    rows = [
        _row(BASE_TS, "TRADE", 8000, trader_a, account_a, instrument, "BUY", 70.0, 400,
             contra_order_id=8001, contra_account_id=account_b),
        _row(BASE_TS, "TRADE", 8001, trader_b, account_b, instrument, "SELL", 70.0, 400,
             contra_order_id=8000, contra_account_id=account_a),
    ]
    # plenty of unrelated background trading against the LP account, so the
    # single incidental a<->b trade is a small share of each account's
    # overall flow, not a dominant counterparty relationship
    t = BASE_TS + pd.Timedelta(minutes=1)
    for i in range(20):
        rows.append(_row(t, "TRADE", 8100 + i, trader_a, account_a, instrument, "BUY", 70.0 + i * 0.1, 100,
                          contra_order_id=99000 + i, contra_account_id=999))
        rows.append(_row(t, "TRADE", 8200 + i, trader_b, account_b, instrument, "SELL", 70.0 + i * 0.1, 100,
                          contra_order_id=99100 + i, contra_account_id=999))
        t += pd.Timedelta(minutes=1)
    meta = pd.DataFrame([
        dict(account_id=account_a, trader_id=trader_a, email_hash="uniq_a", phone_hash="pa", ip_hash="ipa", true_cluster_id=-1),
        dict(account_id=account_b, trader_id=trader_b, email_hash="uniq_b", phone_hash="pb", ip_hash="ipb", true_cluster_id=-1),
        dict(account_id=999, trader_id=999, email_hash="lp999", phone_hash="lp999", ip_hash="lp999", true_cluster_id=-1),
    ])
    return pd.DataFrame(rows), meta


def marking_close_positive(trader_id=20, instrument="INSTC"):
    day_end = pd.Timestamp("2025-03-03 16:00:00")
    rows = []
    t = day_end - pd.Timedelta(minutes=4)
    price = 100.0
    for i in range(5):
        price += 0.3
        rows.append(_row(t, "TRADE", 9000 + i, trader_id, trader_id, instrument, "BUY", price, 200,
                          contra_order_id=95000 + i, contra_account_id=999))
        t += pd.Timedelta(seconds=40)
    # last trade of the day defines "close" for the MAX(ts) window function
    return pd.DataFrame(rows)


def marking_close_benign_lookalike(trader_id=21, instrument="INSTC"):
    """Trades near the close but going back and forth (not directional) --
    ordinary two-way market making at end of day. Must NOT fire.
    """
    day_end = pd.Timestamp("2025-03-03 16:00:00")
    rows = []
    t = day_end - pd.Timedelta(minutes=4)
    price = 100.0
    for i in range(5):
        side = "BUY" if i % 2 == 0 else "SELL"
        price += 0.3 if side == "BUY" else -0.3
        rows.append(_row(t, "TRADE", 9100 + i, trader_id, trader_id, instrument, side, price, 200,
                          contra_order_id=96000 + i, contra_account_id=999))
        t += pd.Timedelta(seconds=40)
    return pd.DataFrame(rows)
