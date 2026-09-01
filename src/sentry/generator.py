"""Synthetic order-event stream generator with injected, labelled abuse episodes.

Design notes (read before touching thresholds):
  * There is no full limit-order-book reconstruction here. "Distance from
    touch" is approximated as distance from a per-instrument/per-day mid
    price that follows a random walk across days plus a small intraday
    drift. This is a documented simplification -- good enough to define
    "away from touch" / "marketable" for spoofing & layering rules, not a
    real matching engine.
  * Normal traffic (the bulk of event volume) is generated fully vectorized
    with numpy/pandas so we can reach millions of rows in seconds.
  * Abuse episodes are injected with small, explicit per-episode loops
    (each episode is 10-60 events) since the total abuse-episode event
    count is tiny relative to normal traffic (tens of thousands vs
    millions), so a Python loop is fine there.
  * Every abuse episode carries a ground-truth row (episode_id, abuse_type,
    trader/account/cluster, instrument, time window) used later purely for
    evaluation -- detectors never see this table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentry.config import Config

EVENT_COLUMNS = [
    "ts", "event_type", "order_id", "trader_id", "account_id", "instrument",
    "side", "price", "qty", "contra_order_id", "contra_account_id",
    "episode_id", "abuse_type",
]


class IdCounter:
    def __init__(self, start: int):
        self._next = start

    def take(self, n: int = 1) -> np.ndarray:
        out = np.arange(self._next, self._next + n)
        self._next += n
        return out


class Population:
    def __init__(self, cfg: Config, rng: np.random.Generator):
        self.cfg = cfg
        self.instruments = [f"INST{i:02d}" for i in range(cfg.n_instruments)]

        # --- traders ---
        self.n_traders = cfg.n_traders
        # intrinsic behavioural baselines per trader (this is what makes
        # "relative to normal" baselining meaningful instead of a global
        # hardcoded constant)
        self.trader_cancel_rate = rng.beta(2.0, 5.0, size=cfg.n_traders)          # mean ~0.29, varies a lot
        self.trader_activity_weight = rng.lognormal(mean=0.0, sigma=0.9, size=cfg.n_traders)
        self.trader_activity_weight /= self.trader_activity_weight.sum()

        # --- accounts: 1 primary account per trader, plus secondary accounts
        # for a subset of traders (multi-account operators) ---
        self.account_owner_trader = list(range(cfg.n_traders))  # account_id == index initially (primary)
        n_secondary = max(1, cfg.n_traders // 5)
        secondary_owner = rng.choice(cfg.n_traders, size=n_secondary, replace=True)
        for t in secondary_owner:
            self.account_owner_trader.append(int(t))
        self.n_primary_accounts = cfg.n_traders
        self.n_accounts = len(self.account_owner_trader)
        self.account_owner_trader = np.array(self.account_owner_trader)

        # --- LP (liquidity provider) accounts: generic, non-abusive
        # counterparties for normal trades so TRADE events have a realistic
        # contra side without a full matching engine ---
        self.n_lp = cfg.n_lp_accounts
        self.lp_trader_ids = np.arange(cfg.n_traders, cfg.n_traders + cfg.n_lp_accounts)
        self.lp_account_ids = np.arange(self.n_accounts, self.n_accounts + cfg.n_lp_accounts)

        # --- entity clusters: groups of accounts sharing hidden real-world
        # ownership (simulated via shared email/phone/ip hash). These are
        # what the account-linking graph is supposed to recover from
        # observable data (shared metadata + repeated counterparty trading)
        # -- the cluster_id itself is ground truth, never fed to the graph
        # builder directly. ---
        self.account_cluster = -np.ones(self.n_accounts, dtype=int)
        clusters = []
        pool = list(range(self.n_accounts))
        rng.shuffle(pool)
        pos = 0
        for c in range(cfg.n_entity_clusters):
            size = rng.integers(cfg.accounts_per_cluster_min, cfg.accounts_per_cluster_max + 1)
            if pos + size > len(pool):
                break
            members = pool[pos:pos + size]
            pos += size
            clusters.append(members)
            for m in members:
                self.account_cluster[m] = c
        self.clusters = clusters

        # shared metadata per cluster; unclustered accounts get unique metadata
        self.email_hash = np.array([f"e{rng.integers(0, 10**9)}" for _ in range(self.n_accounts)], dtype=object)
        self.phone_hash = np.array([f"p{rng.integers(0, 10**9)}" for _ in range(self.n_accounts)], dtype=object)
        self.ip_hash = np.array([f"i{rng.integers(0, 10**7)}" for _ in range(self.n_accounts)], dtype=object)
        for members in clusters:
            # cluster shares at least one, sometimes two, attributes (partial
            # overlap -- not every member shares every attribute, like
            # real messy KYC data)
            shared_email = f"e{rng.integers(0, 10**9)}"
            shared_ip = f"i{rng.integers(0, 10**7)}"
            for m in members:
                if rng.random() < 0.8:
                    self.email_hash[m] = shared_email
                if rng.random() < 0.5:
                    self.ip_hash[m] = shared_ip

        # --- instrument price process: day-level mid via random walk ---
        base_price = rng.uniform(20, 400, size=cfg.n_instruments)
        day_returns = rng.normal(0, 0.01, size=(cfg.n_instruments, cfg.trading_days))
        mid = np.zeros((cfg.n_instruments, cfg.trading_days))
        mid[:, 0] = base_price
        for d in range(1, cfg.trading_days):
            mid[:, d] = mid[:, d - 1] * (1 + day_returns[:, d])
        self.instrument_day_mid = mid  # [instrument_idx, day_idx]

    def account_metadata_df(self) -> pd.DataFrame:
        rows = []
        for a in range(self.n_accounts):
            rows.append(dict(account_id=a, trader_id=int(self.account_owner_trader[a]),
                              email_hash=self.email_hash[a], phone_hash=self.phone_hash[a],
                              ip_hash=self.ip_hash[a], true_cluster_id=int(self.account_cluster[a])))
        for i, a in enumerate(self.lp_account_ids):
            rows.append(dict(account_id=int(a), trader_id=int(self.lp_trader_ids[i]),
                              email_hash=f"lp{a}", phone_hash=f"lp{a}", ip_hash=f"lp{a}",
                              true_cluster_id=-1))
        return pd.DataFrame(rows)

    def day_start(self, cfg: Config, day: int) -> pd.Timestamp:
        return pd.Timestamp("2025-01-06") + pd.Timedelta(days=day) + pd.Timedelta(hours=cfg.session_start_hour)

    def mid_at(self, instrument_idx: np.ndarray, day: np.ndarray, frac_of_day: np.ndarray) -> np.ndarray:
        base = self.instrument_day_mid[instrument_idx, day]
        # tiny intraday drift so "mid" isn't perfectly flat all day
        drift = 1 + 0.003 * (frac_of_day - 0.5)
        return base * drift


def _session_timestamps(cfg: Config, pop: Population, rng: np.random.Generator, n: int, day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (ts, frac_of_day) for n events spread across their assigned days."""
    session_seconds = (cfg.session_end_hour - cfg.session_start_hour) * 3600
    frac = rng.random(n)
    secs = frac * session_seconds
    base = pd.Timestamp("2025-01-06") + pd.to_timedelta(day, unit="D") + pd.Timedelta(hours=cfg.session_start_hour)
    ts = base + pd.to_timedelta(secs, unit="s")
    return ts, frac


def generate_normal_traffic(cfg: Config, pop: Population, rng: np.random.Generator, order_ids: IdCounter) -> pd.DataFrame:
    n = cfg.n_normal_orders
    trader_id = rng.choice(pop.n_traders, size=n, p=pop.trader_activity_weight)
    account_id = trader_id  # normal flow trades out of the trader's primary account
    instrument_idx = rng.integers(0, cfg.n_instruments, size=n)
    instrument = np.array(pop.instruments)[instrument_idx]
    side = rng.choice(["BUY", "SELL"], size=n)
    day = rng.integers(0, cfg.trading_days, size=n)
    ts_add, frac = _session_timestamps(cfg, pop, rng, n, day)
    mid = pop.mid_at(instrument_idx, day, frac)

    order_id = order_ids.take(n)
    cancel_rate = pop.trader_cancel_rate[trader_id]
    is_cancel = rng.random(n) < cancel_rate

    # price: mostly near mid (tight offset), occasionally more passive
    offset_pct = np.abs(rng.normal(0, 0.0025, size=n))
    side_sign = np.where(side == "BUY", -1, 1)  # buy below mid, sell above mid (passive-ish)
    price = mid * (1 + side_sign * offset_pct)
    qty = rng.lognormal(mean=4.2, sigma=0.6, size=n).astype(int).clip(1, 20000)

    rows = []

    add_df = pd.DataFrame({
        "ts": ts_add, "event_type": "ADD", "order_id": order_id, "trader_id": trader_id,
        "account_id": account_id, "instrument": instrument, "side": side, "price": price,
        "qty": qty, "contra_order_id": pd.NA, "contra_account_id": pd.NA,
        "episode_id": -1, "abuse_type": "",
    })
    rows.append(add_df)

    # MODIFY: small price nudge for a fraction of orders, before terminal event
    has_modify = rng.random(n) < cfg.modify_fraction
    modify_delay = rng.uniform(0.2, 30, size=n)  # seconds after add
    if has_modify.any():
        idx = np.where(has_modify)[0]
        mod_price = price[idx] * (1 + rng.normal(0, 0.001, size=idx.size))
        mod_df = pd.DataFrame({
            "ts": ts_add[idx] + pd.to_timedelta(modify_delay[idx], unit="s"),
            "event_type": "MODIFY", "order_id": order_id[idx], "trader_id": trader_id[idx],
            "account_id": account_id[idx], "instrument": instrument[idx], "side": side[idx],
            "price": mod_price, "qty": qty[idx], "contra_order_id": pd.NA, "contra_account_id": pd.NA,
            "episode_id": -1, "abuse_type": "",
        })
        rows.append(mod_df)

    # terminal event delay: cancels tend to happen faster than fills, both with spread
    terminal_delay = np.where(
        is_cancel,
        rng.lognormal(mean=1.6, sigma=1.1, size=n),   # ~5s median
        rng.lognormal(mean=2.6, sigma=1.0, size=n),   # ~13s median
    )
    terminal_delay = terminal_delay + np.where(has_modify, modify_delay + 0.05, 0)
    ts_terminal = ts_add + pd.to_timedelta(terminal_delay, unit="s")

    cancel_idx = np.where(is_cancel)[0]
    trade_idx = np.where(~is_cancel)[0]

    if cancel_idx.size:
        cancel_df = pd.DataFrame({
            "ts": ts_terminal[cancel_idx], "event_type": "CANCEL", "order_id": order_id[cancel_idx],
            "trader_id": trader_id[cancel_idx], "account_id": account_id[cancel_idx],
            "instrument": instrument[cancel_idx], "side": side[cancel_idx], "price": price[cancel_idx],
            "qty": qty[cancel_idx], "contra_order_id": pd.NA, "contra_account_id": pd.NA,
            "episode_id": -1, "abuse_type": "",
        })
        rows.append(cancel_df)

    if trade_idx.size:
        contra_lp = rng.choice(pop.lp_account_ids, size=trade_idx.size)
        contra_order = order_ids.take(trade_idx.size)  # synthetic LP order id
        trade_df = pd.DataFrame({
            "ts": ts_terminal[trade_idx], "event_type": "TRADE", "order_id": order_id[trade_idx],
            "trader_id": trader_id[trade_idx], "account_id": account_id[trade_idx],
            "instrument": instrument[trade_idx], "side": side[trade_idx], "price": price[trade_idx],
            "qty": qty[trade_idx], "contra_order_id": contra_order, "contra_account_id": contra_lp,
            "episode_id": -1, "abuse_type": "",
        })
        rows.append(trade_df)

    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Abuse episode injection
# ---------------------------------------------------------------------------

def _pick_instrument_mid(cfg, pop, rng, day, frac):
    idx = rng.integers(0, cfg.n_instruments)
    mid = pop.mid_at(np.array([idx]), np.array([day]), np.array([frac]))[0]
    return pop.instruments[idx], mid


def inject_spoofing(cfg: Config, pop: Population, rng: np.random.Generator, order_ids: IdCounter, episode_id_start: int):
    events, truth = [], []
    eid = episode_id_start
    for _ in range(cfg.n_spoofing_episodes):
        trader = int(rng.integers(0, pop.n_traders))
        account = trader
        day = int(rng.integers(0, cfg.trading_days))
        frac0 = float(rng.uniform(0.05, 0.9))
        instrument, mid = _pick_instrument_mid(cfg, pop, rng, day, frac0)
        base_ts = pop.day_start(cfg, day) + pd.Timedelta(seconds=frac0 * (cfg.session_end_hour - cfg.session_start_hour) * 3600)
        spoof_side = rng.choice(["BUY", "SELL"])
        real_side = "SELL" if spoof_side == "BUY" else "BUY"
        n_repeats = int(rng.integers(2, 5))
        t = base_ts
        for r in range(n_repeats):
            oid = int(order_ids.take(1)[0])
            side_sign = -1 if spoof_side == "BUY" else 1
            # away-from-touch, large size
            spoof_price = mid * (1 + side_sign * rng.uniform(0.008, 0.02))
            spoof_qty = int(rng.uniform(8000, 20000))
            events.append(dict(ts=t, event_type="ADD", order_id=oid, trader_id=trader, account_id=account,
                                instrument=instrument, side=spoof_side, price=spoof_price, qty=spoof_qty,
                                contra_order_id=pd.NA, contra_account_id=pd.NA, episode_id=eid, abuse_type="spoofing"))
            # small genuine opposite-side trade shortly after, then rapid cancel of the spoof
            trade_t = t + pd.Timedelta(milliseconds=int(rng.uniform(200, 1500)))
            real_oid = int(order_ids.take(1)[0])
            contra_lp = int(rng.choice(pop.lp_account_ids))
            real_qty = int(rng.uniform(50, 400))
            events.append(dict(ts=trade_t, event_type="TRADE", order_id=real_oid, trader_id=trader, account_id=account,
                                instrument=instrument, side=real_side, price=mid, qty=real_qty,
                                contra_order_id=int(order_ids.take(1)[0]), contra_account_id=contra_lp,
                                episode_id=eid, abuse_type="spoofing"))
            cancel_t = trade_t + pd.Timedelta(milliseconds=int(rng.uniform(50, 400)))
            events.append(dict(ts=cancel_t, event_type="CANCEL", order_id=oid, trader_id=trader, account_id=account,
                                instrument=instrument, side=spoof_side, price=spoof_price, qty=spoof_qty,
                                contra_order_id=pd.NA, contra_account_id=pd.NA, episode_id=eid, abuse_type="spoofing"))
            t = cancel_t + pd.Timedelta(seconds=float(rng.uniform(1, 5)))
        truth.append(dict(episode_id=eid, abuse_type="spoofing", trader_id=trader, account_id=account,
                           cluster_id=-1, instrument=instrument, start_ts=base_ts, end_ts=t,
                           accounts_involved=str(account)))
        eid += 1
    return events, truth, eid


def inject_layering(cfg: Config, pop: Population, rng: np.random.Generator, order_ids: IdCounter, episode_id_start: int):
    events, truth = [], []
    eid = episode_id_start
    for _ in range(cfg.n_layering_episodes):
        trader = int(rng.integers(0, pop.n_traders))
        account = trader
        day = int(rng.integers(0, cfg.trading_days))
        frac0 = float(rng.uniform(0.05, 0.9))
        instrument, mid = _pick_instrument_mid(cfg, pop, rng, day, frac0)
        base_ts = pop.day_start(cfg, day) + pd.Timedelta(seconds=frac0 * (cfg.session_end_hour - cfg.session_start_hour) * 3600)
        layer_side = rng.choice(["BUY", "SELL"])
        real_side = "SELL" if layer_side == "BUY" else "BUY"
        n_levels = int(rng.integers(3, 7))
        side_sign = -1 if layer_side == "BUY" else 1
        oids = []
        t = base_ts
        for lvl in range(n_levels):
            oid = int(order_ids.take(1)[0])
            oids.append(oid)
            price = mid * (1 + side_sign * (0.001 + 0.0015 * lvl))  # stacked levels, non-marketable
            qty = int(rng.uniform(1000, 5000))
            events.append(dict(ts=t, event_type="ADD", order_id=oid, trader_id=trader, account_id=account,
                                instrument=instrument, side=layer_side, price=price, qty=qty,
                                contra_order_id=pd.NA, contra_account_id=pd.NA, episode_id=eid, abuse_type="layering"))
            t += pd.Timedelta(milliseconds=int(rng.uniform(80, 300)))
        # fill on the opposite side
        real_oid = int(order_ids.take(1)[0])
        contra_lp = int(rng.choice(pop.lp_account_ids))
        events.append(dict(ts=t, event_type="TRADE", order_id=real_oid, trader_id=trader, account_id=account,
                            instrument=instrument, side=real_side, price=mid, qty=int(rng.uniform(200, 800)),
                            contra_order_id=int(order_ids.take(1)[0]), contra_account_id=contra_lp,
                            episode_id=eid, abuse_type="layering"))
        t += pd.Timedelta(milliseconds=int(rng.uniform(50, 300)))
        # pull all the stacked levels quickly
        for oid in oids:
            events.append(dict(ts=t, event_type="CANCEL", order_id=oid, trader_id=trader, account_id=account,
                                instrument=instrument, side=layer_side, price=mid, qty=0,
                                contra_order_id=pd.NA, contra_account_id=pd.NA, episode_id=eid, abuse_type="layering"))
            t += pd.Timedelta(milliseconds=int(rng.uniform(20, 150)))
        truth.append(dict(episode_id=eid, abuse_type="layering", trader_id=trader, account_id=account,
                           cluster_id=-1, instrument=instrument, start_ts=base_ts, end_ts=t,
                           accounts_involved=str(account)))
        eid += 1
    return events, truth, eid


def inject_wash_single(cfg: Config, pop: Population, rng: np.random.Generator, order_ids: IdCounter, episode_id_start: int):
    """Same-account (or two accounts of the SAME trader) self-matching -- catchable single-account."""
    events, truth = [], []
    eid = episode_id_start
    for _ in range(cfg.n_wash_episodes):
        trader = int(rng.integers(0, pop.n_traders))
        account = trader
        day = int(rng.integers(0, cfg.trading_days))
        frac0 = float(rng.uniform(0.05, 0.9))
        instrument, mid = _pick_instrument_mid(cfg, pop, rng, day, frac0)
        base_ts = pop.day_start(cfg, day) + pd.Timedelta(seconds=frac0 * (cfg.session_end_hour - cfg.session_start_hour) * 3600)
        n_rounds = int(rng.integers(2, 5))
        t = base_ts
        for _r in range(n_rounds):
            qty = int(rng.uniform(300, 2000))
            price = mid * (1 + rng.normal(0, 0.0005))
            oid_a = int(order_ids.take(1)[0])
            oid_b = int(order_ids.take(1)[0])
            events.append(dict(ts=t, event_type="TRADE", order_id=oid_a, trader_id=trader, account_id=account,
                                instrument=instrument, side="BUY", price=price, qty=qty,
                                contra_order_id=oid_b, contra_account_id=account,
                                episode_id=eid, abuse_type="wash_trading"))
            events.append(dict(ts=t, event_type="TRADE", order_id=oid_b, trader_id=trader, account_id=account,
                                instrument=instrument, side="SELL", price=price, qty=qty,
                                contra_order_id=oid_a, contra_account_id=account,
                                episode_id=eid, abuse_type="wash_trading"))
            t += pd.Timedelta(seconds=float(rng.uniform(2, 20)))
        truth.append(dict(episode_id=eid, abuse_type="wash_trading", trader_id=trader, account_id=account,
                           cluster_id=-1, instrument=instrument, start_ts=base_ts, end_ts=t,
                           accounts_involved=str(account)))
        eid += 1
    return events, truth, eid


def inject_wash_cross_account(cfg: Config, pop: Population, rng: np.random.Generator, order_ids: IdCounter, episode_id_start: int):
    """Wash trading routed through TWO DIFFERENT accounts that belong to the
    same hidden entity cluster (different trader_id logins). A detector that
    only looks at one account at a time sees two independent, unremarkable
    accounts each trading a normal-looking balanced book -- this is exactly
    the case the account-linkage graph is meant to catch and a single-account
    view cannot.
    """
    events, truth = [], []
    eid = episode_id_start
    eligible_clusters = [c for c in pop.clusters if len(c) >= 2]
    n = min(cfg.n_cross_account_wash_episodes, len(eligible_clusters) * 3)
    for i in range(n):
        cluster = eligible_clusters[i % len(eligible_clusters)]
        a1, a2 = rng.choice(cluster, size=2, replace=False)
        a1, a2 = int(a1), int(a2)
        t1, t2 = int(pop.account_owner_trader[a1]), int(pop.account_owner_trader[a2])
        day = int(rng.integers(0, cfg.trading_days))
        frac0 = float(rng.uniform(0.05, 0.9))
        instrument, mid = _pick_instrument_mid(cfg, pop, rng, day, frac0)
        base_ts = pop.day_start(cfg, day) + pd.Timedelta(seconds=frac0 * (cfg.session_end_hour - cfg.session_start_hour) * 3600)
        n_rounds = int(rng.integers(2, 5))
        t = base_ts
        for _r in range(n_rounds):
            qty = int(rng.uniform(300, 2000))
            price = mid * (1 + rng.normal(0, 0.0005))
            oid_a = int(order_ids.take(1)[0])
            oid_b = int(order_ids.take(1)[0])
            events.append(dict(ts=t, event_type="TRADE", order_id=oid_a, trader_id=t1, account_id=a1,
                                instrument=instrument, side="BUY", price=price, qty=qty,
                                contra_order_id=oid_b, contra_account_id=a2,
                                episode_id=eid, abuse_type="wash_trading_cross_account"))
            events.append(dict(ts=t, event_type="TRADE", order_id=oid_b, trader_id=t2, account_id=a2,
                                instrument=instrument, side="SELL", price=price, qty=qty,
                                contra_order_id=oid_a, contra_account_id=a1,
                                episode_id=eid, abuse_type="wash_trading_cross_account"))
            t += pd.Timedelta(seconds=float(rng.uniform(2, 20)))
        truth.append(dict(episode_id=eid, abuse_type="wash_trading_cross_account", trader_id=-1, account_id=-1,
                           cluster_id=int(pop.account_cluster[a1]), instrument=instrument, start_ts=base_ts, end_ts=t,
                           accounts_involved=f"{a1},{a2}"))
        eid += 1
    return events, truth, eid


def inject_marking_close(cfg: Config, pop: Population, rng: np.random.Generator, order_ids: IdCounter, episode_id_start: int):
    events, truth = [], []
    eid = episode_id_start
    session_seconds = (cfg.session_end_hour - cfg.session_start_hour) * 3600
    for _ in range(cfg.n_marking_close_episodes):
        trader = int(rng.integers(0, pop.n_traders))
        account = trader
        day = int(rng.integers(0, cfg.trading_days))
        instrument_idx = int(rng.integers(0, cfg.n_instruments))
        instrument = pop.instruments[instrument_idx]
        frac0 = float(rng.uniform(0.985, 0.999))  # last ~1% of the session
        mid = pop.mid_at(np.array([instrument_idx]), np.array([day]), np.array([frac0]))[0]
        base_ts = pop.day_start(cfg, day) + pd.Timedelta(seconds=frac0 * session_seconds)
        side = rng.choice(["BUY", "SELL"])
        side_sign = 1 if side == "BUY" else -1
        n_trades = int(rng.integers(3, 7))
        t = base_ts
        for k in range(n_trades):
            oid = int(order_ids.take(1)[0])
            contra_lp = int(rng.choice(pop.lp_account_ids))
            price = mid * (1 + side_sign * 0.0015 * (k + 1))  # walks price aggressively toward close
            qty = int(rng.uniform(100, 500))
            events.append(dict(ts=t, event_type="TRADE", order_id=oid, trader_id=trader, account_id=account,
                                instrument=instrument, side=side, price=price, qty=qty,
                                contra_order_id=int(order_ids.take(1)[0]), contra_account_id=contra_lp,
                                episode_id=eid, abuse_type="marking_the_close"))
            t += pd.Timedelta(seconds=float(rng.uniform(1, 6)))
        truth.append(dict(episode_id=eid, abuse_type="marking_the_close", trader_id=trader, account_id=account,
                           cluster_id=-1, instrument=instrument, start_ts=base_ts, end_ts=t,
                           accounts_involved=str(account)))
        eid += 1
    return events, truth, eid


def generate(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (events_df, ground_truth_df, account_metadata_df)."""
    rng = np.random.default_rng(cfg.seed)
    pop = Population(cfg, rng)
    order_ids = IdCounter(0)

    normal_df = generate_normal_traffic(cfg, pop, rng, order_ids)

    all_events = [normal_df]
    all_truth = []
    eid = 0
    for fn in (inject_spoofing, inject_layering, inject_wash_single, inject_wash_cross_account, inject_marking_close):
        events, truth, eid = fn(cfg, pop, rng, order_ids, eid)
        if events:
            all_events.append(pd.DataFrame(events))
        all_truth.extend(truth)

    events_df = pd.concat(all_events, ignore_index=True)
    events_df = events_df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    events_df.insert(0, "event_id", np.arange(len(events_df)))

    truth_df = pd.DataFrame(all_truth)
    meta_df = pop.account_metadata_df()
    return events_df, truth_df, meta_df
