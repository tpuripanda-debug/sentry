"""Scale and scenario configuration for the Sentry pipeline.

Everything that controls data size or abuse-injection density lives here so
the same code path runs both the pytest fixtures (tiny scale, deterministic)
and the headline 2M+ event run (large scale). Never hardcode a scale number
inside generator/detector code -- read it from a Config instance.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Config:
    seed: int = 42

    # --- population ---
    n_instruments: int = 25
    n_traders: int = 300
    n_accounts_per_trader_max: int = 3  # some traders control >1 account
    n_lp_accounts: int = 20  # generic counterparties for normal trades
    n_entity_clusters: int = 25  # hidden "same beneficial owner" groups
    accounts_per_cluster_min: int = 2
    accounts_per_cluster_max: int = 5

    # --- normal traffic volume ---
    n_normal_orders: int = 1_050_000  # ADD events; MODIFY/CANCEL/TRADE derived -- tuned so total events clears 2M
    modify_fraction: float = 0.15
    trading_days: int = 10
    session_start_hour: int = 9
    session_end_hour: int = 16

    # --- abuse injection ---
    n_spoofing_episodes: int = 220
    n_layering_episodes: int = 180
    n_wash_episodes: int = 160          # single/paired account wash
    n_cross_account_wash_episodes: int = 90  # wash routed through linked accounts
    n_marking_close_episodes: int = 70

    # --- baselining ---
    baseline_window_orders: int = 200   # rolling window (# orders) per trader/instrument
    z_alert_threshold: float = 3.5      # MAD-robust z-score alert threshold

    # --- graph linking ---
    counterparty_edge_min_trades: int = 5  # edge if two accounts trade >= this many times
    counterparty_edge_share_threshold: float = 0.35  # or >=35% of one account's trades hit the other

    @property
    def target_total_events(self) -> int:
        """Rough expected total row count (informational only; real count is measured)."""
        add = self.n_normal_orders
        modify = int(self.n_normal_orders * self.modify_fraction)
        terminal = self.n_normal_orders  # cancel or trade per order
        return add + modify + terminal  # abuse episodes add a small amount on top


TINY = Config(
    seed=7,
    n_instruments=3,
    n_traders=12,
    n_lp_accounts=3,
    n_entity_clusters=3,
    accounts_per_cluster_min=2,
    accounts_per_cluster_max=3,
    n_normal_orders=4000,
    trading_days=1,
    n_spoofing_episodes=3,
    n_layering_episodes=3,
    n_wash_episodes=3,
    n_cross_account_wash_episodes=2,
    n_marking_close_episodes=2,
    baseline_window_orders=20,
)

FULL = Config()
