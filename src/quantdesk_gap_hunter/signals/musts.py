# Ported from trading-lab-research@96b66c09 src/wt/signals/musts.py; changes: docstrings trimmed
"""Pure execution checks used by the entry rules."""

from __future__ import annotations

import math


def first_minute_volume_ok(v0: float, minimum: float = 100_000) -> bool:
    return v0 is not None and not math.isnan(v0) and v0 >= minimum


def spread_ok(spread_usd: float | None, maximum: float = 0.05) -> bool:
    return spread_usd is not None and not math.isnan(spread_usd) and 0 <= spread_usd <= maximum + 1e-9


def nearest_above(levels, price: float) -> float | None:
    """Smallest level strictly above `price` (levels: any iterable of floats), or None (blue sky)."""
    above = [x for x in levels if x is not None and x > price + 1e-9]
    return min(above) if above else None


def reward_risk_ok(trigger: float, stop: float, ceiling: float | None, min_rr: float = 2.0) -> bool:
    risk = trigger - stop
    if risk <= 0:
        return False
    return ceiling is None or (ceiling - trigger) >= min_rr * risk - 1e-9


def next_half_dollar_above(price: float) -> float:
    return math.floor(price * 2 + 1e-9) / 2 + 0.5
