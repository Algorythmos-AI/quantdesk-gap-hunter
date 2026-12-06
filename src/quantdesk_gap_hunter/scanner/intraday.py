# Ported from trading-lab-research@96b66c09 src/wt/scanner/intraday.py; changes: imports; curve passed in, never built
"""Volume-curve lookup and the reversal qualifier. The curve is always passed in, never built here."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantdesk_gap_hunter.signals.bars import RTH_OPEN
from quantdesk_gap_hunter.signals.common import bollinger, ema, rsi

SESSION_MIN = 390


def curve_at(minute_of_day: np.ndarray | int, curve: np.ndarray) -> np.ndarray:
    """Cumulative expected share of the day's volume by the END of the bar starting at `minute_of_day`."""
    cv = curve
    off = np.clip(np.asarray(minute_of_day) - RTH_OPEN, 0, SESSION_MIN - 1)
    return cv[off]


def rev_qualifies(
    prev5: pd.DataFrame,
    today5: pd.DataFrame,
    k: int,
    prev2c: np.ndarray,
    today2: pd.DataFrame,
    cum_vol: float,
    adv5: float,
    adv20: float,
    curve_share: float,
    price=(15.0, 250.0),
    vol_min=500_000,
    adv5_min=300_000,
    rvol_min=1.0,
    reds=3,
    bb_n=20,
    bb_k=2.0,
    rsi_n=14,
    rsi_max=20.0,
) -> tuple[bool, dict]:
    c5 = np.r_[prev5.c.to_numpy(float), today5.c.to_numpy(float)[: k + 1]]
    o_t, c_t, l_t = today5.o.to_numpy(float), today5.c.to_numpy(float), today5.l.to_numpy(float)
    info = {}
    if not (price[0] <= c_t[k] <= price[1]) or cum_vol < vol_min or adv5 < adv5_min:
        return False, info
    if not adv20 or cum_vol / (adv20 * max(curve_share, 1e-6)) < rvol_min:
        return False, info
    if k + 1 < reds or not np.all(c_t[k - reds + 1 : k + 1] < o_t[k - reds + 1 : k + 1]):
        return False, info
    if l_t[k] > l_t[: k + 1].min() + 1e-9:
        return False, info
    lower, _, _ = bollinger(c5, bb_n, bb_k)
    if np.isnan(lower[-1]) or c5[-1] > lower[-1]:
        return False, info
    if len(c5) <= rsi_n or rsi(c5, rsi_n)[-1] >= rsi_max:
        return False, info
    c2 = np.r_[prev2c, today2.c.to_numpy(float)]
    if len(c2) <= rsi_n or rsi(c2, rsi_n)[-1] >= rsi_max:
        return False, info
    info["ema9_5m"] = float(ema(c5, 9)[-1])
    return True, info
