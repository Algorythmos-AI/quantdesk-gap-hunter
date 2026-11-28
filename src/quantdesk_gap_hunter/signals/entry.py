# Ported from trading-lab-research@96b66c09 src/wt/backtest/engine.py (EntrySignal, size_position) and src/wt/signals/setups.py (TICK); changes: only these symbols kept
"""The signal record the entry rules return, the price tick, and the share-count arithmetic."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

TICK = 0.01


@dataclass
class EntrySignal:
    bar_index: int  # index of the closed bar that produced the signal
    trigger: float  # stop-entry trigger price
    stop: float  # initial protective stop
    target: float | None  # first target (None: the exit decides)
    setup: str
    meta: dict[str, Any] = field(default_factory=dict)


def size_position(entry: float, stop: float, risk_dollars: float, cash: float, max_notional: float) -> int:
    """Whole shares: the least of risk / per-share risk, cash / entry and notional cap / entry. Zero if no risk."""
    per_share = entry - stop
    if per_share <= 0:
        return 0
    return int(max(0, math.floor(min(risk_dollars / per_share, cash / entry, max_notional / entry))))
