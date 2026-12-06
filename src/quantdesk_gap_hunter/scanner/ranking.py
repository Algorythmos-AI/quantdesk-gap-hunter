# Ported from trading-lab-research@96b66c09 src/wt/scanner/ranking.py; changes: imports; only the candidate funnel kept
"""Candidate scoring from the funnel configuration (numbers only; see config/funnel.yaml)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def _tier(value: float | None, tiers: list[list[float]]) -> float:
    if value is None:
        return 0.0
    for limit, score in tiers:
        if value <= limit:
            return score
    return 0.0


@dataclass
class SpecCandidate:
    symbol: str
    price: float  # last print <= 09:25 (causal snapshot)
    gap_pct: float  # vs split-adjusted prior close
    pm_volume: float  # shares 04:00-09:24
    rvol_pm: float  # pre-market volume / median same-window volume, prior 20 sessions
    float_shares: float | None  # point-in-time SEC shares outstanding (>= float)
    catalyst_status: str  # qualifying | excluded | non_qualifying (catalyst.best_catalyst_spec)
    catalyst_category: str
    catalyst_score: float
    former_runner: bool = False
    chart_ok: bool = False  # Tier-2 musts: EMAs, window, trigger, PM consolidation, no suspect split
    pm_pattern: bool = False  # an active pre-market flag / flat top (Tier-3 preference)
    tags: dict = field(default_factory=dict)


def spec_subscores(c: SpecCandidate, funnel: dict) -> dict[str, float]:
    sc = funnel["subscores"]
    return {
        "gap": min(1.0, math.log1p(max(c.gap_pct, 0) / 100) / math.log1p(sc["gap"]["saturates_at_pct"] / 100)),
        "rvol": min(1.0, math.log(max(c.rvol_pm, 1.0)) / math.log(sc["rvol"]["cap_at"])),
        "low_float": _tier(c.float_shares, sc["low_float"]["tiers"]),
        "catalyst": float(sc["catalyst"].get(c.catalyst_category, 0.0)),
        "former_runner": 1.0 if c.former_runner else 0.0,
    }


def spec_score(c: SpecCandidate, funnel: dict) -> float:
    subs = spec_subscores(c, funnel)
    return sum(funnel["weights"][k] * v for k, v in subs.items())
