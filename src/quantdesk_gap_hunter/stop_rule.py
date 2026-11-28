# Ported from trading-lab-research@96b66c09 src/wt/risk/stop_rule.py; changes: config read from the engine config; record ids are QD-DEC; docstrings trimmed
"""The engine's pre-registered stop: cumulative R, a CI review and a stop date, read from its own journal."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from quantdesk_gap_hunter.account import STOP_RULE_PREFIX

DECISION_ID = re.compile(r"\bQD-DEC-\d{4}\b")


def bootstrap_ci(rs: Sequence[float], n_boot: int = 2000, alpha: float = 0.05) -> tuple[float, float]:
    """A bootstrap interval for the mean, seeded from the values themselves: the same rows give the same answer."""
    seed = int(hashlib.sha256(json.dumps([round(x, 6) for x in rs]).encode()).hexdigest()[:12], 16)
    rng = random.Random(seed)  # noqa: S311 - a seeded resampler, not a secret
    means = sorted(sum(rng.choice(rs) for _ in rs) / len(rs) for _ in range(n_boot))
    lo, hi = means[int(n_boot * alpha / 2)], means[int(n_boot * (1 - alpha / 2)) - 1]
    return round(lo, 4), round(hi, 4)


def closed_trades(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The engine's closed entry trades, once per trade id."""
    seen: set[str] = set()
    out = []
    for r in rows:
        if r.get("event") != "trade_closed" or r.get("origin", "entry") != "entry":
            continue
        tid = str(r.get("trade_id") or f"{r.get('day')}-{r.get('ts')}")
        if tid in seen:
            continue
        seen.add(tid)
        out.append(r)
    return out


@dataclass(frozen=True)
class StopRule:
    decision: str
    cum_r_max_loss: float
    review_at_trades: int
    stop_date: dt.date


@dataclass(frozen=True)
class Stop:
    kind: str  # cum_r | review | date
    detail: str


def load(section: Mapping[str, Any], default_decision: str = "") -> StopRule | None:
    """The rule from the engine config's `stop_rule` section, or None when it has none (then nothing stops it:
    the caller refuses entries). `default_decision`: the engine's `decision_record` when the section names none."""
    raw = section.get("stop_rule")
    if not raw:
        return None
    date = raw["stop_date"]
    if not isinstance(date, dt.date):
        date = dt.date.fromisoformat(str(date))
    decision = str(raw.get("decision") or default_decision)
    if not DECISION_ID.fullmatch(decision):
        raise ValueError(f"stop_rule.decision must be a QD decision record id, not {decision!r}")
    return StopRule(
        decision=decision,
        cum_r_max_loss=float(raw["cum_r_max_loss"]),
        review_at_trades=int(raw["review_at_trades"]),
        stop_date=date,
    )


def rs_of(rows: Iterable[dict[str, Any]]) -> list[float]:
    """The R of each of B's entry-origin closed trades with a real exit, once per trade id, in journal order."""
    out: list[float] = []
    for t in closed_trades(rows):
        if t.get("exit_price_estimated"):
            continue
        r = t.get("R")
        if isinstance(r, (int, float)) and not isinstance(r, bool):
            out.append(float(r))
    return out


def evaluate(rule: StopRule, rows: Iterable[dict[str, Any]], today: dt.date) -> Stop | None:
    """The first trigger that holds, in the order written in the record, or None."""
    rs = rs_of(rows)
    n, cum = len(rs), sum(rs)
    if n and cum <= rule.cum_r_max_loss + 1e-9:  # "at or under", robust to the last bits of a float sum
        return Stop("cum_r", f"cumulative {cum:+.2f}R over {n} trades, at or under {rule.cum_r_max_loss:+.1f}R")
    if n >= rule.review_at_trades:
        _, hi = bootstrap_ci(rs)
        if hi < 0:
            return Stop("review", f"{n} trades: the CI95 upper bound of E[R] is {hi:+.3f}, below zero")
    if today >= rule.stop_date:
        return Stop("date", f"{rule.stop_date.isoformat()} reached with {n} trades")
    return None


def latch_reason(stop: Stop, rule: StopRule) -> str:
    """The latch reason a fired rule writes: its prefix is what makes the reset ask for a decision record."""
    return f"{STOP_RULE_PREFIX}{stop.kind}: {stop.detail} ({rule.decision})"


def state_line(rule: StopRule, rows: Iterable[dict[str, Any]], today: dt.date) -> str:
    """One scorecard line: where each trigger stands today, and whether one has fired."""
    rs = rs_of(rows)
    n, cum = len(rs), sum(rs)
    hi_text = "not yet measured"
    if n >= rule.review_at_trades:
        _, hi = bootstrap_ci(rs)
        hi_text = f"CI95 upper bound of E[R] {hi:+.3f}"
    fired = evaluate(rule, rows, today)
    return (
        f"- Stop rule ({rule.decision}): cumulative {cum:+.2f}R of {rule.cum_r_max_loss:+.1f}R · "
        f"{n} of {rule.review_at_trades} trades to the review ({hi_text}) · stop date {rule.stop_date.isoformat()}"
        + (f" · **FIRED: {fired.kind}, {fired.detail}**" if fired else "")
    )
