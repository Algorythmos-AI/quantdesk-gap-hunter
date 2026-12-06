"""The golden-replay decider: the engine's `Day` stepped over one recorded session.

It implements the `SessionDecider` protocol of quantdesk-research structurally (no import of it: this engine ships
without that package). Pure: the same recorded inputs give the same trace. It reads no clock, file, network or
environment; the day's pool, calendar and switches arrive in `plan`, and bars and quotes in the inputs.

A replay has no broker, so no order fills: every entry the engine places rests until its own short life ends, and
the day's attempt ends at the first closed bar that reaches the trigger of the order that should rest, exactly as
it does live when nothing fills. Quote rule: the decision for minute M is taken at M + settle seconds with the newest
recorded quote at or before that time.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol

import pandas as pd
from quantdesk_core.clock import ET, et

from quantdesk_gap_hunter import config as cfgmod
from quantdesk_gap_hunter import intents
from quantdesk_gap_hunter.account import VirtualAccount
from quantdesk_gap_hunter.decision import Day, DayConfig, Obs, Quote, closed_only, session_trial
from quantdesk_gap_hunter.selection import Pool
from quantdesk_gap_hunter.view import EngineView as View
from quantdesk_gap_hunter.view import OrderView

ENGINE = "gap_hunter"
SETTLE_S = 5.0
REGISTERED_NOTES = ("oto_stop_leg", "buying_power_sizing")  # codes of QD-DEC-0001 this engine reports
_CODE = re.compile(r"[^a-z0-9]+")


class _Bar(Protocol):
    t: dt.datetime
    o: Decimal
    h: Decimal
    low: Decimal
    c: Decimal
    v: int


class _Quote(Protocol):
    t: dt.datetime
    bid: Decimal
    ask: Decimal


class ReplayInputs(Protocol):
    engine: str
    session: dt.date
    bars: Mapping[str, Sequence[Any]]
    quotes: Mapping[str, Sequence[Any]]
    plan: Mapping[str, Any]


# ---- a trace, in the shape the harness reads ----------------------------------------------------------------------
@dataclass(frozen=True)
class Candidate:
    key: str
    rank: int


@dataclass(frozen=True)
class Signal:
    key: str
    code: str
    at: dt.datetime


@dataclass(frozen=True)
class EntryDecision:
    key: str
    at: dt.datetime
    enter: bool
    reason: str
    side: str | None = None
    entry_level: Decimal | None = None
    stop_level: Decimal | None = None
    target_level: Decimal | None = None


@dataclass(frozen=True)
class ExecutionNote:
    key: str
    code: str


@dataclass(frozen=True)
class Trace:
    engine: str
    session: dt.date
    candidates: tuple[Candidate, ...] = ()
    signals: tuple[Signal, ...] = ()
    entries: tuple[EntryDecision, ...] = ()
    execution_notes: tuple[ExecutionNote, ...] = field(default_factory=tuple)


def _dec(x: Any) -> Decimal | None:
    return None if x is None else Decimal(f"{float(x):.4f}")


def _code(text: str) -> str:
    c = _CODE.sub("_", str(text).lower()).strip("_")
    return c if len(c) >= 2 else "unknown"


def frame_of(bars: Sequence[Any]) -> pd.DataFrame:
    """The recorded bars of one name as the decision code reads them: UTC times, float prices."""
    rows = [
        {
            "t": pd.Timestamp(b.t).tz_convert("UTC"),
            "o": float(b.o),
            "h": float(b.h),
            "l": float(b.low),
            "c": float(b.c),
            "v": float(b.v),
        }
        for b in bars
    ]
    df = pd.DataFrame(rows, columns=["t", "o", "h", "l", "c", "v"])
    return df.sort_values("t").drop_duplicates("t", keep="last").reset_index(drop=True)


def quote_asof(quotes: Sequence[Any], now: dt.datetime) -> Quote | None:
    """The newest recorded quote at or before `now`, or None. A crossed or empty one is no quote."""
    best = None
    for q in quotes:
        if q.t <= now and (best is None or q.t >= best.t):
            best = q
    if best is None:
        return None
    bid, ask = float(best.bid), float(best.ask)
    if bid <= 0 or ask < bid:
        return None
    return bid, ask, pd.Timestamp(best.t)


class GapHunterDecider:
    """`SessionDecider` for the stock engine."""

    def __init__(self, settings: cfgmod.Settings | None = None) -> None:
        self.settings = settings or cfgmod.load()

    def decide(self, inputs: ReplayInputs) -> Trace:
        s = self.settings
        plan = inputs.plan
        day = inputs.session
        cal = plan["calendar"]
        open_dt, close_dt = et(day, str(cal["open"])[:5]), et(day, str(cal["close"])[:5])
        nxt = dt.date.fromisoformat(str(cal["next_session"]))
        trial, why_not = session_trial(frozenset(str(x) for x in plan.get("switched_on", s.switched_on)))
        cfg = DayConfig(
            engine=ENGINE,
            account_ref=s.account_ref,
            day=day,
            open_dt=open_dt,
            close_dt=close_dt,
            nxt=nxt,
            trial=trial,
            limits=s.limits,
            poll_s=s.poll_s,
            settle_s=SETTLE_S,
            skew_max_s=s.skew_max_s,
            collar_pct=s.collar_pct,
            collar_min_usd=s.collar_min_usd,
            pool=Pool.from_plan(plan),
        )
        budget = float(plan.get("budget_usd", s.budget_usd))
        va = VirtualAccount(budget, budget, budget, high_water=budget)
        d = Day(
            cfg,
            va=va,
            va_ok=True,
            rule=None,
            xrules=None,
            rows=[],
            plans=[],
            view=View(),
            off=[why_not] if why_not else [],
            record_accepted=True,
        )
        frames = {sym: frame_of(b) for sym, b in inputs.bars.items()}
        rows: list[tuple[str, dict[str, Any]]] = []
        sent: dict[str, tuple[dt.datetime, int | None]] = {}
        step = dt.timedelta(minutes=1)
        now = open_dt
        while now < close_dt:
            orders = {
                (i, "e"): OrderView(
                    i, "e", "working" if ttl is None or now < at + dt.timedelta(seconds=ttl) else "cancelled"
                )
                for i, (at, ttl) in sent.items()
            }
            view = View(
                as_of=now,
                orders=orders,
                working_ids=frozenset(i for i, o in ((k[0], v) for k, v in orders.items()) if o.status == "working"),
            )
            quotes = {sym: quote_asof(inputs.quotes.get(sym, ()), now) for sym in d.quote_symbols()}
            bars = {sym: closed_only(frames[sym], now, open_dt, SETTLE_S) for sym in d.bar_symbols() if sym in frames}
            out = d.poll(Obs(now, view, quotes, bars, True, False, 0.0))
            for doc in out.docs:
                sent[str(doc["intent_id"])] = (now, doc["order"]["ttl_s"])
                d.acked(doc, intents.Ack(intents.ACCEPTED), now)
            rows += out.rows + d.drain().rows
            if d.gap_done and d.plan is None:
                break
            now = open_dt + step if now == open_dt else now.replace(second=0, microsecond=0) + step
            now = now + dt.timedelta(seconds=SETTLE_S)
        return _trace(inputs.session, rows, d)


def _trace(session: dt.date, rows: list[tuple[str, dict[str, Any]]], d: Day) -> Trace:
    cands: list[Candidate] = []
    signals: dict[tuple[str, str, dt.datetime], Signal] = {}
    entries: dict[tuple[str, dt.datetime], EntryDecision] = {}
    notes: list[ExecutionNote] = []
    for event, kw in rows:
        if event == "gap_names" and not cands:
            cands = [Candidate(str(s), int(k)) for k, s in kw.get("names", [])]
        elif event == "gap_primary" and kw.get("symbol") and not cands and not d.rotate:
            cands = [Candidate(str(kw["symbol"]), 1)]
        elif event in ("entry_placed", "entry_not_placed", "signal_blocked") and kw.get("signal_t") is not None:
            at = pd.Timestamp(kw["signal_t"]).to_pydatetime()
            key, code = str(kw["symbol"]), _code(kw.get("code", "gap"))
            signals.setdefault((key, code, at), Signal(key, code, at))
            enter = event == "entry_placed"
            blockers = kw.get("blockers") or []
            reason = (
                "placed"
                if enter
                else _code(str(blockers[0]).split(":")[0] if blockers else kw.get("detail", "not_placed"))
            )
            e = EntryDecision(key, at, enter, reason, "long", _dec(kw.get("trigger")), _dec(kw.get("stop")), None)
            if (key, at) not in entries:
                entries[(key, at)] = e
                if enter:
                    notes += [ExecutionNote(key, "oto_stop_leg"), ExecutionNote(key, "buying_power_sizing")]
    return Trace(ENGINE, session, tuple(cands), tuple(signals.values()), tuple(entries.values()), tuple(notes))


def factory() -> GapHunterDecider:
    """`qd-research replay --decider quantdesk_gap_hunter.decider:factory`."""
    return GapHunterDecider()


__all__ = ["ET", "GapHunterDecider", "Trace", "factory", "frame_of", "quote_asof"]
