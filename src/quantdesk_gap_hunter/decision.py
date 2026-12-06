"""The engine's decisions: one pure step per poll.

`Day.poll(obs)` takes what the session loop observed (the time, closed bars, quotes, the gateway's view) and returns
what to do: journal rows, intent documents, pages, plans to save. It reads no clock, file, network or environment,
so the same observations give the same outputs: the session loop and the golden-replay decider (`decider.py`) both
call it, so a replay exercises the code that trades.

Quote rule (stated once, used by both callers): a decision for minute M is taken at poll time M + settle seconds
with the newest quote at or before that time; a quote older than `max_quote_age_s` at that time blocks an entry.

Everything the broker owns is read, never assumed: fills, positions and a resting stop come from the gateway's view
(`view.py`). An order the engine wants to withdraw is not cancelled: its intents carry a short life (`ttl_s`) and a
withdrawn order is simply not sent again; the next poll waits until the last intent reads terminal before it sends a
replacement, which is the confirmed-cancel rule of the paper desk.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from quantdesk_core import sanitise
from quantdesk_core.clock import ET
from quantdesk_core.errors import FailClosedError

from quantdesk_gap_hunter import execution_stops, intents, stop_rule
from quantdesk_gap_hunter import setups_live as sl
from quantdesk_gap_hunter.account import VirtualAccount
from quantdesk_gap_hunter.config import Limits
from quantdesk_gap_hunter.plan import ACTIVE_POSITION, Plan
from quantdesk_gap_hunter.selection import Pool, Rotation, gap_selection, rotation_tier2, rotation_walk
from quantdesk_gap_hunter.signals.entry import size_position
from quantdesk_gap_hunter.view import UNRESOLVED, WORKING, EngineView

Quote = tuple[float, float, pd.Timestamp]  # bid, ask, quote time

STRATEGY = "GH"
RISK_PCT = 1.0  # of the budget book's equity, per trade
DAY_STOP_LOSERS = 3  # entries stop for the day after this many losers in a row ...
DAY_STOP_R = -2.0  # ... or at this much realised R
MAX_OPEN_POSITIONS = 1
HELD_EXIT_RETRY_S = 300  # a carried-over position that failed to exit is retried at most every 5 minutes
ENTRY_CUTOFF_MIN = 30  # no new entry in the last half hour before the close
GAP_ENTRY_ORDERS_MAX = 40  # entry orders a day; the rest of max_orders_per_day is left to the exits
STOP_MOVE_TRIES = 3  # a stop the gateway will not take at one price is not asked for a fourth time
QUOTE_OUTAGE_PAGE_S = 120
# Entry refusals that pass by themselves: the signal is not spent (the key is not dead) and may be asked again.
TRANSIENT_ENTRY_REFUSALS = frozenset(
    {"OUTCOME_UNKNOWN", "ENTITLEMENT_LOST", "PAGE_LOST", "BROKER_VIEW_STALE", "RECONCILE_UNCLEAN", "SEND_FAILED"}
)
LOOP_ERROR_PAGE_POLLS = 3
UNPROTECTED_RESTOP_POLLS = 2  # polls in a row with no resting stop before the engine asks for one again
EXIT_TTL_S = 30
PARTIAL_TTL_S = 60
ENTRY_TTL_GRACE_S = 20  # an entry intent the gateway never reports is read as gone this long after its life
# the journal rows the execution stops read
X_EVENTS = frozenset(
    {"short_position", "END_OF_DAY_NOT_FLAT", "unprotected", "gap_primary", "gap_names", "entry_filled", "trade_closed"}
)


def code_of(text: str) -> str:
    """A reason as a closed upper-case code for an intent: [A-Z0-9_]{2,32}."""
    c = re.sub(r"[^A-Z0-9]+", "_", text.upper()).strip("_")[:32]
    return c if len(c) >= 2 else "ENGINE"


# ---- what a poll sees and returns -----------------------------------------------------------------------------------
@dataclass(frozen=True)
class DayConfig:
    engine: str
    account_ref: str
    day: dt.date
    open_dt: dt.datetime
    close_dt: dt.datetime
    nxt: dt.date  # the next session: where settled cash returns
    trial: str
    limits: Limits
    poll_s: float
    settle_s: float
    skew_max_s: float
    collar_pct: float
    collar_min_usd: float
    pool: Pool


@dataclass(frozen=True)
class Obs:
    """One poll's inputs. `bars`: closed bars from the open for each watched name; `quotes`: the newest quote at or
    before `now` (None when there is none)."""

    now: dt.datetime
    view: EngineView
    quotes: Mapping[str, Quote | None]
    bars: Mapping[str, pd.DataFrame]
    bars_ok: bool = True
    entries_off_file: bool = False
    skew_s: float | None = None


@dataclass(frozen=True)
class Page:
    op: str  # fire | resolve | once
    key: str
    title: str
    message: str
    priority: int = 3


@dataclass
class Out:
    rows: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    docs: list[dict[str, Any]] = field(default_factory=list)
    pages: list[Page] = field(default_factory=list)
    saves: dict[str, Plan] = field(default_factory=dict)
    account_dirty: bool = False


def day_state(rows: list[dict[str, Any]], day: dt.date) -> tuple[int, float, int]:
    """(losers in a row, realised R, closed trades) for the day, from the journal: a restart rebuilds the day stop
    from what is on disk. A trade with no real exit price counts as a loser of unknown size (R taken as -1)."""
    run, total, n, seen = 0, 0.0, 0, set()
    for r in rows:
        if (
            r.get("event") != "trade_closed"
            or r.get("origin", "entry") != "entry"
            or str(r.get("day")) != day.isoformat()
        ):
            continue
        tid = str(r.get("trade_id"))
        if tid in seen:
            continue
        seen.add(tid)
        x = r.get("R")
        x = float(x) if isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x) else -1.0
        n, total = n + 1, total + x
        run = run + 1 if x < 0 else 0
    return run, total, n


def day_stopped(run: int, total: float) -> str | None:
    if run >= DAY_STOP_LOSERS:
        return f"{run} losers in a row"
    if total <= DAY_STOP_R + 1e-9:
        return f"{total:+.2f}R realised"
    return None


def session_trial(on: frozenset[str]) -> tuple[str, str | None]:
    """(the trial this session runs, why it may place no entry or None). The desk trades one rule a session."""
    known = [t for t in (sl.GAP_TRIAL, sl.ROTATION_TRIAL, sl.TRIAL) if t in on]
    if len(known) == 1:
        return known[0], None
    if known:
        return (
            known[0],
            f"{' and '.join(known)} are {'both' if len(known) == 2 else 'all'} switched on: the desk trades one rule a session",
        )
    return sl.TRIAL, f"{sl.TRIAL} is not switched on (config: switched_on)"


def staged_of(p: Plan) -> sl.Staged | None:
    """The staged entry a plan was made from, read back from the plan itself (so a restart can still judge it)."""
    try:
        signal_t = pd.Timestamp(p.signal_t)
        if not p.signal_t or pd.isna(signal_t):
            return None
        return sl.Staged(
            p.symbol,
            p.attempt,
            signal_t,
            p.trigger,
            p.limit,
            p.initial_stop,
            0.0,
            dt.datetime.fromisoformat(p.expires),
            float(p.spread),
        )
    except (TypeError, ValueError):
        return None


def closed_only(df: pd.DataFrame, now: dt.datetime, open_dt: dt.datetime, settle_s: float) -> pd.DataFrame:
    """Bars of the session whose minute has ended (and settled) by `now`."""
    cut = pd.Timestamp(now) - pd.Timedelta(minutes=1) - pd.Timedelta(seconds=settle_s)
    return df[(df.t >= pd.Timestamp(open_dt)) & (df.t <= cut)].reset_index(drop=True)


def target_exit_limit(q: Quote | None, target: float) -> float | None:
    """The sell limit for the first target, or None while the exit must wait: the bid itself is at or above the
    target, and the sale is a limit at the target, so it can never fill below it. A missing, zero or crossed quote
    waits."""
    if not q:
        return None
    bid, ask = float(q[0]), float(q[1])
    if bid <= 0 or ask < bid or bid < target:
        return None
    return round(target, 2)


def sales_of(view: EngineView, p: Plan) -> tuple[float, float | None]:
    """(shares sold, their average price) across every sell leg of a plan: its entries' stop legs, its protect
    intents and its exits."""
    qty, notional = 0.0, 0.0
    legs = [(i, "p") for i in p.entry_intents] + [(i, "p") for i in p.protect_intents]
    legs += [(i, "x") for i in p.exit_intents] + [(i, "f") for i in p.exit_intents]
    seen: set[tuple[str, str]] = set()
    for iid, leg in legs:
        if (iid, leg) in seen:
            continue
        seen.add((iid, leg))
        o = view.orders.get((iid, leg))
        if o is not None and o.qty_filled > 0 and o.avg_price is not None:
            qty += o.qty_filled
            notional += o.qty_filled * o.avg_price
    return qty, (notional / qty if qty else None)


class Day:
    """One session's decision state. Built from the journal and the plan files (so a restart rebuilds it), then
    stepped with `poll`. All of its inputs arrive as arguments; none of it touches the world."""

    def __init__(
        self,
        cfg: DayConfig,
        *,
        va: VirtualAccount,
        va_ok: bool,
        rule: stop_rule.StopRule | None,
        xrules: execution_stops.Rules | None,
        rows: list[dict[str, Any]],
        plans: list[Plan],
        view: EngineView,
        off: list[str],
        record_accepted: bool,
        latch_history: list[dict[str, Any]] | None = None,
    ) -> None:
        self.cfg, self.va, self.va_ok = cfg, va, va_ok
        self.rule, self.xrules = rule, xrules
        self.record_accepted = record_accepted
        self.out = Out()
        self.off: list[str] = list(off)
        self.day = cfg.day
        self.trial = cfg.trial
        self.gap = cfg.trial in sl.GAP_TRIALS
        self.rotate = cfg.trial == sl.ROTATION_TRIAL
        self.limits = cfg.limits
        self.pool = cfg.pool
        self.entry_end = cfg.close_dt - dt.timedelta(minutes=ENTRY_CUTOFF_MIN)
        self.flatten_dt, self.market_dt, self.verify_dt = (cfg.close_dt - dt.timedelta(minutes=m) for m in (10, 5, 2))
        self.xrows: list[dict[str, Any]] = list(rows)
        self.xfired: list[str] = []
        self.xsince = (
            execution_stops.last_reset(
                latch_history if latch_history is not None else va.latch_history, xrules.decision
            )
            if xrules is not None and va_ok
            else ""
        )
        self.losers, self.realised, self.closed_n = day_state(rows, self.day)
        self.journaled = {str(r.get("trade_id")) for r in rows if r.get("event") == "trade_closed"}
        self.account_unsaved = False
        self.store_broken = False
        self.journal_broken = False
        self.plans: dict[str, Plan] = {p.trade_id: p for p in plans}
        today = [p for p in plans if p.date == self.day.isoformat()]
        self.orders_before = sum(p.sends for p in today)
        self.plan: Plan | None = next((p for p in today if p.active and p.origin == "entry"), None)
        self.staged: sl.Staged | None = staged_of(self.plan) if self.plan is not None else None
        self.held: list[Plan] = [p for p in plans if p.active and p is not self.plan]
        self.made: list[Plan] = []
        self.counts: dict[str, int] = {}
        self.kill_on = False
        self.intent_of: dict[str, tuple[Plan, str]] = {}
        for p in plans:
            for i in p.entry_intents:
                self.intent_of[i] = (p, "entry")
            for i in p.protect_intents:
                self.intent_of[i] = (p, "stop")
            for i in p.exit_intents:
                self.intent_of[i] = (p, "exit")
        self.sent_at: dict[str, dt.datetime] = {}  # when each intent of this process was built
        self.ttl_of: dict[str, int] = {}
        # ---- the day's name and what is settled about it (rebuilt from plans and journal) ----
        self.primary: str | None = None
        self.gctx: dict[str, Any] | None = None
        self.gap_selected = False
        self.gap_done = ""
        self.gap_dead: set[str] = set()
        self.gap_said: set[str] = set()
        self.gap_walked = 0
        self.gap_minute: pd.Timestamp | None = None
        self.gap_why_seen: tuple[tuple[str, str], ...] | None = None
        self.gap_why_tally: dict[str, dict[str, int]] = {}
        self.gap_why_last: dict[str, dict[str, Any]] = {}
        self.gap_rested = ""
        self.grot: Rotation | None = None
        self.gap_n = max((p.attempt for p in today if p.origin == "entry"), default=0)
        self.wt: sl.WTState | None = None
        self.wt_tries: dict[float, int] = {}
        self.bare_polls: dict[str, int] = {}
        self.quote_down: dict[str, dt.datetime] = {}
        self.quote_paged: set[str] = set()
        self.held_try: dict[str, dt.datetime] = {}
        self.protect_failed: dict[str, str] = {}
        self.unknown_said: set[str] = set()
        self.loop_errs = 0
        self._rebuild(rows, today)
        self._view = view
        self._now = cfg.open_dt
        self._quotes: Mapping[str, Quote | None] = {}

    # ---- plumbing --------------------------------------------------------------------------------------------------
    def drain(self) -> Out:
        out, self.out = self.out, Out()
        return out

    def log(self, event: str, **kw: Any) -> None:
        self.out.rows.append((event, kw))
        if event in X_EVENTS:
            self.xrows.append({"event": event, **kw})
            self.x_check(False)

    def page(self, op: str, key: str, title: str, message: str, priority: int = 4) -> None:
        self.out.pages.append(Page(op, key, title, message, priority))

    def save(self, p: Plan) -> None:
        self.out.saves[p.trade_id] = p

    def bump(self, key: str) -> None:
        self.counts[key] = self.counts.get(key, 0) + 1

    def refuse(self, reason: str) -> None:
        self.off.append(reason)
        self.log("refuse_to_arm", reason=reason, exits_only=True)

    # ---- the stop rule and the execution stops --------------------------------------------------------------------
    def arm_checks(self) -> None:
        """At arming: the stop rule and the execution stops, read from the journal. A fired one latches the book."""
        rows = self.xrows
        fired = None
        if self.rule is not None and self.va_ok:
            fired = stop_rule.evaluate(self.rule, rows, self.day)
        elif self.rule is None:
            self.refuse("no stop rule in the engine config (risk.stop_rule)")
        if self.rule is not None and fired is not None:
            if not self.va.latched and self.va_ok:
                self.va.latch(stop_rule.latch_reason(fired, self.rule))
                self.out.account_dirty = True
                self.log("stop_rule", kind=fired.kind, detail=fired.detail, decision=self.rule.decision)
                self.page(
                    "once",
                    "gh:stop-rule",
                    f"Gap Hunter stopped by its stop rule ({sanitise.code(self.rule.decision)})",
                    "The rule fired; the journal (stop_rule) has its numbers. Entries stay off until a new "
                    "decision record changes the rule or retires the engine and its latch is cleared.",
                    4,
                )
            self.refuse(f"stop rule {fired.kind} ({self.rule.decision}): {fired.detail}")
        if self.xrules is None:
            self.refuse("no execution stops in the engine config (risk.execution_stops)")
        self.x_check(True)

    def x_check(self, arming: bool) -> None:
        """Latch the book on the first execution stop that holds: entries off, exits on, until a record clears it."""
        if self.xrules is None or not self.va_ok or self.xfired:
            return
        x = execution_stops.evaluate(self.xrules, self.xrows, self.xsince)
        if x is None:
            return
        self.xfired.append(x.code)
        new = not self.va.latched
        if new:
            self.va.latch(execution_stops.latch_reason(x, self.xrules))
            self.out.account_dirty = True
        self.log(
            "execution_stop", code=x.code, detail=x.detail, decision=self.xrules.decision, arming=arming, new_latch=new
        )
        if new:
            self.page(
                "once",
                "gh:execution-stop",
                f"Gap Hunter stopped: execution stop {sanitise.code(x.code)}",
                "An execution fault latched the desk: no new entry, exits still managed. The journal "
                "(execution_stop) says which. Only a new decision record clears it.",
                5,
            )
        why = f"execution stop {x.code} ({self.xrules.decision}): {x.detail}"
        if arming:
            self.refuse(why)
        else:
            self.off.append(why)

    # ---- rebuild after a restart ------------------------------------------------------------------------------------
    def _rebuild(self, rows: list[dict[str, Any]], today: list[Plan]) -> None:
        if not self.gap:
            return
        if any(p.filled_qty for p in today if p.origin == "entry"):
            self.gap_done = "traded"  # one trade a day: a fill is the day's trade, open or closed
        for r in rows:
            if str(r.get("day")) != self.day.isoformat():
                continue
            ev = r.get("event")
            if ev == "gap_primary" and not self.gap_selected:
                self.gap_selected = True
                if r.get("symbol"):
                    try:
                        self.primary, self.gctx, _ = gap_selection(
                            self.pool, self.day, self.cfg.open_dt, symbol=str(r["symbol"])
                        )
                    except (KeyError, TypeError, ValueError) as e:
                        self.log("gap_context_unreadable", day=self.day, error=e.__class__.__name__)
            elif ev == "gap_names" and self.rotate and self.grot is None:
                self.grot = self._rot_names([(int(k), str(s)) for k, s in (r.get("names") or [])])[0]
            elif ev == "gap_day_done" and not self.gap_done:
                self.gap_done = str(r.get("reason") or "done")
            elif ev in ("signal_blocked", "entry_not_placed") and r.get("dead"):
                self.gap_dead.add(str(r["dead"]))
        if self.grot is None and self.rotate and self.gap_selected and not self.gap_done:
            # a restart between `gap_primary` and `gap_names`: the names come from the same pool, so choose them now
            self._rot_select()
        if self.plan is not None:
            self.gap_rested = (f"{self.plan.symbol}|" if self.rotate else "") + (
                f"{self.plan.code}|{self.plan.signal_t}|{self.plan.trigger:.2f}|{self.plan.initial_stop:.2f}"
            )

    def _rot_names(self, tier2: list[tuple[int, str]]) -> tuple[Rotation, list[int]]:
        named: list[tuple[int, str, dict[str, Any]]] = []
        missing: list[int] = []
        for rank, sym in tier2:
            try:
                _, ctx, _ = gap_selection(self.pool, self.day, self.cfg.open_dt, symbol=sym)
            except (KeyError, TypeError, ValueError):
                ctx = None
            if ctx is None:
                missing.append(rank)
            else:
                named.append((rank, sym, ctx))
        return Rotation(named, pd.Timestamp(self.cfg.open_dt) + pd.Timedelta(minutes=1)), missing

    def _rot_select(self) -> None:
        tier2, info = rotation_tier2(self.pool, self.day)
        rot, missing = self._rot_names(tier2)
        self.grot = rot
        self.log(
            "gap_names", day=self.day, trial=self.trial, names=[[k, s] for k, s in tier2], no_context=missing, **info
        )

    # ---- what the loop must read -----------------------------------------------------------------------------------
    def bar_symbols(self) -> list[str]:
        """The names whose closed bars the next poll needs."""
        if not self.gap or (self.gap_done and self.plan is None):
            live: list[str] = []
        elif self.rotate:
            live = [s for _, s, _ in self.grot.names] if self.grot is not None and not self.gap_done else []
        else:
            live = [self.primary] if self.primary is not None and not self.gap_done else []
        return sorted(set(live) | ({self.plan.symbol} if self.plan is not None else set()))

    def quote_symbols(self) -> list[str]:
        syms = set(self.bar_symbols())
        syms |= {p.symbol for p in [self.plan, *self.held] if p is not None and p.active}
        return sorted(syms)

    def tracked_intents(self) -> list[str]:
        """Every intent of a plan still being followed: the gateway is asked about these each poll."""
        out: list[str] = []
        for p in self.plans.values():
            if p.active or not p.recorded:
                out += p.all_intents
        for p in self.made:
            out += [i for i in p.all_intents if i not in out]
        return list(dict.fromkeys(out))

    def needs_selection(self) -> bool:
        return self.gap and not self.gap_selected

    # ---- gates ----------------------------------------------------------------------------------------------------
    def gates(self, now: dt.datetime) -> list[str]:
        out = [f"entries_off:{r}" for r in self.off]
        if self.kill_on:
            out.append("kill")
        if self.va.latched:
            out.append(f"latched:{self.va.latch_reason}")
        stop_why = day_stopped(self.losers, self.realised)
        if stop_why:
            out.append(f"day_stop:{stop_why}")
        if self.va.trades_by_day.get(self.day.isoformat(), 0) >= self.limits.max_entries_per_day:
            out.append("max_entries_per_day")
        if self.store_broken:
            out.append("plan_not_persisted")
        if self.account_unsaved:
            out.append("account_not_persisted")
        if self.journal_broken:
            out.append("journal_not_written")
        if not self._view.ok:
            out.append("state_unread")
        out += [f"gateway_entries_off:{c}" for c in self._view.entries_off]
        if sum(1 for p in [self.plan, *self.held] if p is not None and p.active) >= MAX_OPEN_POSITIONS:
            out.append("exposure_exists")
        return out

    # ---- one poll ---------------------------------------------------------------------------------------------------
    def poll(self, obs: Obs) -> Out:
        """One poll. Never raises for a decision: an error inside it is a `loop_error` row and the poll ends."""
        self._view = obs.view
        self._quotes = obs.quotes
        self._now = obs.now
        now = obs.now
        try:
            self._poll(obs, now)
        except (ArithmeticError, KeyError, IndexError, TypeError, ValueError, AssertionError, FailClosedError) as e:
            self.log("loop_error", error=repr(e)[:300])
            self.loop_errs += 1
            if self.loop_errs == LOOP_ERROR_PAGE_POLLS:
                self.page(
                    "once",
                    "gh:loop-error",
                    "Gap Hunter's poll keeps failing",
                    f"The last {sanitise.count(self.loop_errs)} polls in a row failed. It keeps trying; the "
                    "journal (loop_error) has each error.",
                    5,
                )
        else:
            self.loop_errs = 0
        return self.drain()

    def _poll(self, obs: Obs, now: dt.datetime) -> None:
        view = obs.view
        kill_now = obs.entries_off_file or view.kill_state >= 1
        if kill_now != self.kill_on:
            self.kill_on = kill_now
            self.log("kill_state", on=self.kill_on)
        self._unknown_positions(view)
        self._unprotected(view)
        for p in [self.plan, *self.held]:
            if p is not None and p.active:
                self.sync(p, view, now)
                self.protect(p, obs)
        # carried-over plans: out at once (retried every 5 minutes)
        for h in self.held:
            last = self.held_try.get(h.trade_id)
            if (
                h.state in ACTIVE_POSITION
                and now < self.verify_dt
                and (last is None or (now - last).total_seconds() >= HELD_EXIT_RETRY_S)
            ):
                self.held_try[h.trade_id] = now
                self.exit_now(h, None, "adopted_exit", obs, market=True)
            self.close_out(h, view)
        self.held = [h for h in self.held if h.active]
        if self.gap and not self.gap_selected:
            self.gap_select()
        if self.plan is not None:
            if isinstance(self.plan, Plan) and self.plan.state == "entry_working" and not obs.bars_ok:
                self.cancel_entry(self.plan, "bars_unread", obs)
            self.manage(self.plan, obs)
            if not self.plan.active:
                self.finish(self.plan, now, view)
        if self.gap and obs.bars_ok and self.bar_symbols():
            self.gap_entries(obs)

    # ---- positions the engine did not open ----------------------------------------------------------------------------------
    def _unknown_positions(self, view: EngineView) -> None:
        """A position no plan accounts for is never adopted, sold or managed: entries go off and the owner is paged
        (unknown_position_refusal). A short is never covered by the engine."""
        owned = {p.symbol for p in [self.plan, *self.held] if p is not None and p.active}
        for sym, pos in view.positions.items():
            if sym in owned or not pos.qty or sym in self.unknown_said:
                continue
            self.unknown_said.add(sym)
            if pos.qty < 0:
                self.log("short_position", symbol=sym, qty=pos.qty)
                self.off.append("a short position is held")
                self.page(
                    "once",
                    "gh:short",
                    "Gap Hunter account is SHORT",
                    f"Short {sanitise.count(abs(pos.qty))} share(s). This account must never be short. "
                    "Nothing is bought back automatically; the journal (short_position) names it.",
                    5,
                )
            else:
                self.log("unknown_position", symbol=sym, qty=pos.qty)
                self.off.append("a position the engine did not open is held")
                self.page(
                    "once",
                    "gh:unknown-position",
                    "Gap Hunter found a position it did not open",
                    f"A long position of {sanitise.count(pos.qty)} share(s) has no plan. It is never adopted "
                    "or sold by the engine; entries are off. The journal (unknown_position) names it.",
                    4,
                )

    def _unprotected(self, view: EngineView) -> None:
        """A position the engine owns with no resting stop, as the last poll left it. First and in its own step: a
        failed read is unknown (never "unprotected")."""
        if not view.ok:
            self.log("unprotected_unread")
            return
        for p in [self.plan, *self.held]:
            if p is None or p.state not in ACTIVE_POSITION:
                continue
            pos = view.position(p.symbol)
            bare = pos is not None and pos.qty > 0 and not pos.protected_at_broker
            self.bare_polls[p.trade_id] = self.bare_polls.get(p.trade_id, 0) + 1 if bare else 0
            if bare and not self.xfired:
                self.log("unprotected", trade_id=p.trade_id, polls=self.bare_polls[p.trade_id])

    # ---- sync a plan with what the gateway says --------------------------------------------------------------------------
    def entry_live(self, p: Plan, view: EngineView, now: dt.datetime) -> bool:
        """Is the plan's newest entry intent still alive (working, unresolved, or too young to read as gone)?"""
        if not p.entry_intents:
            return False
        iid = p.entry_intents[-1]
        o = view.order(iid, "e")
        if o is not None:
            return o.status in (WORKING, UNRESOLVED)
        sent = self.sent_at.get(iid)
        life = self.ttl_of.get(iid, 60)
        if sent is None:
            return iid in view.working_ids
        return iid in view.working_ids or (now - sent).total_seconds() <= life + ENTRY_TTL_GRACE_S

    def sync(self, p: Plan, view: EngineView, now: dt.datetime) -> None:
        if not view.ok:
            return
        legs = [view.order(i, "e") for i in p.entry_intents]
        filled = sum(o.qty_filled for o in legs if o is not None)
        if filled > p.filled_qty:
            notional = sum(o.qty_filled * (o.avg_price or 0.0) for o in legs if o is not None)
            p.filled_qty = int(min(filled, p.qty))
            p.avg_entry = round(notional / filled, 4) if filled and notional else p.avg_entry
            if p.state == "entry_working":
                p.state = "in_position"
            self.save(p)
            self.on_entry(p)
        if p.state == "entry_working":
            reject = next((o for o in legs if o is not None and o.status == "rejected"), None)
            if p.filled_qty == 0 and not self.entry_live(p, view, now):
                why = (
                    "rejected"
                    if reject is not None
                    else str(p.wt.get("cancel_why", "withdrawn"))
                    if p.cancel_entry
                    else "expired"
                    if self._window_over(p, now)
                    else None
                )
                if why is not None:
                    if not p.cancel_entry:  # it ended by its own short life: journaled as the paper desk journals it
                        self.log(
                            "entry_cancelled",
                            trade_id=p.trade_id,
                            symbol=p.symbol,
                            why=why,
                            filled=0,
                            state="aborted",
                            code=p.code,
                        )
                    p.state = "aborted"
                    p.log.append(["entry_ended", why])
                    self.bump(why)
                    self.save(p)
        if p.state in ACTIVE_POSITION:
            sold, _ = sales_of(view, p)
            pos = view.position(p.symbol)
            qty_now = pos.qty if pos is not None else 0.0
            if p.filled_qty and sold >= p.filled_qty - 1e-9:
                p.state = "closed"
                self.save(p)
            elif p.filled_qty and qty_now == 0 and not self.entry_live(p, view, now):
                p.flat_polls += 1
                if p.flat_polls >= 2:  # flat at the broker with no sell of ours to explain it: closed by another path
                    p.state = "closed"
                    self.save(p)
            else:
                p.flat_polls = 0
            if p.state == "exiting" and not any(self._live(view, i, ("x", "f")) for i in p.exit_intents):
                p.state = "in_position"  # the exit's life ran out unfilled: the stop at the broker is the exit again
            sold_part = sum(o.qty_filled for i in p.partial_intents if (o := view.order(i, "x")) is not None)
            p.partial_qty = int(sold_part)
        if p.state == "closed" and p.exit_fill_price is None:
            _, avg = sales_of(view, p)
            p.exit_fill_price = avg
            if not p.exit_reason:
                p.exit_reason = "stop" if self._stop_fill(p, view) is not None else "closed_at_broker"

    def _live(self, view: EngineView, iid: str, legs: tuple[str, ...]) -> bool:
        """Is an order of this intent alive: the gateway says working, or it has said nothing yet and the intent is
        young. An order still working long after its own life is not trusted to be alive."""
        sent = self.sent_at.get(iid)
        age = (self._now - sent).total_seconds() if sent is not None else None
        life = self.ttl_of.get(iid)
        if age is not None and life is not None and age > life + 60:
            return False
        for leg in legs:
            o = view.orders.get((iid, leg))
            if o is not None and o.status in (WORKING, UNRESOLVED):
                return True
        if any(view.orders.get((iid, leg)) is not None for leg in (*legs, "")):
            return False
        return age is not None and age <= (life or 60) + ENTRY_TTL_GRACE_S

    def _unseen(self, view: EngineView, iid: str) -> bool:
        """An intent this process sent that the gateway has not reported on yet, and that is still young."""
        sent = self.sent_at.get(iid)
        if sent is None or any(k[0] == iid for k in view.orders):
            return False
        return (self._now - sent).total_seconds() <= 60 + ENTRY_TTL_GRACE_S

    def _window_over(self, p: Plan, now: dt.datetime) -> bool:
        try:
            return now >= dt.datetime.fromisoformat(p.expires) if p.expires else False
        except ValueError:
            return True

    def on_entry(self, p: Plan) -> None:
        if self.va_ok and self.va.count_entry(self.day, p.trade_id):
            self.out.account_dirty = True
        if p.origin == "entry":
            self.page(
                "fire",
                "gh:position",
                "Gap Hunter is in a trade",
                "Its entry filled and its stop rests. The journal (entry_filled) has the trade.",
                3,
            )
        q = self._quotes.get(p.symbol)
        self.log(
            "entry_filled",
            trade_id=p.trade_id,
            symbol=p.symbol,
            qty=p.filled_qty,
            price=p.avg_entry,
            nbbo=[q[0], q[1]] if q else None,
            code=p.code,
        )

    # ---- protection (a stop that did not rest is asked for again, and the exit is still managed) -------------------------
    def protect(self, p: Plan, obs: Obs) -> None:
        if p.state not in ACTIVE_POSITION or not obs.view.ok:
            return
        failed = self.protect_failed.pop(p.trade_id, None)
        bare = self.bare_polls.get(p.trade_id, 0) >= UNPROTECTED_RESTOP_POLLS
        if failed is None and not bare:
            return
        self.log("protect_failed", trade_id=p.trade_id, symbol=p.symbol, error=failed or "NO_RESTING_STOP")
        self.page(
            "once",
            "gh:protect-failed",
            "Gap Hunter could not protect a position",
            "The gateway refused or did not rest the stop for an open position. The engine asks for it again "
            "and keeps managing the exit; if the market is already under the stop it sells at a collared "
            "limit. The journal (protect_failed) names the trade.",
            5,
        )
        pos = obs.view.position(p.symbol)
        qty = int(pos.qty) if pos is not None and pos.qty > 0 else p.filled_qty - p.partial_qty
        if qty > 0 and not any(self._unseen(obs.view, i) for i in p.protect_intents[-1:]):
            self.send_stop(p, p.stop, qty, obs, "STOP_RESTORE")
        q = obs.quotes.get(p.symbol)
        if q is not None and 0 < float(q[0]) <= p.stop and not self._exit_live(p):
            p.wt["exit"] = "stop"
            self.save(p)
            self.log("exit_signal", trade_id=p.trade_id, symbol=p.symbol, reason="stop", why="stop_under_market")
            self.exit_now(p, None, "stop", obs, market=True)

    # ---- intents --------------------------------------------------------------------------------------------------------
    def _decision_ts(self, now: dt.datetime) -> dt.datetime:
        return pd.Timestamp(now).floor("s").to_pydatetime()

    def _build(self, d: intents.Draft, now: dt.datetime) -> dict[str, Any] | None:
        try:
            doc = intents.build(d, self.cfg.engine, self.cfg.account_ref, self.day, now)
        except FailClosedError as e:
            self.log("intent_invalid", kind=d.kind, role=d.role, error=e.__class__.__name__)
            return None
        iid = str(doc["intent_id"])
        self.sent_at[iid] = now
        ttl = (doc.get("order") or {}).get("ttl_s")
        if ttl is not None:
            self.ttl_of[iid] = int(ttl)
        return doc

    def _collar_price(self, p: Plan, obs: Obs) -> tuple[float, float] | None:
        """(limit, reference) for a forced sell: under the bid by the collar. With no fresh quote the newest closed
        bar's close stands in for the bid. None when there is nothing to price from."""
        q = obs.quotes.get(p.symbol)
        ref: float | None = None
        if q is not None and q[0] > 0 and q[1] >= q[0]:
            ref = float(q[0])
        else:
            b = obs.bars.get(p.symbol)
            if b is not None and len(b):
                ref = float(b.c.iloc[-1])
        if ref is None or ref <= 0:
            return None
        collar = max(self.cfg.collar_min_usd, ref * self.cfg.collar_pct / 100)
        return max(0.01, round(ref - collar, 2)), ref

    def _exit_live(self, p: Plan) -> bool:
        return any(self._live(self._view, i, ("x", "f")) for i in p.exit_intents[-1:])

    def send_stop(self, p: Plan, price: float, qty: int, obs: Obs, why: str) -> bool:
        ref = obs.quotes.get(p.symbol)
        mid = (ref[0] + ref[1]) / 2 if ref else (p.avg_entry or p.trigger)
        d = intents.Draft(
            "protect",
            p.symbol,
            "sell",
            int(qty),
            "stop",
            None,
            round(price, 2),
            "gtc",
            None,
            None,
            round(max(0.0, ((p.avg_entry or p.trigger) - price) * qty), 2),
            mid,
            self._decision_ts(obs.now),
            code_of(why),
            p.trade_id,
            "stop",
        )
        doc = self._build(d, obs.now)
        if doc is None:
            return False
        p.protect_intents.append(doc["intent_id"])
        p.protect_prices[doc["intent_id"]] = round(price, 2)
        self.intent_of[doc["intent_id"]] = (p, "stop")
        p.sends += 1
        self.out.docs.append(doc)
        self.save(p)
        return True

    def exit_now(self, p: Plan, limit: float | None, reason: str, obs: Obs, market: bool = False) -> bool:
        """Sell what is left of the position: a limit at `limit`, or, for a market exit, a limit under the bid by
        the collar (collared_exit). One exit lives at a time: a new one waits until the last reads terminal."""
        if self._exit_live(p):
            return False
        pos = obs.view.position(p.symbol)
        sold, _ = sales_of(obs.view, p)
        qty = int(pos.qty) if pos is not None and pos.qty > 0 else int(p.filled_qty - sold)
        if qty <= 0:
            return False
        ref: float
        if limit is None:
            c = self._collar_price(p, obs)
            if c is None:
                self.log("exit_unpriced", trade_id=p.trade_id, symbol=p.symbol, reason=reason)
                return False
            limit, ref = c
        else:
            q = obs.quotes.get(p.symbol)
            ref = float(q[0]) if q else limit
        d = intents.Draft(
            "exit",
            p.symbol,
            "sell",
            qty,
            "limit",
            round(limit, 2),
            None,
            "day",
            EXIT_TTL_S,
            None,
            round(max(0.0, ((p.avg_entry or p.trigger) - limit) * qty), 2),
            ref,
            self._decision_ts(obs.now),
            code_of(reason),
            p.trade_id,
            "exit",
        )
        doc = self._build(d, obs.now)
        if doc is None:
            return False
        p.exit_intents.append(doc["intent_id"])
        self.intent_of[doc["intent_id"]] = (p, "exit")
        p.sends += 1
        p.exit_reason = p.exit_reason or reason
        if p.state == "in_position":
            p.state = "exiting"
        self.out.docs.append(doc)
        self.save(p)
        return True

    def partial_exit(self, p: Plan, qty: int, px: float, reason: str, obs: Obs) -> bool:
        if self._exit_live(p):
            return False
        q = obs.quotes.get(p.symbol)
        d = intents.Draft(
            "exit",
            p.symbol,
            "sell",
            int(qty),
            "limit",
            round(px, 2),
            None,
            "day",
            PARTIAL_TTL_S,
            None,
            round(max(0.0, ((p.avg_entry or p.trigger) - px) * qty), 2),
            float(q[0]) if q else px,
            self._decision_ts(obs.now),
            code_of(reason),
            p.trade_id,
            "partial",
        )
        doc = self._build(d, obs.now)
        if doc is None:
            return False
        p.exit_intents.append(doc["intent_id"])
        p.partial_intents.append(doc["intent_id"])
        self.intent_of[doc["intent_id"]] = (p, "exit")
        p.sends += 1
        self.out.docs.append(doc)
        self.save(p)
        return True

    def acked(self, doc: Mapping[str, Any], ack: intents.Ack, now: dt.datetime) -> None:
        """The gateway's answer to one intent. A refusal is journaled and handed to the logic that cares; an answer
        of `unknown` changes nothing (the same document is posted again)."""
        iid = str(doc["intent_id"])
        hit = self.intent_of.get(iid)
        if hit is None or ack.outcome == intents.UNKNOWN:
            return
        p, role = hit
        if ack.took:
            if role == "stop":
                want = p.protect_prices.get(iid)
                if want is not None and want > p.stop:
                    if p.stop0 is None:
                        p.stop0 = p.stop  # R is measured against the stop the trade entered with
                    p.stop = want
                    self.save(p)
                    self.log(
                        "stop_moved",
                        trade_id=p.trade_id,
                        symbol=p.symbol,
                        code=p.code,
                        stop=want,
                        why="breakeven" if p.wt.get("stop_reason", "stop") == "stop" else p.wt.get("stop_reason"),
                    )
            return
        # refused for good
        if role == "entry":
            self.log(
                "entry_not_placed",
                trade_id=p.trade_id,
                symbol=p.symbol,
                state="aborted",
                detail=ack.reason,
                dead="" if ack.reason in TRANSIENT_ENTRY_REFUSALS else self.gap_rested,
            )
            if p.state == "entry_working" and p.filled_qty == 0:
                p.state = "aborted"
                self.save(p)
                if ack.reason not in TRANSIENT_ENTRY_REFUSALS:  # a pause that ends by itself does not spend the signal
                    self.gap_dead.add(self.gap_rested)
                self.bump("not_placed")
                if self.plan is p:
                    self.plan, self.staged, self.gap_rested = None, None, ""
        elif role == "cancel":
            self.log(
                "cancel_refused", trade_id=p.trade_id, symbol=p.symbol, reason=ack.reason
            )  # its ttl_s still ends it
        elif role == "stop" and ack.reason in ("STOP_MOVE_DEFERRED", "STOP_NOT_RAISED"):
            # the gateway remembers the higher level and rests it once the old stop's cancel is confirmed; never re-post
            want = p.protect_prices.get(iid)
            if want is not None and want > p.stop:
                if p.stop0 is None:
                    p.stop0 = p.stop
                p.stop = want
                self.save(p)
            self.log("stop_move_deferred", trade_id=p.trade_id, symbol=p.symbol, code=p.code, stop=want, why=ack.reason)
        elif role == "stop":
            self.protect_failed[p.trade_id] = ack.reason or "REFUSED"
            want = p.protect_prices.get(iid)
            self.log("stop_move_failed", trade_id=p.trade_id, symbol=p.symbol, code=p.code, stop=want, why=ack.reason)
            if want is not None:
                p.wt["stop_refused"] = want
                self.save(p)
        else:
            self.log("exit_refused", trade_id=p.trade_id, symbol=p.symbol, reason=ack.reason)

    # ---- bookings ------------------------------------------------------------------------------------------------------------
    def close_out(self, p: Plan, view: EngineView) -> None:
        self.book(p, dt.date.fromisoformat(p.date), view)

    def book(self, p: Plan, trade_day: dt.date, view: EngineView) -> None:
        """Book a closed plan into the budget book and the journal, once each, in that order."""
        if p.state != "closed" or p.recorded or not p.filled_qty:
            return
        px = p.exit_fill_price
        estimated = px is None
        stop0 = p.initial_stop
        px = px if px is not None else p.stop
        entry = p.avg_entry or 0.0
        own = (self.trial if self.gap else sl.GAP_TRIAL) if p.origin == "entry" else None
        if p.exit_reason == "stop" and p.wt.get("stop_reason") == "runner_prior_5m_low":
            p.exit_reason = "runner_prior_5m_low"  # the engine's name for a stop-out once the stop has trailed
        more: dict[str, Any] = {"code": p.code, "partial_qty": p.partial_qty, "final_stop": p.stop}
        attributed = p.origin == "entry"
        priced = entry > 0  # no entry price: journaled, never booked as a gain
        if (
            attributed
            and priced
            and self.va_ok
            and self.va.record_round_trip(
                trade_day, self.cfg.nxt, cost=p.filled_qty * entry, proceeds=p.filled_qty * px, trade_id=p.trade_id
            )
        ):
            self.account_unsaved = True
        if self.account_unsaved and self.va_ok:
            self.out.account_dirty = True
        if p.trade_id not in self.journaled:
            r_mult = (px - entry) / (entry - stop0) if attributed and entry > stop0 else None
            stop_fill = self._stop_fill(p, view)
            if stop_fill is not None:
                more = {**more, "stop_fill": stop_fill[0], "stop_price": stop_fill[1]}
            self.log(
                "trade_closed",
                day=trade_day,
                trial=own,
                symbol=p.symbol,
                entry=entry,
                exit=px,
                exit_price_estimated=estimated,
                stop=stop0,
                qty=p.filled_qty,
                R=r_mult,
                reason=p.exit_reason,
                trade_id=p.trade_id,
                origin=p.origin,
                booked=attributed and priced and self.va_ok,
                virtual=asdict(self.va) if self.va_ok else None,
                **more,
            )
            self.journaled.add(p.trade_id)
            if p.origin == "entry" and trade_day == self.day:
                self.page(
                    "resolve",
                    "gh:position",
                    "Gap Hunter closed its trade",
                    f"Closed at {sanitise.r_multiple(r_mult)}"
                    f"{' (exit price estimated)' if estimated else ''}. The journal (trade_closed) has the trade.",
                )
            if attributed and trade_day == self.day:
                x = -1.0 if r_mult is None or estimated else float(r_mult)
                self.closed_n, self.realised = self.closed_n + 1, self.realised + x
                self.losers = self.losers + 1 if x < 0 else 0
        if self.va_ok and p.trade_id in self.journaled:
            p.recorded = True
            self.save(p)

    def _stop_fill(self, p: Plan, view: EngineView) -> tuple[float, float] | None:
        """The stop order's own fill (the exit price above averages every sell of the plan): (fill, stop price)."""
        for iid in reversed([*p.protect_intents]):
            o = view.orders.get((iid, "p"))
            price = p.protect_prices.get(iid)
            if o is not None and o.qty_filled > 0 and o.avg_price and price:
                return o.avg_price, price
        for iid in p.entry_intents:
            o = view.orders.get((iid, "p"))
            if o is not None and o.qty_filled > 0 and o.avg_price:
                return o.avg_price, p.initial_stop
        return None

    def finish(self, p: Plan, when: dt.datetime, view: EngineView) -> None:
        """The day's plan reached a terminal state: book it and move on."""
        self.close_out(p, view)
        traded = p.state == "closed" and bool(p.filled_qty)
        if traded:
            self.gap_end("traded", code=p.code)
        self.plan, self.staged, self.wt = None, None, None
        self.wt_tries.clear()

    # ---- Gap Hunter: one trade a day in the primary, the first registered gap entry to trigger ----------------------------
    def gap_end(self, reason: str, **kw: Any) -> None:
        """The day's one attempt is settled. Journaled once; a restart reads the row back."""
        if not self.gap_done:
            self.gap_done = reason
            if self.gap_why_tally:
                kw = {
                    **kw,
                    "rules": {
                        c: {"minutes": self.gap_why_tally[c], "last": self.gap_why_last.get(c)}
                        for c in sorted(self.gap_why_tally)
                    },
                }
            self.log("gap_day_done", **{"day": self.day, "symbol": self.primary, **kw, "reason": reason})

    def gap_select(self) -> None:
        """Choose the day's primary from the morning pool, once. No pool, or none of today: no entry this session."""
        self.gap_selected = True
        try:
            self.primary, self.gctx, info = gap_selection(self.pool, self.day, self.cfg.open_dt)
        except (KeyError, TypeError, ValueError) as e:
            self.primary, self.gctx, info = None, None, {"why": "selection_failed", "error": e.__class__.__name__}
        self.log("gap_primary", day=self.day, symbol=self.primary, **info)
        if self.rotate:
            self._rot_select()

    def gap_key(self, o: sl.GapOrder, b: pd.DataFrame, sym: str | None = None) -> str:
        trig, stop0 = sl.gap_cents(o)
        key = f"{o.code}|{pd.Timestamp(b.t.iloc[o.signal_i]).isoformat()}|{trig:.2f}|{stop0:.2f}"
        return f"{sym}|{key}" if self.rotate else key  # a signal is a name's under the rotation rule

    def cancel_entry(self, p: Plan, why: str, obs: Obs) -> None:
        """Withdraw the rest of a resting entry: it is not sent again, and its own short life ends it."""
        if p.cancel_entry:
            return
        p.cancel_entry = True
        p.wt["cancel_why"] = why
        self.save(p)
        self._send_cancel(p, obs)
        self.log(
            "entry_cancelled",
            trade_id=p.trade_id,
            symbol=p.symbol,
            why=why,
            filled=p.filled_qty,
            state=p.state,
            code=p.code,
        )

    def _send_cancel(self, p: Plan, obs: Obs) -> None:
        """Withdraw the newest entry intent at the gateway (`kind: cancel`). Its short `ttl_s` stays as the backstop."""
        live = [i for i in p.entry_intents[-1:] if self._live(obs.view, i, ("e",))]
        if not live:
            return
        d = intents.Draft(
            "cancel",
            p.symbol,
            "buy",
            0,
            "limit",
            None,
            None,
            "day",
            None,
            None,
            0.0,
            p.trigger,
            self._decision_ts(obs.now),
            code_of(f"withdraw_{p.wt.get('cancel_why', '')}"),
            target_intent_id=live[0],
            plan_id=p.trade_id,
            role="cancel",
        )
        doc = self._build(d, obs.now)
        if doc is not None:
            self.intent_of[doc["intent_id"]] = (p, "cancel")
            self.out.docs.append(doc)

    def send_entry(self, p: Plan, obs: Obs, minute: pd.Timestamp, q: Quote | None, keepalive: bool) -> bool:
        """The entry as an intent: a stop-limit buy with its protective stop attached, alive until the minute in
        progress ends (or the order's own window, if that is sooner)."""
        end = pd.Timestamp(obs.now).floor("min") + pd.Timedelta(minutes=1)
        with contextlib.suppress(ValueError):
            end = min(end, pd.Timestamp(dt.datetime.fromisoformat(p.expires))) if p.expires else end
        ttl = max(1, min(86400, int((end - pd.Timestamp(obs.now)).total_seconds())))
        qty = p.qty - p.filled_qty
        mid = (q[0] + q[1]) / 2 if q else p.trigger
        d = intents.Draft(
            "entry",
            p.symbol,
            "buy",
            qty,
            "stop_limit",
            p.limit,
            p.trigger,
            "day",
            ttl,
            (p.initial_stop, None),
            round(qty * max(0.0, p.limit - p.initial_stop), 2),
            mid,
            minute.to_pydatetime(),
            code_of(f"gap_{p.code}"),
            p.trade_id,
            "entry",
        )
        doc = self._build(d, obs.now)
        if doc is None:
            return False
        iid = str(doc["intent_id"])
        p.entry_intents.append(iid)
        self.intent_of[iid] = (p, "entry")
        if not keepalive:
            p.sends += 1
        self.out.docs.append(doc)
        self.save(p)
        return True

    def gap_place(
        self,
        want: sl.GapOrder,
        b: pd.DataFrame,
        obs: Obs,
        minute: pd.Timestamp,
        now_min: int,
        sym: str | None = None,
        rank: int | None = None,
    ) -> None:
        """The lowest valid order becomes a stop-limit entry intent, or a journaled reason why not."""
        sym = sym or self.primary
        assert sym is not None
        now = obs.now
        key = self.gap_key(want, b, sym)
        if key in self.gap_dead:
            return
        sent = self.orders_before + sum(x.sends for x in self.made)
        if sent >= GAP_ENTRY_ORDERS_MAX:
            self.gap_end("order_budget", orders=sent)  # re-pricing stops here; the cap itself is never reached
            return
        blockers = self.gates(now)
        if pd.Timestamp(b.t.iloc[-1]) != minute - pd.Timedelta(minutes=1):
            blockers.append("stale_bar")  # no print in the minute just ended: treated as halted
        q = obs.quotes.get(sym)
        quote_age = (pd.Timestamp(now) - q[2]).total_seconds() if q else None
        if q is None:
            blockers.append("no_quote")
        elif quote_age is not None and quote_age > self.limits.max_quote_age_s:
            blockers.append("quote_age")
        s, why = sl.gap_stage(sym, self.gap_n + 1, want, b, self.day, (q[1] - q[0]) if q else None, now_min)
        trig, stop0 = sl.gap_cents(want)
        row: dict[str, Any] = {
            "day": self.day,
            "symbol": sym,
            "trial": self.trial,
            "code": want.code,
            **({"rank": rank} if rank is not None else {}),
            "signal_t": pd.Timestamp(b.t.iloc[want.signal_i]),
            "nbbo": [q[0], q[1]] if q else None,
            "quote_age_s": quote_age,
            "trigger": trig,
            "stop": stop0,
        }
        if s is None:
            self.gap_dead.add(key)  # spread, collar, risk: this signal is never sent
            self.bump(why)
            self.log("signal_blocked", blockers=[why, *blockers], dead=key, **row)
            return
        skew: float | None = None
        if not blockers:
            skew = obs.skew_s
            if skew is None or abs(skew) > self.cfg.skew_max_s:
                blockers.append("clock_skew")
            else:
                self.page("resolve", "gh:clock-skew", "Gap Hunter clock check: ok", "Clock skew is back in range.")
        qty = 0
        if not blockers:
            # sized at the fill the engine expects (the trigger plus its slippage), as the engine sizes at the fill
            risk = self.va.equity * RISK_PCT / 100
            fill = s.trigger + max(sl.MIN_SLIP, s.spread / 2)
            qty = min(
                size_position(fill, s.stop, risk, self.va.settled_cash, min(self.va.equity, self.limits.max_notional)),
                self.limits.max_qty,
            )
            if qty < 1:
                blockers.append("cash_not_settled" if self.va.settled_cash < s.trigger else "size_zero")
        if blockers:
            said = f"{key}|{','.join(blockers)}"
            if said not in self.gap_said:  # a re-priced order is asked every minute: one row a reason
                self.gap_said.add(said)
                for k in blockers:
                    self.bump(k.split(":")[0])
                self.log("signal_blocked", blockers=blockers, **row)
                if "clock_skew" in blockers:
                    self.log("clock_skew", skew_s=skew, max_s=self.cfg.skew_max_s, action="entry skipped")
                    self.page(
                        "fire",
                        "gh:clock-skew",
                        "Gap Hunter skipped an entry: clock check failed",
                        "The reference clock could not be read, so the local clock could not be checked."
                        if skew is None
                        else f"The local clock is {sanitise.r_multiple(skew)} s off (limit 2 s).",
                        4,
                    )
            return
        self.gap_n += 1  # each order is its own plan
        p = Plan(
            date=self.day.isoformat(),
            symbol=sym,
            qty=qty,
            trigger=s.trigger,
            limit=s.limit,
            stop=s.stop,
            attempt=self.gap_n,
            code=want.code,
            signal_t=s.signal_t.isoformat(),
            expires=s.expires_at.isoformat(),
            spread=s.spread,
            bv=want.bv,
        )
        self.made.append(p)
        self.plans[p.trade_id] = p
        before = self.plan, self.staged, self.gap_rested
        self.plan, self.staged, self.gap_rested = p, s, key  # in play before it is sent
        placed = self.send_entry(p, obs, minute, q, keepalive=False)
        if not placed:
            p.state = "aborted"
            self.plan, self.staged, self.gap_rested = before
            self.gap_dead.add(key)
            self.bump("not_placed")
        self.log(
            "entry_placed" if placed else "entry_not_placed",
            trade_id=p.trade_id,
            qty=qty,
            limit=s.limit,
            expires=s.expires_at,
            state=p.state,
            attempt=self.gap_n,
            **({} if placed else {"dead": key}),
            **row,
        )

    def gap_entries(self, obs: Obs) -> None:
        """Once for each minute, after its bars are read: has a valid order's trigger been reached (then the day's
        attempt is spent, filled or not); otherwise, which one order should rest now."""
        now = obs.now
        if self.gap_done or (self.grot is None if self.rotate else (self.primary is None or self.gctx is None)):
            return
        if self.plan is not None and self.plan.filled_qty:
            self.gap_end(
                "traded",
                code=self.plan.code,
                **(
                    {
                        "symbol": self.plan.symbol,
                        "rank": next((k for k, s, _ in self.grot.names if s == self.plan.symbol), None),
                    }
                    if self.rotate and self.grot is not None
                    else {}
                ),
            )
            return
        settle = pd.Timedelta(seconds=self.cfg.settle_s)
        minute = (pd.Timestamp(now) - settle).floor("min")
        b = obs.bars.get(self.primary) if self.primary is not None else None
        if minute == self.gap_minute or (not self.rotate and (b is None or not len(b))):
            return
        if pd.Timestamp(now).floor("min") != minute:
            return  # the first seconds of a minute, whose predecessor's bar is not read yet: nothing is decided
        self.gap_minute = minute
        local = minute.tz_convert(ET)
        now_min = local.hour * 60 + local.minute
        resting = self.plan if self.plan is not None and self.plan.state == "entry_working" else None

        def withdraw(why: str) -> bool:
            """Withdraw the resting entry and wait for it to read terminal. True when nothing rests and nothing filled."""
            assert resting is not None
            self.cancel_entry(resting, why, obs)
            if resting.filled_qty:
                self.gap_end("traded", code=resting.code)  # it filled before the withdrawal: that is the day's trade
                return False
            if resting.active:
                self.gap_minute = None  # not yet confirmed gone: decide again next poll
                return False
            self.finish(resting, now, obs.view)
            return True

        if self.rotate:
            self.rotation_entries(obs, minute, now_min, resting, withdraw)
            return
        assert b is not None and self.gctx is not None
        hit = sl.gap_walk(b, self.gctx, start=self.gap_walked)
        if hit is not None:
            # a closed bar reached the order that should have been resting: the attempt is spent, whatever rested
            if resting is not None and not withdraw("reached"):
                return
            self.gap_walked = max(len(b) - 1, 0)
            why = "no_fill" if self.gap_rested == self.gap_key(hit.order, b) else "missed"
            self.bump(why)
            self.gap_end(why, code=hit.order.code, bar=pd.Timestamp(b.t.iloc[hit.bar_i]))
            return
        self.gap_walked = max(len(b) - 1, 0)
        if now_min >= sl.GAP_LAST_MINUTE:
            if resting is None or withdraw("windows_closed"):
                self.gap_end("no_signal")  # no rotation to another name: no trade today
            return
        reasons = sl.gap_reasons(b, self.gctx, now_min)
        self.gap_why_note(reasons, minute)
        want = sl.gap_choose([w.order for w in reasons.values() if w.order is not None])
        if resting is not None:
            if want is not None and sl.gap_cents(want) == (resting.trigger, resting.initial_stop):
                self.keep_alive(resting, obs, minute)
                return
            if not withdraw("replaced" if want is not None else "withdrawn"):
                return
        if self.plan is None and want is not None and now < self.entry_end:
            self.gap_place(want, b, obs, minute, now_min)

    def keep_alive(self, p: Plan, obs: Obs, minute: pd.Timestamp) -> None:
        """The same order is still wanted: when the last intent's short life has run out, a new one carries it on."""
        if p.cancel_entry or p.state != "entry_working" or self.entry_live(p, obs.view, obs.now):
            return
        if self._window_over(p, obs.now):
            return
        self.send_entry(p, obs, minute, obs.quotes.get(p.symbol), keepalive=True)

    def rotation_entries(
        self, obs: Obs, minute: pd.Timestamp, now_min: int, resting: Plan | None, withdraw: Any
    ) -> None:
        """The rotation rule, once for each minute: walk the tier-2 names to this minute, then do what it says. An
        attempt in the name whose order was resting spends the day, filled or not; otherwise the order it says
        rests is the engine's one resting order, in its name, replaced after a confirmed withdrawal when it changes."""
        now = obs.now
        r0 = self.grot
        assert r0 is not None
        pb = obs.bars.get(self.primary) if self.primary is not None else None
        if self.gctx is not None and pb is not None and len(pb):
            self.gap_why_note(sl.gap_reasons(pb, self.gctx, now_min), minute)
        for ev in rotation_walk(r0, obs.bars, minute):
            kind = ev.pop("kind")
            if kind == "change" and pd.Timestamp(ev["minute"]) == minute:
                at_ = pd.Timestamp(ev.pop("minute"))
                self.log(
                    "rotation_live",
                    day=self.day,
                    trial=self.trial,
                    kind="change",
                    at=at_,
                    minute=at_.tz_convert(ET).strftime("%H:%M"),
                    **ev,
                )
        if r0.done == "attempt":
            assert r0.rest is not None
            rank, sym, order = r0.rest  # the order whose bar reached its trigger
            if resting is not None and not withdraw("reached"):
                return
            sb = obs.bars[sym]
            why = "no_fill" if self.gap_rested == self.gap_key(order, sb, sym) else "missed"
            self.bump(why)
            att = r0.attempt or {}
            self.gap_end(
                why,
                code=order.code,
                symbol=sym,
                rank=rank,
                **({"bar": pd.Timestamp(att["bar"])} if att.get("bar") is not None else {}),
            )
            return
        if r0.done:  # the entry windows are over
            if resting is None or withdraw("windows_closed"):
                self.gap_end("no_signal")
            return
        want = r0.rest
        if resting is not None:
            if (
                want is not None
                and want[1] == resting.symbol
                and sl.gap_cents(want[2]) == (resting.trigger, resting.initial_stop)
            ):
                self.keep_alive(resting, obs, minute)
                return
            if not withdraw("replaced" if want is not None else "withdrawn"):
                return
        if self.plan is None and want is not None and now < self.entry_end:
            self.gap_place(want[2], obs.bars[want[1]], obs, minute, now_min, sym=want[1], rank=want[0])

    def gap_why_note(self, reasons: dict[str, sl.GapWhy], minute: pd.Timestamp) -> None:
        """Tally this minute's reason for each rule, and journal the reasons when one of them changed."""
        for code, w in reasons.items():
            per = self.gap_why_tally.setdefault(code, {})
            per[w.why] = per.get(w.why, 0) + 1
            self.gap_why_last[code] = w.row()
        key = tuple((code, w.why) for code, w in reasons.items())
        if key and key != self.gap_why_seen:
            self.gap_why_seen = key
            self.log(
                "gap_rules",
                day=self.day,
                symbol=self.primary,
                minute=minute.tz_convert(ET).strftime("%H:%M"),
                rules={code: w.row() for code, w in reasons.items()},
            )

    # ---- managing the plan in play ---------------------------------------------------------------------------------------------
    def manage(self, p: Plan, obs: Obs) -> None:
        """The day's plan: withdraw an entry the engine would not want to fill; exit an open position."""
        now = obs.now
        if p.state == "entry_working":
            b = obs.bars.get(p.symbol)
            if self.staged is None:
                verdict: str | None = "staged_unreadable"  # its life and its stop cannot be judged: it may not rest
            elif b is not None:
                verdict = sl.entry_verdict(b, self.staged, p.filled_qty, now)
            else:  # no bars read: a gap order still ends with its minute
                verdict = "expired" if now >= self.staged.expires_at else None
            if verdict is None and (now >= self.entry_end or self.kill_on):
                verdict = "kill" if self.kill_on else "entry_window_closed"
            if verdict is None and self.va.latched:
                verdict = "latched"  # an execution stop fired in the session
            if verdict is not None:
                self.cancel_entry(p, verdict, obs)
        if p.state in ACTIVE_POSITION:
            q: Quote | None = None
            if p.symbol in obs.quotes:
                q = obs.quotes[p.symbol]
                self.quote_down.pop(p.trade_id, None)
                self.quote_paged.discard(p.trade_id)
            else:
                self.log("data_timeout", what="quote", symbol=p.symbol)
                since = self.quote_down.setdefault(p.trade_id, now)
                if (now - since).total_seconds() >= QUOTE_OUTAGE_PAGE_S and p.trade_id not in self.quote_paged:
                    self.quote_paged.add(p.trade_id)
                    self.page(
                        "once",
                        "gh:data-timeout",
                        "Gap Hunter has no quotes for an open position",
                        "Quotes for its open position have failed for 2 minutes. Exits that need a quote wait; "
                        "the resting stop still protects it. The journal (data_timeout) has each failure.",
                        4,
                    )
            # a target is sold on a quote no older than the entry gate allows: a stale bid over the target (a halt
            # after a run-up) would ask for a sale that cannot fill, again at every poll
            fresh = (
                q
                if q is not None and (pd.Timestamp(now) - q[2]).total_seconds() <= self.limits.max_quote_age_s
                else None
            )
            b = obs.bars.get(p.symbol)
            if now >= self.verify_dt:
                self.exit_now(p, None, "eod_verify", obs, market=True)
            elif now >= self.market_dt:
                self.exit_now(p, None, "eod_market", obs, market=True)
            elif now >= self.flatten_dt:
                if q:
                    self.exit_now(p, round(q[0] - 0.02, 2), "eod_flatten", obs)
                else:
                    self.exit_now(p, None, "eod_flatten", obs, market=True)
            else:
                self.gap_exit(p, fresh, b, obs)

    def gap_save(self, p: Plan, s: sl.WTState) -> None:
        p.wt.update(
            entry_bar=s.entry_bar.isoformat(),
            partial_done=s.partial_done,
            last_bucket=s.last_bucket,
            stop_reason=s.stop_reason,
            stop=s.stop,
            bv_fail=s.bv_fail,
            bv_bar=s.bv_bar.isoformat() if s.bv_bar is not None else "",
        )
        self.save(p)

    def gap_wt(self, p: Plan, b: pd.DataFrame | None, now: dt.datetime) -> sl.WTState | None:
        """The exit's state for a filled plan: started once its entry bar has closed, or put back after a restart
        from what the plan kept. The entry bar is the first closed bar after the signal that reached the trigger;
        until it has closed, the stop at the broker is the whole exit."""
        if not p.avg_entry or p.avg_entry <= p.initial_stop:
            return None
        entry_bar = p.wt.get("entry_bar")
        if not entry_bar:
            if not p.wt.get("fill_seen"):
                p.wt["fill_seen"] = pd.Timestamp(now).isoformat()
                self.save(p)
            t = sl.entry_bar_time(b, self.staged) if b is not None and self.staged is not None else None
            if t is None:
                seen_at = pd.Timestamp(p.wt["fill_seen"])
                if (pd.Timestamp(now) - seen_at).total_seconds() < 120 + self.cfg.settle_s:
                    return None
                t = seen_at.floor("min")  # no bar shows the trigger: the minute the fill was seen in
            entry_bar = pd.Timestamp(t).isoformat()
        s = sl.wt_start(
            p.avg_entry,
            p.initial_stop,
            p.filled_qty + 0,
            pd.Timestamp(entry_bar),
            None,
            bv_fail=bool(p.wt.get("bv_fail")),
            bv_bar=pd.Timestamp(p.wt["bv_bar"]) if p.wt.get("bv_bar") else None,
        )
        s.partial_done = bool(p.wt.get("partial_done")) or p.partial_qty > 0
        s.last_bucket = int(p.wt.get("last_bucket", -1))
        s.stop_reason = str(p.wt.get("stop_reason", "stop"))
        s.stop = max(float(p.stop), float(p.wt.get("stop", 0.0)), s.entry if s.partial_done else s.stop0)
        self.gap_save(p, s)
        return s

    def _remaining(self, p: Plan, view: EngineView) -> int:
        pos = view.position(p.symbol)
        if pos is not None and pos.qty > 0:
            return int(pos.qty)
        sold, _ = sales_of(view, p)
        return max(0, int(p.filled_qty - sold))

    def gap_exit(self, p: Plan, q: Quote | None, b: pd.DataFrame | None, obs: Obs) -> None:
        """The registered gap exit for the plan in play: half off at the first target on the bid, the stop to
        breakeven, the stagnation stop before that target, then the stop trailed under each completed five-minute low
        and out on a five-minute close under EMA9; and out after a breakout bar without volume. The protective stop
        itself rests at the broker."""
        now, view = obs.now, obs.view
        if p.wt.get("exit"):  # an exit already asked for, and not done yet
            self.exit_now(p, None, str(p.wt["exit"]), obs, market=True)
            return
        if p.state != "in_position":
            return
        if self.wt is None:
            self.wt = self.gap_wt(p, b, now)
            if self.wt is None:
                return
        wt = self.wt
        refused = p.wt.get("stop_refused")
        if refused is not None and q is not None and 0 < float(q[0]) <= float(refused):
            # the market is already under the stop the exit wants (a gateway refuses such a stop): leave too
            p.wt["exit"] = wt.stop_reason
            p.wt.pop("stop_refused", None)
            self.save(p)
            self.log(
                "exit_signal",
                trade_id=p.trade_id,
                symbol=p.symbol,
                code=p.code,
                reason=wt.stop_reason,
                why="stop_under_market",
            )
            self.exit_now(p, None, wt.stop_reason, obs, market=True)
            return
        pend = p.wt.get("partial_pending")
        if pend:
            o = view.order(str(pend), "x")
            if o is not None and o.qty_filled >= wt.partial_qty - 1e-9:
                reason = str(p.wt.get("partial_reason", "partial_t1"))
                self.log(
                    "partial_filled",
                    trade_id=p.trade_id,
                    symbol=p.symbol,
                    code=p.code,
                    qty=int(o.qty_filled),
                    limit=wt.t1_price,
                    reason=reason,
                    state=p.state,
                )
                p.wt.pop("partial_pending", None)
                if p.state == "in_position":
                    sl.wt_on_partial(wt)  # the stop goes to breakeven (moved below)
                    self.gap_save(p, wt)
            elif o is not None and o.terminal:
                p.wt.pop("partial_pending", None)  # unfilled: asked again on a later minute
                self.save(p)
            if p.state != "in_position":
                return
        minute = str(pd.Timestamp(now).floor("min"))
        t1_due = not wt.partial_done and pd.Timestamp(now) >= wt.entry_bar + pd.Timedelta(minutes=1)
        if t1_due and not p.wt.get("partial_pending") and p.wt.get("t1_try") != minute:
            px = target_exit_limit(q, wt.t1_price)
            if px is not None:
                p.wt["t1_try"] = minute  # one try a minute: an unfilled try is never repeated at each poll
                reason = "target_all" if wt.qty0 < 2 else "partial_t1"
                self.save(p)
                if self.partial_exit(p, wt.partial_qty, px, reason, obs):
                    p.wt["partial_pending"] = p.partial_intents[-1]
                    p.wt["partial_reason"] = reason
                    self.save(p)
        # the newest closed bar, once
        if b is not None and len(b) and str(b.t.iloc[-1]) != p.wt.get("bar"):
            last = pd.Timestamp(b.t.iloc[-1])
            self.wt_tries.clear()  # a stop the gateway would not take is asked again each bar
            late = False
            if p.bv and not p.wt.get("bv_known"):
                at = np.nonzero((pd.to_datetime(b.t, utc=True) == wt.entry_bar).to_numpy())[0]
                pmb = self.gctx.get("pm_bars") if self.gctx else None
                got = sl.gap_bv(p.bv, b, pmb, int(at[0])) if len(at) else None
                if got is not None:
                    wt.bv_bar, wt.bv_fail = pd.Timestamp(b.t.iloc[got[0]]).tz_convert("UTC"), got[1]
                    p.wt["bv_known"] = True
                    late = got[1] and last > wt.bv_bar  # its bar was not read when it closed: out now
            acts = sl.wt_step(b, wt)
            if late:
                acts = [sl.WTAction("exit", "breakout_volume_fail")]
            p.wt["bar"] = str(b.t.iloc[-1])
            self.gap_save(p, wt)
            for act in acts:
                if act.kind == "exit":
                    p.wt["exit"] = act.reason
                    self.save(p)
                    self.log("exit_signal", trade_id=p.trade_id, symbol=p.symbol, code=p.code, reason=act.reason)
                    self.exit_now(p, None, act.reason, obs, market=True)
                    return
        # the stop where the exit wants it: breakeven after the target, then each completed five-minute low
        want = round(wt.stop, 2)
        if (
            want > p.stop + 1e-9
            and self.wt_tries.get(want, 0) < STOP_MOVE_TRIES
            and not any(self._unseen(view, i) for i in p.protect_intents[-1:])
        ):
            self.wt_tries[want] = self.wt_tries.get(want, 0) + 1
            qty = self._remaining(p, view)
            if p.wt.get("partial_pending"):
                qty = max(0, qty - wt.partial_qty)  # the shares being sold are not the stop's
            if qty > 0:
                p.wt["stop_reason"] = wt.stop_reason
                self.send_stop(p, want, qty, obs, "stop_move_breakeven" if wt.stop_reason == "stop" else wt.stop_reason)

    # ---- the end of the session ---------------------------------------------------------------------------------------------
    def end_of_session(self, view: EngineView, now: dt.datetime) -> bool:
        """After the close: what is left in the account is journaled and paged. Returns whether flat was verified.
        Nothing is sold here: an order outlives the session only as a resting stop at the broker, and the engine
        sends no new order after the close."""
        if not view.ok:
            self.log(
                "END_OF_DAY_NOT_FLAT", error="could not verify flat after the close: the account state was not readable"
            )
            self.page(
                "fire",
                "gh:not-flat",
                "Gap Hunter could not verify flat after the close",
                "The gateway's state could not be read after the close, or the end-of-day checks failed part "
                "way. Check the account; the journal (END_OF_DAY_NOT_FLAT) has the error.",
                5,
            )
            return False
        long_left = short_left = False
        for sym, pos in sorted(view.positions.items()):
            owned = next((p for p in [self.plan, *self.held] if p is not None and p.symbol == sym and p.active), None)
            if pos.qty > 0:
                long_left = True
                protected: bool | None = (
                    bool(pos.protected_at_broker) if owned is not None else None
                )  # not the engine's: unknown
                self.log("END_OF_DAY_NOT_FLAT", symbol=sym, qty=pos.qty, protected=protected)
                self.page(
                    "fire",
                    "gh:not-flat",
                    "Gap Hunter NOT FLAT at the close",
                    f"A long position of {sanitise.count(pos.qty)} share(s) is still open after the close; the "
                    "journal (END_OF_DAY_NOT_FLAT) names every one. One this engine owns keeps a stop at the "
                    "broker overnight and is sold at the next session. Check the broker.",
                    5,
                )
            elif pos.qty < 0:
                short_left = True
                self.log("END_OF_DAY_NOT_FLAT", symbol=sym, qty=pos.qty, short=True)
                self.page(
                    "fire",
                    "gh:short-at-close",
                    "Gap Hunter is SHORT at the close",
                    f"Short {sanitise.count(abs(pos.qty))} share(s). Nothing is bought back automatically; the "
                    "journal (END_OF_DAY_NOT_FLAT) names every one. Follow the not-flat runbook.",
                    5,
                )
        for p in [self.plan, *self.held, *self.made]:
            if p is not None:
                self.sync(p, view, now)
                self.close_out(p, view)
        if not long_left:
            self.page(
                "resolve",
                "gh:not-flat",
                "Gap Hunter: no long position after the close",
                "The account held no long position after the close.",
            )
        if not short_left:
            self.page(
                "resolve",
                "gh:short-at-close",
                "Gap Hunter: no short position after the close",
                "The account held no short position after the close.",
            )
        self.session_end()
        return not long_left and not short_left

    def session_end(self) -> None:
        self.log(
            "session_end",
            trial=self.trial,
            entries_off=self.off,
            **({"primary": self.primary is not None, "gap_done": self.gap_done} if self.gap else {}),
            **({"rotation": self.grot.summary()} if self.rotate and self.grot is not None else {}),
            entries=self.va.trades_by_day.get(self.day.isoformat(), 0),
            closed=self.closed_n,
            realised_R=round(self.realised, 4),
            day_stop=day_stopped(self.losers, self.realised),
            blocked=dict(sorted(self.counts.items())),
            virtual=asdict(self.va) if self.va_ok else None,
        )


def after_close_check(view: EngineView) -> Out:
    """A session that starts after the close (a restart once the host is back) arms nothing. The account is still
    read: a long position is journaled as END_OF_DAY_NOT_FLAT with whether a stop at the broker covers it, and paged,
    so a position the restart found is never silent overnight. Nothing is sent. `out.rows[-1]` says whether flat was
    verified through the `verified` key of the returned rows' last element."""
    out = Out()
    if not view.ok:
        out.rows.append(
            ("END_OF_DAY_NOT_FLAT", {"error": "could not read the account after the close", "late_start": True})
        )
        out.pages.append(
            Page(
                "fire",
                "gh:not-flat",
                "Gap Hunter could not verify flat after the close",
                "The session started after the close and could not read the account. Check it.",
                5,
            )
        )
        return out
    longs = [p for p in view.positions.values() if p.qty > 0]
    shorts = [p for p in view.positions.values() if p.qty < 0]
    for pos in longs:
        out.rows.append(
            (
                "END_OF_DAY_NOT_FLAT",
                {"symbol": pos.symbol, "qty": pos.qty, "protected": pos.protected_at_broker, "late_start": True},
            )
        )
    for pos in shorts:
        out.rows.append(
            ("END_OF_DAY_NOT_FLAT", {"symbol": pos.symbol, "qty": pos.qty, "short": True, "late_start": True})
        )
    if longs:
        out.pages.append(
            Page(
                "fire",
                "gh:not-flat",
                "Gap Hunter NOT FLAT at the close",
                f"The session started after the close and found {sanitise.count(len(longs))} long "
                "position(s); the journal (END_OF_DAY_NOT_FLAT) says whether a stop covers each. Check the broker.",
                5,
            )
        )
    if shorts:
        out.pages.append(
            Page(
                "fire",
                "gh:short-at-close",
                "Gap Hunter is SHORT at the close",
                f"The session started after the close and found {sanitise.count(len(shorts))} short "
                "position(s). Nothing is bought back automatically; the journal names every one.",
                5,
            )
        )
    return out


__all__ = [
    "Day",
    "DayConfig",
    "Obs",
    "Out",
    "Page",
    "after_close_check",
    "closed_only",
    "day_state",
    "day_stopped",
    "session_trial",
    "staged_of",
    "target_exit_limit",
]
