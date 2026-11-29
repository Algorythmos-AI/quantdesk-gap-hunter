"""The session loop: the engine's contact with the world around the pure step in `decision.py`.

Each poll it reads the gateway's view, the closed bars and the quotes, hands them to `Day.poll`, and carries out what
comes back: journal rows, pages, plan files, and intents (persisted, then posted; the same document again after a
timeout). It places no order itself and holds no key.

Exit status tells the truth (#724): 0 only when the session ended complete, with the account verified flat and
nothing left unwritten or unsent; 1 when it ended incomplete (not flat, not verified, a journal row or an intent
lost, a poll still failing); 2 when it refused to start. A day that is not a session is a success.
"""

from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from quantdesk_core import ledger, sanitise
from quantdesk_core.clock import ET, Calendar, CalendarError, et
from quantdesk_core.errors import FailClosedError
from quantdesk_core.ids import IdError, verify_intent_id

from quantdesk_gap_hunter import execution_stops, intents, stop_rule
from quantdesk_gap_hunter import setups_live as sl
from quantdesk_gap_hunter.account import StateError, VirtualAccount
from quantdesk_gap_hunter.config import Settings
from quantdesk_gap_hunter.decision import (
    Day,
    DayConfig,
    Obs,
    Out,
    Page,
    Quote,
    after_close_check,
    closed_only,
    day_stopped,
    session_trial,
)
from quantdesk_gap_hunter.journal import Journal, JournalMissingError, require_files
from quantdesk_gap_hunter.plan import PlanStore
from quantdesk_gap_hunter.ports import Clock, IntentSink, MarketData, Pager, StateSource
from quantdesk_gap_hunter.selection import Pool

EXIT_OK, EXIT_INCOMPLETE, EXIT_REFUSED = 0, 1, 2
ARM_LEAD = dt.timedelta(hours=3, minutes=15)
DATA_DEADLINE_S = 15.0
CLOCK_MAX_RTT_S = 1.0
RUNNER_VERSION = "1"
HEARTBEAT_S = 5.0
_pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="gh-data")


def with_deadline[T](fn: Callable[..., T], *args: Any, deadline_s: float = DATA_DEADLINE_S) -> T:
    """Run a data call with a hard deadline. On timeout the caller gets TimeoutError; the loop carries on."""
    return _pool.submit(fn, *args).result(timeout=deadline_s)


def measure_skew(
    reference: Callable[[], dt.datetime], clock: Callable[[], dt.datetime], samples: int = 3
) -> float | None:
    """Seconds the local clock is ahead of the reference clock (negative: behind). Each reading is bracketed by two
    local reads and taken at their midpoint; readings with a round trip over 1 s are discarded; the smallest wins.
    None when no usable reading was possible."""
    best: float | None = None
    for _ in range(samples):
        t0 = clock()
        try:
            ref = reference()
        except (FailClosedError, OSError, ValueError, TimeoutError):  # an unreadable clock is "unknown"
            continue
        t1 = clock()
        if (t1 - t0).total_seconds() > CLOCK_MAX_RTT_S:
            continue
        skew = ((t0 + (t1 - t0) / 2) - ref).total_seconds()
        if best is None or abs(skew) < abs(best):
            best = skew
    return best


@dataclass
class Ports:
    market: MarketData
    sink: IntentSink
    state: StateSource
    pager: Pager
    clock: Clock


class Paths:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.journal = root / "journal.jsonl"
        self.outbox = root / "intents.jsonl"
        self.plans = root / "plans"
        self.budget = root / "budget.json"

    def pool(self, day: dt.date) -> Path:
        return self.root / "pool" / f"{day}.json"


class Session:
    def __init__(self, settings: Settings, ports: Ports, day: dt.date | None = None) -> None:
        self.s, self.p = settings, ports
        self.day = day or ports.clock.now().astimezone(ET).date()
        self.paths = Paths(settings.state_dir)
        self.journal = Journal(self.paths.journal, ports.clock.now)
        self.outbox = intents.Outbox(self.paths.outbox)
        self.store = PlanStore(self.paths.plans)
        self.bars: dict[str, pd.DataFrame] = {}
        self.read_minute: pd.Timestamp | None = None
        self.va: VirtualAccount = VirtualAccount()
        self.va_ok = True
        self.incomplete: list[str] = []
        self.day_obj: Day | None = None

    # ---- carrying out what a poll decided ------------------------------------------------------------------------------
    def _page(self, pg: Page) -> None:
        try:
            if pg.op == "resolve":
                self.p.pager.resolve(pg.key, pg.title, pg.message)
            else:
                key = f"{pg.key}:{self.day.isoformat()}" if pg.op == "once" else pg.key
                self.p.pager.fire(key, pg.title, pg.message, pg.priority)
        except Exception:  # noqa: BLE001 - a page must never stop the loop; the journal row is the record
            self.journal.append("page_failed", key=pg.key)

    def _post(self, doc: Mapping[str, Any], day: Day) -> None:
        now = self.p.clock.now()
        is_entry = doc["kind"] == "entry"
        try:
            verify_intent_id(doc, session_date=self.day)  # what is posted is what the id says it is, for today
        except IdError:
            self.journal.append("intent_not_sent", intent_id=doc.get("intent_id"), why="id_does_not_verify")
            return
        try:
            self.outbox.record(doc)
        except ledger.LedgerWriteError:
            self.journal.broken = True
            day.journal_broken = True
            self.incomplete.append("outbox_write_failed")
            if is_entry:  # an entry that could not be recorded is not sent: it could not be found again
                self.journal.append("intent_not_sent", intent_id=doc["intent_id"], why="outbox_write_failed")
                return
        ack = self.p.sink.post(doc)
        if ack.settled:
            try:
                self.outbox.settle(str(doc["intent_id"]), ack, now)
            except ledger.LedgerWriteError:
                self.incomplete.append("outbox_write_failed")
        if ack.outcome == intents.REFUSED:
            self.journal.append("intent_refused", intent_id=doc["intent_id"], kind=doc["kind"], reason=ack.reason)
        day.acked(doc, ack, now)

    def _repost_pending(self, day: Day) -> None:
        """Documents the gateway has not answered for: posted again, identical, while their own life lasts."""
        now = self.p.clock.now()
        try:
            pending = self.outbox.pending()
        except (ledger.LedgerChainError, OSError):
            self.incomplete.append("outbox_unreadable")
            return
        for doc in pending:
            if not intents.still_valid(doc, now):
                self.journal.append("intent_stale_dropped", intent_id=doc["intent_id"], kind=doc["kind"])
                try:
                    self.outbox.settle(str(doc["intent_id"]), intents.Ack(intents.REFUSED, "STALE"), now)
                except ledger.LedgerWriteError:
                    self.incomplete.append("outbox_write_failed")
                continue
            ack = self.p.sink.post(doc)
            if ack.settled:
                try:
                    self.outbox.settle(str(doc["intent_id"]), ack, now)
                except ledger.LedgerWriteError:
                    self.incomplete.append("outbox_write_failed")
                day.acked(doc, ack, now)

    def flush(self, day: Day, out: Out | None = None) -> None:
        """Write what the step produced: rows, then plans and the book, then pages, then intents."""
        out = out if out is not None else day.drain()
        guard = 0
        while guard < 4:
            guard += 1
            for event, kw in out.rows:
                if not self.journal.append(event, **kw):
                    day.journal_broken = True
                    self.incomplete.append("journal_write_failed")
            for p in out.saves.values():
                if not self.store.save(p):
                    day.store_broken = True
            if self.store.broken:
                day.store_broken = True
            if out.account_dirty and self.va_ok:
                try:
                    self.va.save(self.paths.budget)
                    day.account_unsaved = False
                except OSError:
                    day.account_unsaved = True
            for pg in out.pages:
                self._page(pg)
            for doc in out.docs:
                self._post(doc, day)
            out = day.drain()  # an answer may have produced more rows
            if not (out.rows or out.docs or out.pages or out.saves or out.account_dirty):
                return

    # ---- reading the world ---------------------------------------------------------------------------------------------
    def _refresh(self, syms: list[str], now: dt.datetime, open_dt: dt.datetime) -> bool:
        settle = self.s.settle_s
        minute = (pd.Timestamp(now) - pd.Timedelta(seconds=settle)).floor("min")
        todo = syms if self.read_minute != minute else [x for x in syms if x not in self.bars]
        try:
            if todo:
                first = [x for x in todo if x not in self.bars]
                if first:
                    got = with_deadline(self.p.market.minute_bars, first, open_dt, now)
                    for sym in first:
                        if sym in got:
                            self.bars[sym] = closed_only(got[sym], now, open_dt, settle)
                known = [x for x in todo if x in self.bars and x not in first]
                if known:
                    since = min(
                        (self.bars[x].t.iloc[-1] for x in known if len(self.bars[x])), default=pd.Timestamp(open_dt)
                    )
                    got = with_deadline(self.p.market.minute_bars, known, since.to_pydatetime(), now)
                    for sym in known:
                        if sym in got:
                            merged = pd.concat([self.bars[sym], got[sym]], ignore_index=True)
                            merged = merged.drop_duplicates("t", keep="last").sort_values("t")
                            self.bars[sym] = closed_only(merged, now, open_dt, settle)
            self.read_minute = minute
            return True
        except (FailClosedError, OSError, ValueError, TimeoutError, cf.TimeoutError) as e:
            self.journal.append("data_timeout", what="bars", error=e.__class__.__name__)
            return False

    def _quotes(self, syms: list[str]) -> dict[str, Quote | None]:
        out: dict[str, Quote | None] = {}
        for sym in syms:
            try:
                out[sym] = with_deadline(self.p.market.quote, sym)
            except (FailClosedError, OSError, ValueError, TimeoutError, cf.TimeoutError):
                continue  # absent: the read failed (None would mean "no quote")
        return out

    def _entries_off_file(self) -> bool:
        """Is the owner's local entries-off file there? An unreadable path counts as there (fail closed)."""
        try:
            return self.s.entries_off_file.exists()
        except OSError:
            return True

    # ---- a session ----------------------------------------------------------------------------------------------------------
    def run(self) -> int:
        """The session, with a heartbeat to the gateway every 5 s from its own thread (30 s of silence is kill 1)."""
        hb = getattr(self.p.sink, "heartbeat", None)
        stop = threading.Event()
        thread = None
        if callable(hb):
            thread = threading.Thread(target=self._beat, args=(hb, stop), name="gh-heartbeat", daemon=True)
            thread.start()
        try:
            return self._run()
        finally:
            stop.set()
            if thread is not None:
                thread.join(timeout=5)

    @staticmethod
    def _beat(hb: Callable[[], bool], stop: threading.Event) -> None:
        while not stop.wait(HEARTBEAT_S):
            hb()

    def _run(self) -> int:
        s, p = self.s, self.p
        try:
            require_files(self.s.state_dir, ("journal.jsonl", "intents.jsonl"))
        except JournalMissingError as e:
            name = sanitise.word(str(e), ("journal.jsonl", "intents.jsonl"), "a file")
            self._page(
                Page(
                    "once",
                    "gh:journal-missing",
                    "Gap Hunter refused to start: journal_missing",
                    f"A journal file is missing or empty ({name}). Nothing was sent. "
                    "Run init-journal only on a first start; otherwise restore the file.",
                    5,
                )
            )
            return EXIT_REFUSED
        if bad := self.journal.chain_problems():
            self._page(
                Page(
                    "once",
                    "gh:journal-chain",
                    "Gap Hunter refused to start: journal",
                    f"The journal chain check found {len(bad)} problem(s). Nothing was sent. See the runbook.",
                    5,
                )
            )
            return EXIT_REFUSED
        off: list[str] = []

        def refuse(reason: str) -> None:
            off.append(reason)
            self.journal.append("refuse_to_arm", reason=reason, exits_only=True)

        if not s.record_accepted:
            refuse("the decision record is not set (config decision_record)")
        trial, why_not = session_trial(s.switched_on)
        if why_not:
            refuse(why_not)
        if trial == sl.TRIAL:
            refuse("the reversal rule needs a universe feed this deployment does not have")
        try:
            cal = Calendar(
                p.market.calendar(self.day - dt.timedelta(days=40), self.day + dt.timedelta(days=10)),
                self.day - dt.timedelta(days=40),
                self.day + dt.timedelta(days=10),
            )
            sess = cal.session_for(self.day)
            if sess is None:
                self.journal.append("no_session", day=self.day)
                return EXIT_OK
            nxt = next(
                d for d in (self.day + dt.timedelta(days=k) for k in range(1, 10)) if cal.session_for(d) is not None
            )
        except (CalendarError, FailClosedError, OSError, ValueError, StopIteration, TimeoutError) as e:
            self.journal.append("close_unknown", day=self.day, error=e.__class__.__name__)
            self._page(
                Page(
                    "once",
                    "gh:close-unknown",
                    "Gap Hunter: session close unknown",
                    "The market calendar could not be read or does not cover today, and there is no fallback. "
                    "Stops at the broker stay in place, but this engine runs no session. Check the account.",
                    5,
                )
            )
            return EXIT_INCOMPLETE
        open_dt, close_dt = sess.open, sess.close
        now = p.clock.now()
        if now >= close_dt:
            self.journal.append("no_session", day=self.day, reason="started after the close")
            out = after_close_check(p.state.read(now))
            self.flush_plain(out)
            left = any(r[0] == "END_OF_DAY_NOT_FLAT" for r in out.rows)
            return EXIT_INCOMPLETE if left else EXIT_OK
        if now < open_dt - ARM_LEAD:
            self.journal.append("too_early", day=self.day)
            return EXIT_INCOMPLETE
        # ---- the book, the rules, the pool, the plans ----
        try:
            self.va = VirtualAccount.load(self.paths.budget, start_equity=s.budget_usd)
        except StateError as e:
            refuse(str(e))
            self.va, self.va_ok = VirtualAccount(), False
        try:
            rows = self.journal.rows()
        except ledger.LedgerChainError:
            return EXIT_REFUSED
        try:
            rule = stop_rule.load(s.risk, s.decision_record)
        except (ValueError, KeyError, TypeError) as e:
            rule = None
            refuse(f"stop rule unreadable ({e.__class__.__name__}): risk.stop_rule")
        try:
            xrules = execution_stops.load(s.risk, s.decision_record)
        except (ValueError, KeyError, TypeError) as e:
            xrules = None
            refuse(f"execution stops unreadable ({e.__class__.__name__}): risk.execution_stops")
        pool = self._pool(refuse)
        view = p.state.read(now)
        if not view.ok:
            refuse("the gateway's state could not be read")
        plans = self.store.load_all()
        if self.store.unreadable:
            for f in self.store.unreadable:
                self.journal.append("plan_unreadable", file=f)
            refuse("a plan file could not be read")
        cfg = DayConfig(
            s.engine,
            s.account_ref,
            self.day,
            open_dt,
            close_dt,
            nxt,
            trial,
            s.limits,
            s.poll_s,
            s.settle_s,
            s.skew_max_s,
            s.collar_pct,
            s.collar_min_usd,
            pool,
        )
        day = Day(
            cfg,
            va=self.va,
            va_ok=self.va_ok,
            rule=rule,
            xrules=xrules,
            rows=rows,
            plans=plans,
            view=view,
            off=off,
            record_accepted=s.record_accepted,
        )
        self.day_obj = day
        self.va.roll(self.day)
        for pl in plans:
            day.book(pl, dt.date.fromisoformat(pl.date), view)
        day.arm_checks()
        self.flush(day)
        self.journal.append(
            "armed",
            day=self.day,
            trial=trial,
            entries_off=day.off,
            flatten=day.flatten_dt,
            resumed_plan=day.plan.trade_id if day.plan else None,
            held=[h.trade_id for h in day.held],
            day_stop=day_stopped(day.losers, day.realised),
            virtual=asdict(self.va) if self.va_ok else None,
            stock_feed="sip",
            pages=True,
            record_accepted=s.record_accepted,
            version=RUNNER_VERSION,
            skew_s=measure_skew(p.market.reference_time, p.clock.now),
        )
        if day.off:
            self._page(
                Page(
                    "once",
                    "gh:entries-off",
                    "Gap Hunter armed with new entries off",
                    f"Armed with new entries off for {len(day.off)} reason(s). Exits are still managed. "
                    "The journal (refuse_to_arm) names each reason.",
                    4,
                )
            )
        # ---- the loop ----
        while True:
            now = p.clock.now()
            if now < open_dt:
                p.clock.sleep(min(60.0, (open_dt - now).total_seconds()))
                continue
            if now >= close_dt:
                break
            try:
                self._poll(day, now, open_dt)
            except (
                FailClosedError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                IdError,
            ) as e:  # never crash holding risk
                self.journal.append("loop_error", error=repr(e)[:300])
                self.incomplete.append("loop_error")
            p.clock.sleep(s.poll_s)
        # ---- after the close ----
        end_view = p.state.read(p.clock.now(), day.tracked_intents())
        verified = day.end_of_session(end_view, p.clock.now())
        self.flush(day)
        if day.loop_errs:
            self.incomplete.append("poll_failing")
        self._repost_pending(day)
        self.flush(day)
        unsent = self._unsent()
        if unsent:
            self.incomplete.append("intents_unsent")
        if not verified:
            self.incomplete.append("not_flat_or_unverified")
        if day.journal_broken or self.journal.broken:
            self.incomplete.append("journal_write_failed")
        return EXIT_INCOMPLETE if self.incomplete else EXIT_OK

    def _unsent(self) -> int:
        try:
            return len(self.outbox.pending())
        except (ledger.LedgerChainError, OSError):
            return 1

    def flush_plain(self, out: Out) -> None:
        for event, kw in out.rows:
            self.journal.append(event, **kw)
        for pg in out.pages:
            self._page(pg)

    def _poll(self, day: Day, now: dt.datetime, open_dt: dt.datetime) -> None:
        p = self.p
        hb = getattr(p.sink, "heartbeat", None)
        if callable(hb):
            hb()
        view = p.state.read(now, day.tracked_intents())
        self._repost_pending(day)
        syms = day.bar_symbols()
        bars_ok = self._refresh(syms, now, open_dt) if syms else True
        quotes = self._quotes(day.quote_symbols())
        skew = measure_skew(p.market.reference_time, p.clock.now)
        obs = Obs(
            now,
            view,
            quotes,
            {s_: self.bars[s_] for s_ in syms if s_ in self.bars},
            bars_ok,
            self._entries_off_file(),
            skew,
        )
        self.flush(day, day.poll(obs))

    def _pool(self, refuse: Callable[[str], None]) -> Pool:
        f = self.paths.pool(self.day)
        if not f.exists():
            return Pool(None)
        try:
            return Pool.from_plan(json.loads(f.read_text()))
        except (OSError, ValueError, TypeError):
            refuse("the morning pool could not be read")
            return Pool(None)


def run(settings: Settings, ports: Ports, day: dt.date | None = None) -> int:
    return Session(settings, ports, day).run()


__all__ = ["EXIT_INCOMPLETE", "EXIT_OK", "EXIT_REFUSED", "Paths", "PlanStore", "Ports", "Session", "et", "run"]
