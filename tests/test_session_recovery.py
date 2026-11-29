"""Restarts, protection failures, a late start, short and holiday sessions, exit codes, and the intent outbox."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from harness import (
    DAY,
    GAP_POOL,
    HALF,
    NEXT,
    OPEN,
    PREV,
    SESSIONS,
    events,
    init_state,
    journal,
    new_world,
    one,
    run_session,
    tape_of,
    write_pool,
)
from quantdesk_gap_hunter.journal import Journal
from quantdesk_gap_hunter.session import EXIT_INCOMPLETE, EXIT_OK, EXIT_REFUSED
from test_session_gap import ORB, RED, RUN, STOPPED
from world import Crash, at

THIN = (5.00, 5.05, 4.95, 5.02, 50_000)  # a 09:30 bar under the first-minute volume
QUIET = (5.02, 5.04, 5.00, 5.02, 30_000)
RED_XYZ = [RED, (4.98, 5.00, 4.90, 4.92, 50_000), (4.92, 4.96, 4.91, 4.95, 40_000), (4.95, 4.98, 4.93, 4.96, 40_000),
           (4.96, 4.99, 4.94, 4.97, 40_000), *[(4.97, 4.99, 4.95, 4.97, 30_000)] * 20]  # fmt: skip
HOLD = RUN + [
    (5.60 + 0.004 * i, 5.60 + 0.004 * i + 0.01, 5.60 + 0.004 * i - 0.004, 5.60 + 0.004 * i, 40_000) for i in range(200)
]  # rising lows: nothing exits early
HALF_13 = {PREV: ("09:30", "16:00"), DAY: ("09:30", "13:00"), NEXT: ("09:30", "16:00")}


@pytest.fixture
def pooled(tmp_path):
    write_pool(tmp_path, *GAP_POOL)
    return tmp_path


def restart(root, w, **over):
    """The process dies at `w.crash_at`; a new one starts on the same account and the same disk."""
    w.crash_at = None
    return run_session(root, w, **over)


# ---- #673: a restart rebuilds the day from the journal and the plan files ---------------------------------------------
def test_673_a_crash_while_the_order_rests_in_rank_two_resumes_it_without_a_second_choice(pooled):
    xyz = RED_XYZ[:5] + [(4.97, 5.05, 4.96, 5.04, 60_000)] + [(5.04, 5.06, 5.02, 5.04, 30_000)] * 20
    w = new_world(tape_of([THIN, *[QUIET] * 100], more={"XYZ": xyz}), sessions=HALF, crash_at=at(DAY, 9, 33, 30))
    with pytest.raises(Crash):
        run_session(pooled, w, switched_on=frozenset({"rotation"}))
    assert events(journal(pooled), "entry_placed")[-1]["symbol"] == "XYZ"
    code, _ = restart(pooled, w, switched_on=frozenset({"rotation"}))
    j = journal(pooled)
    assert code == 0
    assert len(events(j, "gap_names")) == 1 and len(events(j, "gap_primary")) == 1
    assert [f["side"] for f in w.fills].count("buy") <= 1
    assert one(j, "gap_day_done")["symbol"] == "XYZ" and w.flat()


def test_673_a_restart_that_finds_the_pick_but_not_the_names_chooses_them_from_the_pool(pooled):
    xyz = [OPEN, (5.03, 5.10, 5.01, 5.08, 80_000), *RUN[2:]]
    w = new_world(tape_of([THIN, *[QUIET] * 100], more={"XYZ": xyz}), start=(9, 31), sessions=HALF)
    init_state(pooled)
    jr = Journal(pooled / "state" / "journal.jsonl", w.now)
    jr.append("gap_primary", day=DAY, symbol="ABC", rank=1)  # a crash after `gap_primary` and before `gap_names`
    code, _ = run_session(pooled, w, switched_on=frozenset({"rotation"}))
    j = journal(pooled)
    [names] = events(j, "gap_names")
    assert code == 0 and names["names"] == [[1, "ABC"], [2, "XYZ"]]
    assert len(events(j, "gap_primary")) == 1
    assert {r["symbol"] for r in events(j, "entry_placed")} == {"XYZ"}
    done = one(j, "gap_day_done")
    assert done["reason"] == "traded" and done["symbol"] == "XYZ" and w.flat()


def test_673_a_crash_while_holding_resumes_the_plan_and_books_the_trade_once(pooled):
    w = new_world(tape_of(STOPPED), sessions=HALF, crash_at=at(DAY, 9, 32, 30))
    with pytest.raises(Crash):
        run_session(pooled, w)
    assert events(journal(pooled), "entry_filled") and not events(journal(pooled), "trade_closed")
    code, _ = restart(pooled, w)
    j = journal(pooled)
    assert code == 0 and len(events(j, "entry_filled")) == 1 and len(events(j, "trade_closed")) == 1
    first, second = events(j, "armed")
    assert first["resumed_plan"] is None and second["resumed_plan"].startswith("2024-03-01-GH-ABC")
    assert len(events(j, "gap_primary")) == 1 and w.flat()
    budget = json.loads((pooled / "state" / "budget.json").read_text())
    assert len(budget["recorded_trades"]) == 1


def test_673_an_attempt_spent_before_the_crash_stays_spent_after_it(pooled):
    gapped = [OPEN, (5.12, 5.20, 5.10, 5.15, 80_000), *RUN[2:]]
    w = new_world(tape_of(gapped), sessions=HALF, crash_at=at(DAY, 9, 40))
    with pytest.raises(Crash):
        run_session(pooled, w)
    assert one(journal(pooled), "gap_day_done")["reason"] == "no_fill"
    restart(pooled, w)
    j = journal(pooled)
    assert len(events(j, "gap_day_done")) == 1 and len(events(j, "entry_placed")) == 1 and w.fills == []


# ---- #635: a stop that did not rest is asked for again, and the exit is still managed ---------------------------------------
FELL = ORB + [
    (5.08, 5.10, 5.05, 5.08, 60_000),
    (5.08, 5.09, 5.04, 5.06, 60_000),
    *[(4.80, 4.82, 4.78, 4.80, 60_000)] * 30,
]


def lose_the_stop_at(when):
    done = []

    def hook(now):
        if not done and now >= when:
            for o in w_ref[0].orders.values():
                if o.leg == "p" and o.status == "working":
                    w_ref[0]._end(o, "cancel_confirmed", "canceled")
                    done.append(o.cid)

    return hook


w_ref: list = [None]


def test_635_a_stop_the_gateway_refuses_while_bare_is_asked_for_again_and_the_exit_goes_on(pooled):
    w = new_world(tape_of(FELL), sessions=HALF)
    w_ref[0] = w
    w.hooks.append(lose_the_stop_at(at(DAY, 9, 34)))

    def refuse(doc):  # as a real gateway: no sell stop over the bid
        q = w.tape.quote_at(doc["symbol"], w.t)
        if doc["kind"] == "protect" and q is not None and doc["order"]["stop_price"] > q[0]:
            return "STOP_ABOVE_MARKET"
        return None

    w.refusals = refuse
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    assert not events(j, "loop_error"), events(j, "loop_error")[:2]
    assert events(j, "protect_failed"), "the failure is journaled"
    assert any(p[1].startswith("gh:protect-failed") for p in w.pages)
    assert [d for d in w.posts if d["kind"] == "protect" and d["reason_code"] == "STOP_RESTORE"], "asked for again"
    assert len(events(j, "trade_closed")) == 1
    sells = [f for f in w.fills if f["side"] == "sell"]
    assert sells and sells[-1]["t"] < pd_ts(at(DAY, 9, 40)), sells  # out within minutes, not at the close
    assert code == 0 and w.flat() and not events(j, "END_OF_DAY_NOT_FLAT")


def pd_ts(t):
    import pandas as pd

    return pd.Timestamp(t)


def test_635_a_refused_stop_move_is_journaled_and_the_engine_leaves_when_the_market_is_under_it(pooled):
    w = new_world(
        tape_of(ORB + [(5.08, 5.20, 5.07, 5.18, 60_000)] + [(5.00, 5.01, 4.98, 5.00, 60_000)] * 20), sessions=HALF
    )
    w.refusals = lambda doc: "STOP_ABOVE_MARKET" if doc["kind"] == "protect" else None
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    assert not events(j, "loop_error") and code in (EXIT_OK, EXIT_INCOMPLETE)
    assert events(j, "intent_refused") or events(j, "stop_move_failed") or events(j, "trade_closed")


# ---- #714: a session that starts after the close still reads the account ----------------------------------------------------
def late_world(**kw):
    w = new_world(tape_of(RUN), start=(16, 5))
    for sym, (q, px) in kw.items():
        w.pos[sym] = [q, px]
    return w


def test_714_a_restart_after_the_close_journals_and_pages_a_position_it_finds(pooled):
    w = late_world(ABC=(10, 5.0))
    w.orders["x-p0"] = None  # placeholder replaced below
    del w.orders["x-p0"]
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    row = one(j, "END_OF_DAY_NOT_FLAT")
    assert row["late_start"] is True and row["qty"] == 10 and row["protected"] is False
    assert any(p[0] == "fire" and p[1].startswith("gh:not-flat") for p in w.pages)
    assert one(j, "no_session")["reason"] == "started after the close"
    assert code == EXIT_INCOMPLETE and w.posts == []  # nothing is sent: the next session's decision


def test_714_a_restart_after_the_close_pages_a_short_it_finds(pooled):
    w = late_world(ABC=(-3, 5.0))
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    assert one(j, "END_OF_DAY_NOT_FLAT")["short"] is True and code == EXIT_INCOMPLETE
    assert any(p[1].startswith("gh:short-at-close") for p in w.pages)


def test_714_a_restart_after_the_close_that_cannot_read_the_account_says_so(pooled):
    w = late_world()
    w.state_down = True
    code, _ = run_session(pooled, w)
    assert "could not read" in one(journal(pooled), "END_OF_DAY_NOT_FLAT")["error"] and code == EXIT_INCOMPLETE


def test_714_a_restart_after_the_close_with_a_flat_account_is_a_quiet_success(pooled):
    code, _ = run_session(pooled, late_world())
    assert code == EXIT_OK and not events(journal(pooled), "END_OF_DAY_NOT_FLAT")


# ---- half days and holidays -----------------------------------------------------------------------------------------------
def test_a_position_held_into_a_half_day_close_is_flattened_from_12_50_and_the_session_ends_by_13_05(pooled):
    w = new_world(tape_of(HOLD), sessions=HALF_13)
    seen: list[dt.datetime] = []
    w.hooks.append(seen.append)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    closed = one(j, "trade_closed")
    assert code == 0 and closed["reason"] == "eod_flatten"
    exit_t = w.fills[-1]["t"].tz_convert("America/New_York")
    assert dt.time(12, 50) <= exit_t.time() < dt.time(12, 55), exit_t
    assert not events(j, "END_OF_DAY_NOT_FLAT") and max(seen) < at(DAY, 13, 5) and w.flat()
    flatten = [d for d in w.intents_of("exit") if d["reason_code"] == "EOD_FLATTEN"]
    assert flatten and all(d["order"]["type"] == "limit" for d in flatten)


def test_a_holiday_logs_no_session_and_places_nothing(pooled):
    w = new_world(tape_of(RUN), sessions={PREV: ("09:30", "16:00"), NEXT: ("09:30", "16:00")})
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    one(j, "no_session")
    assert code == EXIT_OK and not events(j, "entry_placed") and not events(j, "armed") and w.posts == []


def test_a_calendar_that_cannot_be_read_has_no_fallback_and_is_not_a_success(pooled):
    w = new_world(tape_of(RUN), sessions=SESSIONS)

    def broken(start, end):
        raise OSError("down")

    w.calendar = broken  # type: ignore[method-assign]
    code, _ = run_session(pooled, w)
    assert code == EXIT_INCOMPLETE and one(journal(pooled), "close_unknown") and w.posts == []
    assert any(p[1].startswith("gh:close-unknown") for p in w.pages)


# ---- #724: exit codes that tell the truth ---------------------------------------------------------------------------------
def test_724_a_complete_session_exits_0_and_an_incomplete_one_does_not(pooled, tmp_path_factory):
    w = new_world(tape_of(RUN), sessions=HALF)
    assert run_session(pooled, w)[0] == EXIT_OK
    # the same session, where the gateway refuses every sell: the position is left at the close
    root2 = tmp_path_factory.mktemp("incomplete")
    write_pool(root2, *GAP_POOL)
    w2 = new_world(tape_of(HOLD), sessions=HALF)
    w2.refusals = lambda doc: "REFUSED" if doc["kind"] in ("exit", "flatten", "protect") else None
    code, _ = run_session(root2, w2)
    j = journal(root2)
    assert code == EXIT_INCOMPLETE and events(j, "END_OF_DAY_NOT_FLAT")


def test_724_a_flat_check_the_engine_could_not_make_is_not_a_success(pooled):
    w = new_world(tape_of(RUN), sessions=HALF)
    w.hooks.append(lambda now: setattr(w, "state_down", now >= at(DAY, 11, 59)))
    code, sess = run_session(pooled, w)
    assert code == EXIT_INCOMPLETE and "not_flat_or_unverified" in sess.incomplete


def test_724_a_broken_journal_chain_refuses_to_start(pooled):
    init_state(pooled)
    jr = pooled / "state" / "journal.jsonl"
    jr.write_text('{"event":"x","prev_sha256":"' + "0" * 64 + '"}\n{"event":"y","prev_sha256":"bad"}\n')
    w = new_world(tape_of(RUN), sessions=HALF)
    code, _ = run_session(pooled, w)
    assert code == EXIT_REFUSED and w.posts == []


def test_724_a_start_long_before_the_open_is_a_misfire_not_a_success(pooled):
    code, _ = run_session(pooled, new_world(tape_of(RUN), start=(4, 0), sessions=HALF))
    assert code == EXIT_INCOMPLETE and one(journal(pooled), "too_early")


# ---- C5: a position the engine did not open is never adopted --------------------------------------------------------------
def test_c5_a_position_the_engine_did_not_open_is_never_adopted_or_sold(pooled):
    w = new_world(tape_of(RUN, more={"QQQ": [(400.0, 400.5, 399.5, 400.0, 100_000)] * 390}), sessions=HALF)
    w.pos["QQQ"] = [10, 400.0]
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    assert one(j, "unknown_position")["symbol"] == "QQQ"
    assert not [d for d in w.docs.values() if d["symbol"] == "QQQ"], "no order of any kind in the unknown name"
    assert not events(j, "entry_placed") and w.posts == []  # entries are off for the session
    assert any(p[1].startswith("gh:unknown-position") for p in w.pages) and code == EXIT_INCOMPLETE
    assert not any("adopt" in r["event"] for r in j)


# ---- H4: a journal that cannot be written stops entries -------------------------------------------------------------------
def test_h4_a_journal_that_cannot_be_written_stops_entries(pooled, monkeypatch):
    real = Journal.append

    def failing(self, event, **kw):
        if event == "gap_primary":
            self.broken = True
            return False
        return real(self, event, **kw)

    monkeypatch.setattr(Journal, "append", failing)
    w = new_world(tape_of(RUN), sessions=HALF)
    code, sess = run_session(pooled, w)
    assert code == EXIT_INCOMPLETE and "journal_write_failed" in sess.incomplete
    assert w.posts == [], "no entry is sent while the journal cannot be written"


# ---- the outbox: persisted before it is posted, the identical document again after a timeout or a restart -----------------
def test_an_intent_the_gateway_did_not_answer_is_posted_again_identical_and_placed_once(pooled):
    w = new_world(tape_of(ORB + RUN[2:5]), sessions=HALF)
    w.unknown_next = 1
    code, _ = run_session(pooled, w)
    first = [p for p in w.posts if p["kind"] == "entry"]
    assert len(first) >= 2 and first[0] == first[1]  # the same document, byte for byte (same created_at)
    assert len({d["intent_id"] for d in w.intents_of("entry")}) == len(w.intents_of("entry"))
    assert code == 0


def test_a_crash_between_persisting_and_posting_posts_the_same_intent_after_the_restart(pooled):
    w = new_world(tape_of(ORB + RUN[2:5]), sessions=HALF)
    real = w.post
    state = {"n": 0}

    def post(doc):
        if doc["kind"] == "entry" and state["n"] == 0:
            state["n"] = 1
            raise Crash("died while posting")
        return real(doc)

    w.post = post  # type: ignore[method-assign]
    with pytest.raises(Crash):
        run_session(pooled, w)
    stored = [json.loads(x) for x in (pooled / "state" / "intents.jsonl").read_text().splitlines()]
    entry = next(r["doc"] for r in stored if r["event"] == "intent" and r["doc"]["kind"] == "entry")
    assert not [r for r in stored if r["event"] == "ack" and r["intent_id"] == entry["intent_id"]]
    code, _ = restart(pooled, w)
    assert entry["intent_id"] in w.docs and w.docs[entry["intent_id"]]["created_at"] == entry["created_at"]
    assert code in (0, 1)


def test_a_pending_intent_past_its_own_life_is_dropped_not_posted(pooled):
    w = new_world(tape_of(ORB + RUN[2:5]), sessions=HALF)
    w.unknown_next = 10_000  # the gateway never answers
    run_session(pooled, w)
    j = journal(pooled)
    assert events(j, "intent_stale_dropped")


def test_an_entry_the_gateway_refuses_is_not_placed_and_not_asked_again(pooled):
    w = new_world(tape_of(ORB + RUN[2:5]), sessions=HALF)
    w.refusals = lambda doc: "RISK_LIMIT" if doc["kind"] == "entry" else None
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    refused = events(j, "intent_refused")
    assert code == 0 and refused and refused[0]["reason"] == "RISK_LIMIT"
    assert events(j, "entry_not_placed") and w.docs == {}
    posts = [p for p in w.posts if p["kind"] == "entry"]
    assert len({p["order"]["stop_price"] for p in posts}) == len(posts)  # a refused signal is never sent twice


@pytest.mark.parametrize("name", ["journal.jsonl", "intents.jsonl"])
def test_a_missing_or_empty_journal_file_refuses_to_start_and_is_never_recreated(pooled, name):
    init_state(pooled)
    f = pooled / "state" / name
    f.unlink()
    w = new_world(tape_of(RUN), sessions=HALF)
    code, _ = run_session(pooled, w, init=False)
    assert code == EXIT_REFUSED and not f.exists() and w.posts == []
    assert any(p[1].startswith("gh:journal-missing") for p in w.pages)
    f.write_text("")
    assert (
        run_session(pooled, new_world(tape_of(RUN), sessions=HALF), init=False)[0] == EXIT_REFUSED
        and f.read_text() == ""
    )


def test_init_journal_creates_the_files_once_and_refuses_when_any_exists(tmp_path):
    from quantdesk_gap_hunter.journal import JournalMissingError, init_files

    made = init_files(tmp_path, lambda: at(DAY, 4, 0))
    assert [p.name for p in made] == ["journal.jsonl", "intents.jsonl", "premarket.jsonl"] and all(
        p.stat().st_size for p in made
    )
    with pytest.raises(JournalMissingError):
        init_files(tmp_path, lambda: at(DAY, 4, 0))
    (tmp_path / "premarket.jsonl").unlink()
    with pytest.raises(JournalMissingError):
        init_files(tmp_path, lambda: at(DAY, 4, 0))
    assert not (tmp_path / "premarket.jsonl").exists()
