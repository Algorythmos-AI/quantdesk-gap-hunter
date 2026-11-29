"""The engine's whole session on constructed days: its loop, selection, gates, entry rule and exit, against a
gateway that fills intents from the bars by the batch engine's rules."""

from __future__ import annotations

import pytest

from gap_days import pool_row
from harness import DAY, GAP_POOL, HALF, OPEN, events, journal, new_world, one, run_session, tape_of, write_pool

# the 09:31 bar breaks the 09:30 high (the one-minute leg of e2): trigger 5.06, stop 4.94, fill 5.07, first target 5.33
ORB = [OPEN, (5.03, 5.10, 5.01, 5.08, 80_000)]
RUN = ORB + [
    (5.08, 5.20, 5.07, 5.18, 60_000),
    (5.18, 5.30, 5.17, 5.28, 60_000),
    (5.28, 5.40, 5.27, 5.38, 60_000),
    (5.38, 5.50, 5.37, 5.48, 60_000),
    (5.48, 5.60, 5.47, 5.58, 60_000),
    (5.58, 5.62, 5.55, 5.60, 60_000),
    (5.60, 5.64, 5.56, 5.60, 60_000),
    (5.60, 5.62, 5.55, 5.58, 60_000),
]
TRAILED = RUN + [(5.58, 5.59, 5.30, 5.32, 60_000)]  # 09:40 falls through the 09:35-09:40 low
STOPPED = ORB + [(5.08, 5.09, 4.90, 4.92, 60_000)]
NO_ENTRY = [OPEN] + [(5.02, 5.04, 5.00, 5.02, 30_000)] * 100  # nothing reaches a trigger all morning


@pytest.fixture
def pooled(tmp_path):
    write_pool(tmp_path, *GAP_POOL)
    return tmp_path


def test_a_day_that_takes_the_first_target_then_leaves_on_the_runner_exit(pooled):
    w = new_world(tape_of(TRAILED), sessions=HALF)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    assert code == 0 and w.flat()
    placed = events(j, "entry_placed")[0]
    assert (placed["trigger"], placed["limit"], placed["stop"], placed["code"]) == (5.06, 5.07, 4.94, "e2")
    assert one(j, "gap_primary")["symbol"] == "ABC" and one(j, "gap_day_done")["reason"] == "traded"
    entry = w.intents_of("entry")[0]
    assert entry["order"]["type"] == "stop_limit" and entry["protection"]["stop_price"] == 4.94
    assert entry["qty"] == 46 and entry["risk"]["max_loss_usd"] == pytest.approx(46 * 0.13)
    part = one(j, "partial_filled")
    assert part["qty"] == 23 and part["limit"] == 5.33
    moves = events(j, "stop_moved")
    assert moves[0]["stop"] == 5.07 and moves[0]["why"] == "breakeven"
    closed = one(j, "trade_closed")
    assert closed["code"] == "e2" and closed["partial_qty"] == 23 and closed["stop"] == 4.94
    assert (
        closed["R"] == pytest.approx((closed["exit"] - closed["entry"]) / (closed["entry"] - 4.94))
        and closed["R"] > 1.5
    )


EMA_EXIT = (
    RUN
    + [(5.58, 5.59, 5.44, 5.45, 60_000)]
    + [(5.45, 5.46, 5.40, 5.41, 60_000)] * 4
    + [(5.41, 5.50, 5.40, 5.48, 60_000)] * 3
)  # 09:40-09:45 closes under EMA9, over the stop
STALLED = ORB + [(5.08, 5.10, 5.05, 5.08, 60_000)] * 6
GAPPED = [OPEN, (5.12, 5.20, 5.10, 5.15, 80_000)]  # 09:31 opens over the collar: reached, no fill
RED = (5.00, 5.05, 4.95, 4.98, 150_000)  # a 09:30 bar that closes under its open
TURN = [RED, (4.98, 5.00, 4.85, 4.90, 50_000), (4.90, 4.95, 4.84, 4.94, 50_000), (4.94, 5.08, 4.93, 5.06, 60_000)] + [
    (5.06, 5.08, 5.03, 5.05, 30_000)
] * 8


def test_the_ema_exit_is_a_collared_limit_and_names_its_reason(pooled):
    w = new_world(tape_of(EMA_EXIT), sessions=HALF)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    closed = one(j, "trade_closed")
    assert code == 0 and closed["reason"] == "runner_5m_close_below_ema9" and closed["partial_qty"] == 23
    exits = [d for d in w.intents_of("exit") if d["reason_code"] == "RUNNER_5M_CLOSE_BELOW_EMA9"]
    assert exits and all(d["order"]["type"] == "limit" and d["order"]["limit_price"] < 5.6 for d in exits)
    assert all(
        d["order"]["ttl_s"] == 30 and d["protection"] is None for d in exits
    )  # collared_exit: never a market order
    assert not [d for d in w.docs.values() if d["order"]["type"] == "market"]


def test_a_stop_out_is_booked_at_the_stop_less_slippage(pooled):
    w = new_world(tape_of(STOPPED), sessions=HALF)
    code, _ = run_session(pooled, w)
    closed = one(journal(pooled), "trade_closed")
    assert code == 0 and closed["reason"] == "stop" and -1.2 < closed["R"] < -1.0 and closed["partial_qty"] == 0
    assert closed["stop_fill"] == pytest.approx(4.93) and closed["stop_price"] == 4.94  # the stop order's own fill


def test_a_stagnation_exit_leaves_at_the_close_of_the_09_35_bar(pooled):
    w = new_world(tape_of(STALLED), sessions=HALF)
    code, _ = run_session(pooled, w)
    closed = one(journal(pooled), "trade_closed")
    assert code == 0 and closed["reason"] == "time_stop_5m" and abs(closed["R"]) < 0.3
    sells = [f for f in w.fills if f["side"] == "sell"]
    t = sells[-1]["t"].tz_convert("America/New_York")
    assert (t.hour, t.minute) == (9, 36)


def test_no_valid_entry_all_morning_is_no_trade_and_no_other_name(pooled):
    xyz = [OPEN, (5.03, 5.10, 5.01, 5.08, 80_000), *RUN[2:]]  # rank 2 breaks out; it is not the primary
    w = new_world(tape_of(NO_ENTRY, more={"XYZ": xyz}), sessions=HALF)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    assert code == 0 and not events(j, "entry_filled") and not events(j, "trade_closed")
    assert one(j, "gap_day_done")["reason"] == "no_signal"
    assert {d["symbol"] for d in w.docs.values()} <= {"ABC"} and w.flat()


def test_an_order_reached_without_a_fill_spends_the_day(pooled):
    w = new_world(tape_of(GAPPED + RUN[2:]), sessions=HALF)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    done = one(j, "gap_day_done")
    assert code == 0 and done["reason"] == "no_fill" and done["code"] == "e2"
    assert len(events(j, "entry_placed")) == 1 and not events(j, "entry_filled") and w.fills == []


def test_the_red_to_green_entry_is_repriced_each_minute_and_counts_each_order(pooled):
    w = new_world(tape_of(TURN), sessions=HALF)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    placed = events(j, "entry_placed")
    assert code == 0
    assert [(p["code"], p["trigger"], p["stop"]) for p in placed] == [
        ("e2", 5.06, 4.94),
        ("e4", 5.01, 4.84),
        ("e4", 5.01, 4.83),
    ]
    assert [p["attempt"] for p in placed] == [1, 2, 3]
    entries = w.intents_of("entry")
    assert (
        len(entries) == len({d["intent_id"] for d in entries}) == 3
    )  # each its own intent: no replacement is a duplicate
    assert [r["why"] for r in events(j, "entry_cancelled")][:2] == ["expired", "expired"]
    one(j, "trade_closed")


def test_an_unchanged_order_is_carried_on_by_short_lived_intents_and_counts_once(pooled):
    level = [OPEN, *[(5.02, 5.04, 5.00, 5.02, 30_000)] * 3, (5.03, 5.20, 5.02, 5.18, 400_000)]
    write_pool(pooled, pool_row("ABC", pm_high=5.10), pool_row("XYZ", rvol_pm=3.0))
    w = new_world(tape_of(level + [(5.18, 5.30, 5.17, 5.28, 60_000)] * 3), sessions=HALF)
    run_session(pooled, w)
    j = journal(pooled)
    e1 = [p for p in events(j, "entry_placed") if p["code"] == "e1"]
    assert len(e1) == 1  # one order, journaled once
    carried = [d for d in w.intents_of("entry") if d["order"]["stop_price"] == 5.11]
    assert len(carried) >= 3 and all(d["order"]["ttl_s"] <= 60 for d in carried)  # alive for a minute at a time
    assert len({d["order"]["stop_price"] for d in carried}) == 1


def test_an_entry_intent_is_a_limit_or_stop_limit_with_its_stop_attached_and_a_binding_loss(pooled):
    w = new_world(tape_of(STALLED), sessions=HALF)
    run_session(pooled, w)
    for d in w.intents_of("entry"):
        assert d["order"]["type"] in ("limit", "stop_limit") and d["protection"] is not None
        assert d["risk"]["max_loss_usd"] == pytest.approx(
            d["qty"] * (d["order"]["limit_price"] - d["protection"]["stop_price"]), abs=0.01
        )
        assert d["engine"] == "gap_hunter" and d["asset_class"] == "stock" and d["occ"] is None


def test_without_the_days_pool_there_is_no_primary_and_no_order(tmp_path):
    w = new_world(tape_of(RUN), sessions=HALF)
    code, _ = run_session(tmp_path, w)
    j = journal(tmp_path)
    chosen = one(j, "gap_primary")
    assert code == 0 and chosen["symbol"] is None and chosen["why"] == "pool_missing"
    assert w.posts == [] and one(j, "session_end")["primary"] is False


def test_a_record_that_is_not_named_orders_nothing(pooled):
    w = new_world(tape_of(RUN), sessions=HALF)
    code, _ = run_session(pooled, w, decision_record="")
    j = journal(pooled)
    assert code == 0 and w.posts == [] and any("decision record" in r["reason"] for r in events(j, "refuse_to_arm"))
    assert events(j, "signal_blocked") and all("entries_off" in r["blockers"][0] for r in events(j, "signal_blocked"))


def test_the_local_entries_off_file_stops_entries(pooled):
    (pooled / "state").mkdir(exist_ok=True)
    (pooled / "state" / "entries_off").write_text("")
    w = new_world(tape_of(RUN), sessions=HALF)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    assert code == 0 and w.posts == [] and one(j, "kill_state")["on"] is True


def test_a_gateway_kill_state_stops_entries(pooled):
    w = new_world(tape_of(RUN), sessions=HALF)
    w.kill_state = 1
    code, _ = run_session(pooled, w)
    assert code == 0 and w.posts == []


def test_a_primary_whose_spread_is_too_wide_is_not_ordered(pooled):
    w = new_world(tape_of(RUN, spread=0.08), sessions=HALF)
    code, _ = run_session(pooled, w)
    j = journal(pooled)
    blocked = events(j, "signal_blocked")
    assert code == 0 and blocked and all(r["blockers"][0] == "spread" and r["dead"] for r in blocked)
    assert w.posts == [] and one(j, "gap_day_done")["reason"] == "missed"


def test_a_quote_older_than_the_limit_blocks_the_entry(pooled):
    tape = tape_of(RUN)
    q = tape.quotes["ABC"]
    tape.quotes["ABC"] = q[
        q.t < "2024-03-01 14:30:00+00:00"
    ]  # the last quote is from before the open: ten seconds is long past
    w = new_world(tape, sessions=HALF)
    run_session(pooled, w)
    blocked = events(journal(pooled), "signal_blocked")
    assert (
        blocked and any("quote_age" in r["blockers"] or "no_quote" in r["blockers"] for r in blocked) and w.posts == []
    )


def test_a_withdrawn_entry_is_cancelled_at_the_gateway_not_left_to_its_ttl(tmp_path):
    from world import at

    write_pool(tmp_path, pool_row("ABC", pm_high=5.10), pool_row("XYZ", rvol_pm=3.0))
    level = [OPEN, *[(5.02, 5.04, 5.00, 5.02, 30_000)] * 12]  # e1 rests over the 5.10 pre-market high, never reached
    w = new_world(tape_of(level), sessions=HALF)
    off = tmp_path / "state" / "entries_off"

    def raise_the_switch(now):
        if now >= at(DAY, 9, 36, 20):
            off.parent.mkdir(parents=True, exist_ok=True)
            off.write_text("")

    w.hooks.append(raise_the_switch)
    run_session(tmp_path, w)
    cancels = w.intents_of("cancel")
    assert cancels and all(c["target_intent_id"] in w.docs and "order" not in c for c in cancels)
    assert {w.docs[c["target_intent_id"]]["kind"] for c in cancels} == {"entry"}
    assert [r["why"] for r in events(journal(tmp_path), "entry_cancelled")][-1] == "kill"


def test_an_entry_refused_for_a_pause_that_ends_by_itself_does_not_spend_the_signal(tmp_path):
    from itertools import count

    write_pool(tmp_path, pool_row("ABC", pm_high=5.10), pool_row("XYZ", rvol_pm=3.0))
    n = count()
    level = [OPEN, *[(5.02, 5.04, 5.00, 5.02, 30_000)] * 12]  # e1 rests over the 5.10 pre-market high until 10:00
    w = new_world(tape_of(level), sessions=HALF)
    w.refusals = lambda doc: "ENTITLEMENT_LOST" if doc["kind"] == "entry" and next(n) < 2 else None
    run_session(tmp_path, w)
    refused = events(journal(tmp_path), "entry_not_placed")
    assert refused and refused[0]["dead"] == ""
    assert w.intents_of("entry"), "asked again once the pause ended"


def test_a_deferred_stop_move_is_not_a_protection_failure_and_not_asked_again(pooled):
    w = new_world(tape_of(RUN), sessions=HALF)
    w.refusals = lambda doc: "STOP_MOVE_DEFERRED" if doc["kind"] == "protect" else None
    run_session(pooled, w)
    j = journal(pooled)
    assert events(j, "stop_move_deferred") and not events(j, "protect_failed")
    stops = [p for p in w.posts if p["kind"] == "protect"]
    assert len({p["order"]["stop_price"] for p in stops}) == len(stops)


def test_a_gateway_pause_that_ends_by_itself_blocks_entries(pooled):
    w = new_world(tape_of(RUN), sessions=HALF)
    real = w.read

    def read(now, ids=()):
        import dataclasses

        return dataclasses.replace(real(now, ids), entries_off=("PAGE_LOST",))

    w.read = read  # type: ignore[method-assign]
    run_session(pooled, w)
    assert w.posts == [] and any(
        "gateway_entries_off:PAGE_LOST" in r["blockers"] for r in events(journal(pooled), "signal_blocked")
    )
