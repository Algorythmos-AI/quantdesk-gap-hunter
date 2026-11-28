# Ported from trading-lab-research@96b66c09 tests/unit/test_execution_stops.py; changes: imports; record ids
"""The execution stops, read from journal rows."""
from __future__ import annotations

import pytest

from quantdesk_gap_hunter import execution_stops as xs
from quantdesk_gap_hunter.account import STOP_RULE_PREFIX, StateError, VirtualAccount

RULES = xs.Rules(decision="QD-DEC-0073", unprotected_polls=2, stop_slip_r=0.5, stop_slip_min_usd=0.10, stop_slips=2)
DAY = "2026-11-24"


def row(event: str, ts: str = f"{DAY}T15:00:00+00:00", **kw) -> dict:
    return {"ts": ts, "event": event, **kw}


def closed(tid: str, fill: float | None, price: float | None = 9.80, entry: float = 10.0, stop: float = 9.80) -> dict:
    extra = {} if fill is None else {"stop_fill": fill, "stop_price": price}
    return row("trade_closed", trade_id=tid, entry=entry, stop=stop, exit=9.0, origin="entry", **extra)






def test_no_rows_no_stop():
    assert xs.evaluate(RULES, []) is None


@pytest.mark.parametrize("r", [row("short_position", symbol="AAA", qty=-3),
                               row("END_OF_DAY_NOT_FLAT", symbol="AAA", qty=-3, short=True)])
def test_x1_a_short_at_any_poll_or_at_the_close(r):
    x = xs.evaluate(RULES, [r])
    assert x is not None and x.code == "X1" and "AAA" not in x.detail


def test_x2_only_a_position_with_no_stop_after_the_close():
    assert xs.evaluate(RULES, [row("END_OF_DAY_NOT_FLAT", symbol="AAA", qty=5, protected=True)]) is None   # halted, on its stop
    assert xs.evaluate(RULES, [row("END_OF_DAY_NOT_FLAT", symbol="AAA", qty=5, protected=None)]) is None   # unread, or left for the owner
    assert xs.evaluate(RULES, [row("END_OF_DAY_NOT_FLAT", error="could not verify flat")]) is None
    x = xs.evaluate(RULES, [row("END_OF_DAY_NOT_FLAT", symbol="AAA", qty=5, protected=False)])
    assert x is not None and x.code == "X2"


def test_x3_at_the_second_poll_in_a_row():
    assert xs.evaluate(RULES, [row("unprotected", trade_id="t", polls=1)]) is None
    x = xs.evaluate(RULES, [row("unprotected", trade_id="t", polls=1), row("unprotected", trade_id="t", polls=2)])
    assert x is not None and x.code == "X3"


def gap_day(primary: str | None, *fills: tuple[str, str]) -> list[dict]:
    return [row("gap_primary", day=DAY, symbol=primary),
            *(row("entry_filled", trade_id=tid, symbol=sym) for tid, sym in fills)]


def test_x4_the_primary_once_a_day_is_on_rule():
    rows = gap_day("AAA", (f"{DAY}-S-AAA-0", "AAA"), (f"{DAY}-S-AAA-0", "AAA"))   # one trade, journaled twice
    assert xs.evaluate(RULES, rows) is None


@pytest.mark.parametrize("rows, said", [
    (gap_day("AAA", (f"{DAY}-S-BBB-0", "BBB")), "other than the day's primary"),
    (gap_day(None, (f"{DAY}-S-BBB-0", "BBB")), "no primary"),
    (gap_day("AAA", (f"{DAY}-S-AAA-0", "AAA"), (f"{DAY}-S-AAA-1", "AAA")), "2 entries"),
])
def test_x4_another_name_no_primary_or_a_second_entry(rows, said):
    x = xs.evaluate(RULES, rows)
    assert x is not None and x.code == "X4" and said in x.detail and "BBB" not in x.detail


def test_x4_reads_only_gap_hunter_days_and_never_an_orphan():
    other_day = [row("entry_filled", trade_id="2026-11-25-S-AAA-0", symbol="AAA"),
                 row("entry_filled", trade_id="2026-11-25-S-BBB-1", symbol="BBB")]   # the reversal rule's day
    orphan = row("entry_filled", trade_id=f"{DAY}-S-ZZZ-0-orphan", symbol="ZZZ")
    assert xs.evaluate(RULES, [*gap_day("AAA", (f"{DAY}-S-AAA-0", "AAA")), orphan, *other_day]) is None


def test_x5_two_stop_fills_over_half_an_r_from_the_stop_orders_own_fill():
    assert xs.evaluate(RULES, [closed("a", 9.65)]) is None                            # 0.75R: one only
    assert xs.evaluate(RULES, [closed("a", 9.65), closed("b", 9.71)]) is None         # 0.45R: under the line
    assert xs.evaluate(RULES, [closed("a", 9.65), closed("a", 9.65)]) is None         # the same trade twice
    assert xs.evaluate(RULES, [closed("a", 9.65), closed("b", None)]) is None         # not a stop exit
    x = xs.evaluate(RULES, [closed("a", 9.65), closed("b", 9.60)])
    assert x is not None and x.code == "X5" and x.detail.startswith("2 stop exits")
    trailed = closed("c", 10.05, price=10.30)                                         # a trailed stop, 1.25R under it
    assert xs.slips([closed("a", 9.65), trailed], RULES) == 2


def test_x5_a_small_r_slip_counts_only_past_the_ten_cent_floor():
    """The gap fixtures' R is 12 cents, so 0.5R is 6: a slip must also pass US$0.10 a share (the owner's floor)."""
    small = dict(entry=5.06, stop=4.94, price=4.94)
    assert xs.slips([closed("a", 4.86, **small), closed("b", 4.85, **small)], RULES) == 0   # 8 and 9 cents
    assert xs.slips([closed("a", 4.84, **small), closed("b", 4.84, **small)], RULES) == 0   # 10 cents is not more
    x = xs.evaluate(RULES, [closed("a", 4.83, **small), closed("b", 4.80, **small)])        # 11 and 14 cents
    assert x is not None and x.code == "X5" and "US$0.10" in x.detail
    wide = dict(entry=20.0, stop=19.0, price=19.0)                                           # R a dollar: 0.5R rules
    assert xs.slips([closed("c", 18.60, **wide), closed("d", 18.49, **wide)], RULES) == 1   # 40 cents no, 51 yes


def test_rows_before_the_last_reset_do_not_count_and_a_new_fault_does():
    old = row("short_position", ts=f"{DAY}T15:00:00+00:00", symbol="AAA", qty=-1)
    history = [{"at": f"{DAY}T20:00:00+00:00", "reason": "stop rule X1: the account was short (QD-DEC-0073)"},
               {"at": f"{DAY}T21:00:00+00:00", "reason": "stop rule cum_r: -6R (QD-DEC-0066)"}]   # another rule's reset
    since = xs.last_reset(history, "QD-DEC-0073")
    assert since == f"{DAY}T20:00:00+00:00"
    assert xs.evaluate(RULES, [old], since) is None
    new = row("unprotected", ts=f"{DAY}T20:30:00+00:00", trade_id="t", polls=2)
    x = xs.evaluate(RULES, [old, new], since)
    assert x is not None and x.code == "X3"






def test_the_scorecard_line_counts_only():
    rows = [row("unprotected", trade_id="t", polls=1), closed("a", 9.65)]
    line = xs.state_line(RULES, rows)
    assert "most 1 of 2" in line and "slip 1 of 2" in line and "at least US$0.10" in line and "FIRED" not in line
    assert "FIRED: X3" in xs.state_line(RULES, [*rows, row("unprotected", trade_id="t", polls=2)])





def test_a_fault_under_the_stop_rules_latch_keeps_that_reason_and_latches_once_it_is_reset():
    va = VirtualAccount()
    va.latch("stop rule cum_r: cumulative -6.10R over 5 trades, at or under -6.0R (QD-DEC-0066)")
    history = [{"at": "2026-11-25T21:00:00+00:00", "reason": va.latch_reason}]   # the stop rule's own reset later
    fault = row("short_position", ts="2026-11-24T15:00:00+00:00", symbol="AAA", qty=-1)
    assert xs.evaluate(RULES, [fault], xs.last_reset([], "QD-DEC-0073")) is not None
    assert xs.last_reset(history, "QD-DEC-0073") == ""
    assert xs.evaluate(RULES, [fault], xs.last_reset(history, "QD-DEC-0073")).code == "X1"




def rotation_day(*fills: tuple[str, str]) -> list[dict]:
    return [row("gap_primary", day=DAY, symbol="AAA"), row("gap_names", day=DAY, names=[[1, "AAA"], [2, "BBB"]]),
            *(row("entry_filled", trade_id=tid, symbol=sym) for tid, sym in fills)]


def test_x4_on_a_rotation_day_any_of_its_tier2_names_once_is_on_rule():
    assert xs.evaluate(RULES, rotation_day((f"{DAY}-S-BBB-1", "BBB"))) is None


@pytest.mark.parametrize("rows, said", [
    (rotation_day((f"{DAY}-S-CCC-1", "CCC")), "outside the day's tier-2 names"),
    (rotation_day((f"{DAY}-S-AAA-1", "AAA"), (f"{DAY}-S-BBB-2", "BBB")), "2 entries"),
])
def test_x4_on_a_rotation_day_another_name_or_a_second_entry(rows, said):
    x = xs.evaluate(RULES, rows)
    assert x is not None and x.code == "X4" and said in x.detail and "CCC" not in x.detail


def test_the_shipped_config_carries_the_numbers_and_takes_the_engines_record():
    from quantdesk_gap_hunter import config

    s = config.load()
    r = xs.load(s.risk, "QD-DEC-0073")
    assert r == RULES


@pytest.mark.parametrize(
    "bad", [{"decision": "0073"}, {"unprotected_polls": 0}, {"stop_slip_r": 0}, {"stop_slip_min_usd": -0.01}]
)
def test_a_bad_config_is_refused(bad):
    raw = {
        "decision": "QD-DEC-0073",
        "unprotected_polls": 2,
        "stop_slip_r": 0.5,
        "stop_slip_min_usd": 0.10,
        "stop_slips": 2,
        **bad,
    }
    with pytest.raises(ValueError):
        xs.load({"execution_stops": raw})


def test_the_latch_reason_names_the_record_and_only_a_new_record_clears_it(tmp_path):
    x = xs.evaluate(RULES, [row("short_position", symbol="AAA", qty=-1)])
    assert x is not None
    why = xs.latch_reason(x, RULES)
    assert why.startswith(STOP_RULE_PREFIX) and why.endswith("(QD-DEC-0073)") and "AAA" not in why
    va = VirtualAccount()
    va.latch(why)
    path = tmp_path / "budget.json"
    va.save(path)
    from quantdesk_gap_hunter.account import reset_latch

    with pytest.raises(StateError):
        reset_latch(path, "cleared, see QD-DEC-0073")  # the rule's own record is not a new one
    after = reset_latch(path, "QD-DEC-0071: the cause is fixed")
    assert not after.latched
    assert xs.last_reset(after.latch_history, "QD-DEC-0073") == after.latch_history[-1]["at"]
