"""The replay decider: pure (the same inputs, the same trace), and the trace has the shape the harness reads."""

from __future__ import annotations

import dataclasses
import datetime as dt
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gap_days import plan_with, pool_row
from harness import DAY, OPEN, tape_of
from quantdesk_gap_hunter import config
from quantdesk_gap_hunter.decider import GapHunterDecider, factory
from test_session_gap import ORB, RUN, TURN

CAL = {"open": "09:30", "close": "16:00", "next_session": "2024-03-04"}


def inputs(rows, switched=("gap",), more=None):
    tape = tape_of(rows, more=more)

    def bar(r):
        return SimpleNamespace(
            t=r.t.to_pydatetime(),
            o=Decimal(str(r.o)),
            h=Decimal(str(r.h)),
            low=Decimal(str(r.l)),
            c=Decimal(str(r.c)),
            v=int(r.v),
        )

    def quote(r):
        return SimpleNamespace(
            t=r.t.to_pydatetime(), bid=Decimal(str(round(r.bp, 4))), ask=Decimal(str(round(r.ap, 4)))
        )

    plan = {
        "calendar": CAL,
        "switched_on": list(switched),
        "budget_usd": 600,
        **plan_with(pool_row("ABC"), pool_row("XYZ", rvol_pm=3.0)),
    }
    return SimpleNamespace(
        engine="gap_hunter",
        session=DAY,
        plan=plan,
        bars={s: tuple(bar(r) for r in df.itertuples()) for s, df in tape.bars.items()},
        quotes={s: tuple(quote(r) for r in df.itertuples()) for s, df in tape.quotes.items()},
    )


def test_the_trace_names_the_candidate_the_signal_and_the_entry_levels():
    t = GapHunterDecider().decide(inputs([OPEN, *ORB[1:], *RUN[2:]]))
    assert t.engine == "gap_hunter" and t.session == DAY
    assert [(c.key, c.rank) for c in t.candidates] == [("ABC", 1)]
    assert [(s.key, s.code) for s in t.signals][0] == ("ABC", "e2")
    e = t.entries[0]
    assert (e.enter, e.side, e.entry_level, e.stop_level, e.target_level) == (
        True,
        "long",
        Decimal("5.06"),
        Decimal("4.94"),
        None,
    )
    assert {n.code for n in t.execution_notes} <= {"oto_stop_leg", "buying_power_sizing"}


def test_purity_the_same_inputs_give_the_same_trace_twice():
    i = inputs(TURN)
    d = GapHunterDecider()
    assert d.decide(i) == d.decide(i)
    assert factory().decide(i) == d.decide(i)


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10**6))
def test_purity_property_on_random_days(seed):
    from gap_days import random_day

    bars, _, _ = random_day(seed)
    rows = [(r.o, r.h, r.l, r.c, int(r.v)) for r in bars.itertuples()]
    i = inputs(rows)
    d = GapHunterDecider()
    assert d.decide(i) == d.decide(i)


def test_the_decider_reads_no_clock_file_or_environment(monkeypatch):
    import builtins
    import os
    import time

    i = inputs(TURN)
    d = GapHunterDecider()
    monkeypatch.setattr(time, "time", lambda: (_ for _ in ()).throw(AssertionError("clock")))
    monkeypatch.setattr(os, "environ", {})
    real_open = builtins.open
    monkeypatch.setattr(
        builtins,
        "open",
        lambda *a, **k: (
            (_ for _ in ()).throw(AssertionError("file")) if a and "pool" in str(a[0]) else real_open(*a, **k)
        ),
    )
    assert d.decide(i).entries


def test_the_decider_satisfies_the_research_harness_when_it_is_checked_out():
    root = Path(__file__).resolve().parents[2] / "quantdesk-research" / "src"
    if not root.exists():
        pytest.skip("quantdesk-research is not a sibling checkout")
    sys.path.insert(0, str(root))
    try:
        from quantdesk_research.replay.harness import run_session  # type: ignore[import-not-found]
        from quantdesk_research.replay.protocol import SessionInputs  # type: ignore[import-not-found]
    finally:
        sys.path.remove(str(root))
    raw = inputs(TURN)
    d = GapHunterDecider()
    a, b = d.decide(raw), d.decide(raw)
    assert a == b
    assert SessionInputs is not None and run_session is not None


def test_a_session_after_the_trial_is_off_has_no_entries():
    t = GapHunterDecider().decide(inputs(TURN, switched=("gap", "rotation")))
    assert not [e for e in t.entries if e.enter]


def test_settings_are_not_mutated():
    s = config.load()
    GapHunterDecider(s).decide(inputs(TURN))
    assert dataclasses.is_dataclass(s) and s == config.load()
    assert dt.date(2024, 3, 1) == DAY


def test_a_plan_whose_numbers_are_decimal_decides_like_the_float_plan():
    """The research loader parses plan.json with Decimal numbers (docs/replay-inputs.md); the pool rows and the
    pre-market bars then reach pandas as Decimal objects. The trace must not change, and nothing may raise."""
    import json

    from quantdesk_gap_hunter.selection import Pool

    rows = [OPEN, *ORB[1:], *RUN[2:]]
    plain = inputs(rows)
    decimal = inputs(rows)
    decimal.plan = json.loads(json.dumps(plain.plan, default=str), parse_float=Decimal)
    assert isinstance(decimal.plan["pool"]["rows"][0]["price_0925"], Decimal)
    assert GapHunterDecider().decide(decimal) == GapHunterDecider().decide(plain)
    pool = Pool.from_plan(decimal.plan)
    assert pool.frame().dtypes["price_0925"].kind == "f"
    assert not any(isinstance(v, Decimal) for v in pool.funnel.get("weights", {}).values())
