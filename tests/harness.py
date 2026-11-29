"""Run a whole session against a `World`, with the engine's own loop and decision code unchanged."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd

from gap_days import plan_with, pool_row
from quantdesk_gap_hunter import config, session
from quantdesk_gap_hunter.session import Ports
from spec_bars import minute_bars
from world import ENGINE, Tape, World, at

DAY, PREV, NEXT = dt.date(2024, 3, 1), dt.date(2024, 2, 29), dt.date(2024, 3, 4)
SESSIONS = {d: ("09:30", "16:00") for d in (PREV, DAY, NEXT)}
HALF = {**SESSIONS, DAY: ("09:30", "12:00")}  # the entry windows end at 11:00: the same code path, a shorter day
RECORD = "QD-DEC-0001"
OPEN = (5.00, 5.05, 4.95, 5.02, 150_000)  # the 09:30 bar: green, high 5.05, low 4.95


def day_of(rows: list[tuple], n: int = 390) -> list[tuple]:
    last = rows[-1][3]
    return rows + [(last, last + 0.01, last - 0.01, last, 20_000)] * (n - len(rows))


def quotes_for(bars: pd.DataFrame, spread: float = 0.02) -> pd.DataFrame:
    """A quote every five seconds: around the open for the first half of each minute, around the close after."""
    rows = []
    for r in bars.itertuples():
        for k in range(12):
            mid = r.o if k < 6 else r.c
            rows.append({"t": r.t + pd.Timedelta(seconds=5 * k), "bp": mid - spread / 2, "ap": mid + spread / 2})
    return pd.DataFrame(rows)


def tape_of(rows: list[tuple], spread: float = 0.02, more: dict[str, list[tuple]] | None = None) -> Tape:
    bars, quotes = {}, {}
    for sym, r in {"ABC": rows, **(more or {})}.items():
        today = minute_bars(day_of(r))
        bars[sym] = today
        quotes[sym] = quotes_for(today, spread)
    return Tape(bars, quotes)


def settings_for(root: Path, **over: Any) -> config.Settings:
    s = config.load()
    return dataclasses.replace(
        s,
        state_dir=root / "state",
        entries_off_file=root / "state" / "entries_off",
        decision_record=over.pop("decision_record", RECORD),
        switched_on=over.pop("switched_on", frozenset({"gap"})),
        **over,
    )


def write_pool(root: Path, *rows: dict, day: dt.date = DAY, **kw: Any) -> None:
    f = root / "state" / "pool" / f"{day}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(plan_with(*rows, **kw)))


def journal(root: Path) -> list[dict[str, Any]]:
    f = root / "state" / "journal.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def events(rows: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [r for r in rows if r["event"] == name]


def one(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
    hits = events(rows, name)
    assert len(hits) == 1, f"{name}: {len(hits)} rows"
    return hits[0]


def init_state(root: Path) -> None:
    from quantdesk_gap_hunter.journal import init_files

    init_files(settings_for(root).state_dir, lambda: at(DAY, 4, 0))


def run_session(
    root: Path, world: World, day: dt.date = DAY, init: bool = True, **over: Any
) -> tuple[int, session.Session]:
    s = settings_for(root, **over)
    if init and not (s.state_dir / "journal.jsonl").exists():
        init_state(root)  # the owner's one-time init-journal
    ports = Ports(world, world, world, world, world)
    sess = session.Session(s, ports, day)
    code = sess.run()
    return code, sess


def new_world(
    tape: Tape,
    start: tuple[int, int] = (9, 25),
    sessions: dict[dt.date, tuple[str, str]] | None = None,
    crash_at: dt.datetime | None = None,
) -> World:
    return World(tape, sessions or SESSIONS, at(DAY, *start), crash_at=crash_at)


GAP_POOL = (pool_row("ABC"), pool_row("XYZ", rvol_pm=3.0))
__all__ = [
    "DAY",
    "ENGINE",
    "GAP_POOL",
    "HALF",
    "OPEN",
    "SESSIONS",
    "events",
    "journal",
    "new_world",
    "one",
    "run_session",
    "settings_for",
    "tape_of",
    "write_pool",
]
