"""The day's names from the morning pool, and the rotation walk. Pure: the pool and the pre-market bars are data
passed in (the `plan` of a day), never files read here, and nothing after 09:30 changes which names are chosen."""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import pandas as pd
from quantdesk_core.clock import ET, et

from quantdesk_gap_hunter import setups_live as sl
from quantdesk_gap_hunter.scanner import gap_hunter

PM_FROM = "04:00"
BAR_COLUMNS = ["t", "o", "h", "l", "c", "v"]


@dataclass(frozen=True)
class Pool:
    """The 09:25 pool and the pre-market bars of the names in it, as the pre-market routine wrote them."""

    day: dt.date | None
    rows: tuple[Mapping[str, Any], ...] = ()
    pm_bars: Mapping[str, tuple[Mapping[str, Any], ...]] = field(default_factory=dict)
    funnel: Mapping[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_plan(plan: Mapping[str, Any]) -> Pool:
        """The pool, its pre-market bars and the funnel as the plan carries them. The replay loader parses plan.json
        with Decimal numbers; the funnel's weights and the rows are multiplied by floats in the rule, so every
        Decimal becomes a float here, at the one place the plan's numbers enter."""
        raw = plan.get("pool")
        if not isinstance(raw, Mapping):
            return Pool(None)
        d = raw.get("day")
        return Pool(
            dt.date.fromisoformat(str(d)) if d else None,
            tuple(_floats(r) for r in raw.get("rows") or ()),
            {str(k): tuple(_floats(b) for b in v) for k, v in (raw.get("pm_bars") or {}).items()},
            _floats(plan.get("funnel") or {}),
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.rows))


def _floats(x: Any) -> Any:
    """`x` with every Decimal, at any depth, as a float; other values as they are."""
    if isinstance(x, Decimal):
        return float(x)
    if isinstance(x, Mapping):
        return {k: _floats(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_floats(v) for v in x]
    return x


def _pm_frame(bars: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(list(bars), columns=BAR_COLUMNS)
    if len(df):
        df["t"] = pd.to_datetime(df["t"], utc=True)
    return df


def gap_selection(
    pool: Pool, day: dt.date, open_dt: dt.datetime, symbol: str | None = None
) -> tuple[str | None, dict[str, Any] | None, dict[str, Any]]:
    """(the primary, what the gap entries read about it, counts for the journal). No primary, with the reason under
    "why", when the pool is missing, not of this session, or leaves no name. `symbol`: the primary already journaled
    today (a restart): it is not chosen again, only looked up."""
    if pool.day is None or not pool.rows:
        return None, None, {"why": "pool_missing" if pool.day is None else "pool_empty"}
    frame = pool.frame()
    if "symbol" not in frame:
        return None, None, {"why": "pool_empty"}
    if pool.day != day or "date" not in frame or any(str(d)[:10] != day.isoformat() for d in frame["date"]):
        return None, None, {"why": "pool_stale"}  # a pool that does not say it is today's is not today's
    info: dict[str, Any] = {}
    if symbol is None:
        try:
            sel = gap_hunter.select(frame, dict(pool.funnel))
        except (KeyError, TypeError, ValueError) as e:  # a funnel or a pool the rule cannot read selects nothing
            return None, None, {"why": "selection_failed", "error": e.__class__.__name__}
        info = {"kept": sel["kept"], "passed": sel["passed"], "tier1": len(sel["tier1"]), "tier2": len(sel["tier2"])}
        symbol = sel["primary"]
        if symbol is None:
            return None, None, {"why": "no_name_passed", **info}
    rows = frame[frame["symbol"] == symbol]
    if len(rows) != 1:
        return None, None, {"why": "pool_changed", **info}
    pm = pd.DataFrame(columns=BAR_COLUMNS)
    mine = _pm_frame(pool.pm_bars.get(symbol, ()))
    lo, hi = pd.Timestamp(et(day, PM_FROM)), pd.Timestamp(open_dt)
    if len(mine) and ((mine["t"] < lo) | (mine["t"] >= hi)).any():
        return None, None, {"why": "pm_bars_stale", **info}  # a bar of another day, or of the session itself
    if len(mine):
        pm = mine.sort_values("t")[BAR_COLUMNS].reset_index(drop=True)
    return symbol, sl.gap_context(rows.iloc[0].to_dict(), pm), {"rank": 1, "pm_bars": len(pm), **info}


def rotation_tier2(pool: Pool, day: dt.date) -> tuple[list[tuple[int, str]], dict[str, Any]]:
    """([(rank, symbol)] of tier 2, counts for the journal), read as the primary is."""
    if pool.day is None or not pool.rows:
        return [], {"why": "pool_missing" if pool.day is None else "pool_empty"}
    frame = pool.frame()
    if "symbol" not in frame:
        return [], {"why": "pool_empty"}
    if pool.day != day or "date" not in frame or any(str(d)[:10] != day.isoformat() for d in frame["date"]):
        return [], {"why": "pool_stale"}
    try:
        sel = gap_hunter.select(frame, dict(pool.funnel))
    except (KeyError, TypeError, ValueError) as e:
        return [], {"why": "selection_failed", "error": e.__class__.__name__}
    return [(int(r["rank"]), str(r["symbol"])) for r in sel["tier2"]], {}


@dataclass
class Rotation:
    """The rotation rule's day: which tier-2 order rests each minute, and the day's one attempt.

    `next_k`: the next minute to decide. `rest`: (rank, symbol, order) decided for the minute before `next_k`, whose
    bar has not been read yet."""

    names: list[tuple[int, str, dict[str, Any]]]
    next_k: pd.Timestamp
    rest: tuple[int, str, sl.GapOrder] | None = None
    key: str = ""
    done: str = ""
    changes: int = 0
    rank_minutes: dict[str, int] = field(default_factory=dict)
    attempt: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        """Counts only, for `session_end`: no price, no R, no P&L."""
        a = self.attempt or {}
        return {
            "names": len(self.names),
            "changes": self.changes,
            "rank_minutes": dict(sorted(self.rank_minutes.items())),
            "done": self.done,
            "attempt": self.attempt is not None,
            "attempt_rank": a.get("rank"),
        }


def rotation_key(rest: tuple[int, str, sl.GapOrder] | None) -> str:
    if rest is None:
        return ""
    trig, stop = sl.gap_cents(rest[2])
    return f"{rest[1]}|{rest[2].code}|{trig:.2f}|{stop:.2f}"


def rotation_resting(
    names: list[tuple[int, str, dict[str, Any]]], bars: Mapping[str, pd.DataFrame], k: pd.Timestamp
) -> tuple[int, str, sl.GapOrder] | None:
    """The order that would rest during minute `k`: of the names whose own order is valid, the one with the best
    rank, from its bars closed before `k`."""
    local = k.tz_convert(ET)
    now_min = local.hour * 60 + local.minute
    for rank, sym, ctx in sorted(names, key=lambda x: x[0]):
        b = bars.get(sym)
        if b is None or not len(b):
            continue
        b = b[b.t < k].reset_index(drop=True)
        o = sl.gap_choose(sl.gap_orders(b, ctx, now_min)) if len(b) else None
        if o is not None:
            return rank, sym, o
    return None


def rotation_walk(rot: Rotation, bars: Mapping[str, pd.DataFrame], upto: pd.Timestamp) -> list[dict[str, Any]]:
    """Walk the rotation forward to minute `upto` (every bar before it closed): decide each minute's resting order,
    and read each decided minute's bar in the resting name for the attempt. Returns the rows to journal: a change of
    the resting order ("change") and the day's end ("attempt" or "done"). Deterministic, so a restart walks the
    morning again to the same state. Reads no bar after the attempt."""
    out: list[dict[str, Any]] = []
    one = pd.Timedelta(minutes=1)
    while not rot.done:
        k = rot.next_k
        prev = k - one
        if rot.rest is not None:
            if prev >= upto:
                break  # its bar has not closed yet
            rank, sym, order = rot.rest
            b = bars.get(sym)
            row = b[b.t == prev] if b is not None and len(b) else None
            if row is not None and len(row) and float(row.h.iloc[0]) >= order.trigger:
                trig, stop = sl.gap_cents(order)
                rot.attempt = {
                    "rank": rank,
                    "symbol": sym,
                    "code": order.code,
                    "trigger": trig,
                    "stop": stop,
                    "bar": prev,
                }
                rot.done = "attempt"
                out.append({"kind": "attempt", **rot.attempt})
                break
        if k > upto:
            break
        local = k.tz_convert(ET)
        if local.hour * 60 + local.minute >= sl.GAP_LAST_MINUTE:
            rot.done = "no_attempt"
            out.append({"kind": "done"})
            break
        new = rotation_resting(rot.names, bars, k)
        key = rotation_key(new)
        if key != rot.key:
            rot.key = key
            rot.changes += 1
            row2: dict[str, Any] = {
                "kind": "change",
                "minute": k,
                "rank": new[0] if new else None,
                "symbol": new[1] if new else None,
            }
            if new is not None:
                trig, stop = sl.gap_cents(new[2])
                row2.update(code=new[2].code, trigger=trig, stop=stop)
            out.append(row2)
        if new is not None:
            r = str(new[0])
            rot.rank_minutes[r] = rot.rank_minutes.get(r, 0) + 1
        rot.rest = new
        rot.next_k = k + one
    return out
