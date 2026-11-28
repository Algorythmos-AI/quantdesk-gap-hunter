"""The morning job: build the 09:25 pool and save it for the session. Places nothing and holds no key.

The build reads market-data only. Four things it needs are not in the endpoints WAVE2 lists for market-data (the
listed-stock universe, shares outstanding, headlines, and a daily-bar history), so the HTTP source asks for them at
paths that are optional configuration (`universe_path`, `shares_path`, `news_path`) and refuses with
`SourceUnavailable` when a path is not configured. Until market-data serves them no pool is built and the session
takes no entry; nothing is made up in their place.

Exit status: 0 when a pool was saved (or the day is not a session), 1 when none could be built.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from quantdesk_core import ledger
from quantdesk_core.clock import ET, Calendar, CalendarError, et, to_utc_iso
from quantdesk_core.errors import FailClosedError

from quantdesk_gap_hunter.clients import STOCK_FEED, HttpMarketData, _get
from quantdesk_gap_hunter.config import Settings
from quantdesk_gap_hunter.decision import Page
from quantdesk_gap_hunter.journal import Journal
from quantdesk_gap_hunter.pool_build import (
    SCAN_FAILURES,
    PoolConfig,
    SourceUnavailable,
    build_day,
    pool_document,
    scan_failure,
)
from quantdesk_gap_hunter.ports import Clock, MarketData, Pager
from quantdesk_gap_hunter.scanner.catalyst import CatalystRules
from quantdesk_gap_hunter.scanner.corpactions import SplitFactors, factor_series

POOL_AT = "09:25"
_COLS = ["symbol", "t", "o", "h", "l", "c", "v"]


class HttpPoolSource:
    """`PoolSource` over market-data's HTTP API (see the module note on the optional paths)."""

    def __init__(self, s: Settings, md: HttpMarketData, extra_paths: Mapping[str, str] | None = None) -> None:
        self._md, self._base = md, s.market_data.base_url
        self._extra = dict(extra_paths or {})
        self._c = md._c

    def _path(self, key: str) -> str:
        if key not in self._extra:
            raise SourceUnavailable("SOURCE_PATH_NOT_CONFIGURED", key)
        return self._base + self._extra[key]

    def _daily(self, symbols: Sequence[str], start: dt.date, end: dt.date, adjustment: str) -> pd.DataFrame:
        out: list[pd.DataFrame] = []
        for i in range(0, len(symbols), 200):
            params = {
                "symbols": ",".join(symbols[i : i + 200]),
                "timeframe": "1Day",
                "feed": STOCK_FEED,
                "adjustment": adjustment,
                "start": start.isoformat(),
                "end": end.isoformat(),
            }
            j = _get(self._c, self._md._url("bars_path"), params)
            for sym, rows in (j.get("bars") or {}).items():
                df = pd.DataFrame(rows)
                if len(df):
                    df["symbol"] = sym
                    df["t"] = pd.to_datetime(df.t, utc=True)
                    df["date"] = df.t.dt.tz_convert(ET).dt.date
                    out.append(df[["symbol", "date", "t", "o", "h", "l", "c", "v"]])
        return (
            pd.concat(out, ignore_index=True)
            if out
            else pd.DataFrame(columns=["symbol", "date", "t", "o", "h", "l", "c", "v"])
        )

    def prior_closes(self, day: dt.date) -> pd.Series:
        j = _get(self._c, self._path("universe_path"), {"day": day.isoformat()})
        syms = [str(x) for x in (j.get("symbols") if isinstance(j, dict) else j or [])]
        d = self._daily(syms, day, day, "raw")
        return d.set_index("symbol").c.astype(float) if len(d) else pd.Series(dtype=float)

    def bars(self, symbols: Sequence[str], start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
        got = self._md.minute_bars(list(symbols), start, end)
        parts = [df.assign(symbol=s) for s, df in got.items()]
        return pd.concat(parts, ignore_index=True)[_COLS] if parts else pd.DataFrame(columns=_COLS)

    def premarket_volumes(self, symbols: Sequence[str], days: Sequence[dt.date]) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for d in days:
            b = self.bars(symbols, et(d, "04:00"), et(d, "09:24"))
            got = b.groupby("symbol").v.sum() if len(b) else pd.Series(dtype=float)
            rows += [{"symbol": s, "date": d, "pm_volume": float(got.get(s, 0.0))} for s in symbols]
        return pd.DataFrame(rows, columns=["symbol", "date", "pm_volume"])

    def daily_history(self, symbol: str, before: dt.date, n: int) -> pd.DataFrame:
        d = self._daily([symbol], before - dt.timedelta(days=int(n * 1.7) + 10), before - dt.timedelta(days=1), "raw")
        return d.tail(n).reset_index(drop=True)

    def split_factors(self, symbols: Sequence[str]) -> SplitFactors:
        end = dt.date.today()  # noqa: DTZ011 - the adjusted series is "as of now" by definition
        raw = self._daily(symbols, dt.date(2018, 6, 1), end, "raw")
        adj = self._daily(symbols, dt.date(2018, 6, 1), end, "split")
        if not len(raw) or not len(adj):
            return SplitFactors()
        f = factor_series(raw, adj)
        return SplitFactors(f[f.groupby("symbol").f.diff().fillna(1) != 0])

    def shares_outstanding(self, symbol: str, day: dt.date) -> float | None:
        j = _get(self._c, self._path("shares_path").format(symbol=symbol), {"asof": day.isoformat()})
        v = j.get("shares") if isinstance(j, dict) else None
        return float(v) if isinstance(v, int | float) and v > 0 else None

    def headlines(self, symbols: Sequence[str], start: dt.datetime, end: dt.datetime) -> dict[str, list[str]]:
        j = _get(
            self._c,
            self._path("news_path"),
            {"symbols": ",".join(symbols), "start": to_utc_iso(start), "end": to_utc_iso(end)},
        )
        out: dict[str, list[str]] = {s: [] for s in symbols}
        for n in (j.get("news") if isinstance(j, dict) else j) or []:
            for s in n.get("symbols", []):
                if s in out and n.get("headline"):
                    out[s].append(str(n["headline"]))
        return out


def save_pool(path: Path, doc: Mapping[str, Any]) -> None:
    """Atomic: temp file, fsync, rename. A half-written pool is never read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as fh:
        fh.write(json.dumps(doc, allow_nan=False))
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def run(
    settings: Settings,
    market: MarketData,
    source: Any,
    pager: Pager,
    clock: Clock,
    day: dt.date | None = None,
    rules: CatalystRules | None = None,
) -> int:
    """Build and save the morning pool for `day`. Waits for 09:25 first."""
    day = day or clock.now().astimezone(ET).date()
    journal = Journal(settings.state_dir / "premarket.jsonl", clock.now)

    def page(pg: Page) -> None:
        key = f"{pg.key}:{day.isoformat()}" if pg.op == "once" else pg.key
        pager.fire(key, pg.title, pg.message, pg.priority)

    try:
        cal = Calendar(market.calendar(day - dt.timedelta(days=60), day), day - dt.timedelta(days=60), day)
        sess = cal.session_for(day)
        if sess is None:
            journal.append("no_session", day=day)
            return 0
        sessions = [d for d in (day - dt.timedelta(days=k) for k in range(1, 60)) if cal.session_for(d) is not None]
        prev, prev_sessions = sessions[0], sorted(sessions[:25])
    except (CalendarError, FailClosedError, OSError, IndexError, TimeoutError) as e:
        journal.append("pool_failed", day=day, why="calendar", error=e.__class__.__name__)
        page(
            Page(
                "once",
                "gh:pool",
                "Gap Hunter: no morning pool",
                "The market calendar could not be read, so no pool was built and the engine takes no entry today.",
                4,
            )
        )
        return 1
    while (now := clock.now()) < et(day, POOL_AT):
        clock.sleep(min(60.0, (et(day, POOL_AT) - now).total_seconds()))
    try:
        r = rules or CatalystRules.load(settings.catalyst_rules)
        rows, pm_by, stats = build_day(day, prev, source, r, prev_sessions, PoolConfig())
        why = scan_failure(stats)
        if why:
            raise SourceUnavailable("SCAN_FAILED", why if why in SCAN_FAILURES else "scan failed")
        save_pool(settings.state_dir / "pool" / f"{day}.json", pool_document(day, rows, pm_by, stats))
    except (FailClosedError, OSError, ValueError, KeyError, TypeError, httpx.HTTPError, ledger.LedgerWriteError) as e:
        journal.append("pool_failed", day=day, why=e.__class__.__name__, codes=getattr(e, "codes", None))
        page(
            Page(
                "once",
                "gh:pool",
                "Gap Hunter: no morning pool",
                "The 09:25 pool could not be built, so the engine takes no "
                "entry today. The journal (pool_failed) names the cause.",
                4,
            )
        )
        return 1
    journal.append("pool_saved", day=day, names=len(rows), **stats.__dict__ | {"notes": len(stats.notes)})
    return 0


__all__ = ["POOL_AT", "HttpPoolSource", "run", "save_pool"]
_ = Callable
