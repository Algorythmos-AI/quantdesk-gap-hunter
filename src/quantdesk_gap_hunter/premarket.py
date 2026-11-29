"""The morning job: build the 09:25 pool and save it for the session. Places nothing and holds no key.

The build reads market-data only (`/assets`, `/bars`, `/corporate_actions`, `/news`) and the owner's shares-outstanding
file. A source that cannot answer raises `SourceUnavailable`, no pool is saved, and the session takes no entry.

Exit status: 0 when a pool was saved (or the day is not a session), 1 when none could be built.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from quantdesk_core import ledger
from quantdesk_core.clock import ET, Calendar, CalendarError, et, to_utc_iso
from quantdesk_core.errors import FailClosedError

from quantdesk_gap_hunter.clients import HttpMarketData, _get
from quantdesk_gap_hunter.config import Settings
from quantdesk_gap_hunter.decision import Page
from quantdesk_gap_hunter.journal import Journal, JournalMissingError, require_files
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
from quantdesk_gap_hunter.scanner.corpactions import SplitFactors

POOL_AT = "09:25"
_COLS = ["symbol", "t", "o", "h", "l", "c", "v"]


EXCHANGES = frozenset({"NYSE", "NASDAQ", "AMEX", "ARCA", "BATS"})  # listed common stock: other venues are not scanned


def split_table(actions: Mapping[str, Any]) -> pd.DataFrame:
    """Split factors (`f = raw / split-adjusted`, piecewise constant) from Alpaca's corporate actions: before a split
    with ratio r the adjusted price is raw / r, so f is r until its ex date and 1 after (r multiplies across splits)."""
    rows: list[tuple[str, dt.date, float]] = []
    for kind in ("forward_splits", "reverse_splits"):
        for a in actions.get(kind, []) or []:
            try:
                r = float(a["new_rate"]) / float(a["old_rate"])
                rows.append((str(a["symbol"]), dt.date.fromisoformat(str(a["ex_date"])[:10]), r))
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
    out: list[dict[str, Any]] = []
    for sym in sorted({s for s, _, _ in rows}):
        mine = sorted((d, r) for s, d, r in rows if s == sym)
        total = 1.0
        for _, r in mine:
            total *= r
        out.append({"symbol": sym, "date": dt.date(2018, 6, 1), "f": total})
        for d, r in mine:
            total /= r
            out.append({"symbol": sym, "date": d, "f": total})
    return pd.DataFrame(out, columns=["symbol", "date", "f"])


class HttpPoolSource:
    """`PoolSource` over market-data's routes: `/assets` (exchange and tradable filtered here), `/bars?symbols=`,
    `/corporate_actions` (split factors), `/news` (headlines are read into the classifier and dropped: never logged
    or kept). Shares outstanding come from the owner's file (`paths.shares_file`, `{SYMBOL: shares}`); a name that is
    not in it has an unknown float, which fails the selection's hard filter."""

    def __init__(self, s: Settings, md: HttpMarketData) -> None:
        self._md, self._c = md, md._c
        self._base = s.market_data.base_url
        self._shares_file = s.shares_file
        self._shares: dict[str, float] | None = None

    def _get(self, path: str, params: Mapping[str, Any]) -> dict[str, Any]:
        j = _get(self._c, self._base + path, params)
        if not isinstance(j, dict):
            raise SourceUnavailable("SOURCE_BAD_BODY", path)
        return j

    def _daily(self, symbols: Sequence[str], start: dt.date, end: dt.date, adjustment: str) -> pd.DataFrame:
        out: list[pd.DataFrame] = []
        for i in range(0, len(symbols), 200):
            j = self._get(
                "/bars",
                {
                    "symbols": ",".join(symbols[i : i + 200]),
                    "timeframe": "1Day",
                    "adjustment": adjustment,
                    "start": start.isoformat(),
                    "end": (end + dt.timedelta(days=1)).isoformat(),
                },
            )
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
        j = self._get("/assets", {"status": "active", "asset_class": "us_equity", "tradable": "true"})
        syms = sorted({str(a["symbol"]) for a in j.get("assets", []) if a.get("tradable") and str(a.get("exchange")) in EXCHANGES
                       and str(a["symbol"]).isalpha()})  # fmt: skip
        d = self._daily(syms, day, day, "raw")
        d = d[d.date == day]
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
        return d[d.date < before].tail(n).reset_index(drop=True)

    def split_factors(self, symbols: Sequence[str]) -> SplitFactors:
        rows: list[pd.DataFrame] = []
        for i in range(0, len(symbols), 50):
            token: str | None = None
            for _ in range(20):
                params: dict[str, Any] = {
                    "symbols": ",".join(symbols[i : i + 50]),
                    "start": "2018-06-01",
                    "end": (dt.datetime.now(ET).date() + dt.timedelta(days=30)).isoformat(),
                }
                if token:
                    params["page_token"] = token
                j = self._get("/corporate_actions", params)
                acts = j.get("corporate_actions") or {}
                rows.append(split_table(acts))
                token = j.get("next_page_token")
                if not token:
                    break
        tab = (
            pd.concat([r for r in rows if len(r)], ignore_index=True)
            if any(len(r) for r in rows)
            else pd.DataFrame(columns=["symbol", "date", "f"])
        )
        return SplitFactors(tab)

    def shares_outstanding(self, symbol: str, day: dt.date) -> float | None:
        if self._shares is None:
            try:
                raw = json.loads(self._shares_file.read_text(encoding="utf-8"))
                self._shares = {str(k): float(v) for k, v in raw.items() if isinstance(v, int | float) and v > 0}
            except (OSError, ValueError, AttributeError) as e:
                raise SourceUnavailable("SHARES_FILE_UNREADABLE", e.__class__.__name__) from e
        return self._shares.get(symbol)

    def headlines(self, symbols: Sequence[str], start: dt.datetime, end: dt.datetime) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {s: [] for s in symbols}
        for i in range(0, len(symbols), 50):
            token: str | None = None
            for _ in range(20):
                params: dict[str, Any] = {
                    "symbols": ",".join(symbols[i : i + 50]),
                    "start": to_utc_iso(start),
                    "end": to_utc_iso(end),
                    "limit": 50,
                }
                if token:
                    params["page_token"] = token
                j = self._get("/news", params)
                for n in j.get("news") or []:
                    for s in n.get("symbols", []):
                        if s in out and n.get("headline"):
                            out[s].append(str(n["headline"]))
                token = j.get("next_page_token")
                if not token:
                    break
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
    try:
        require_files(settings.state_dir, ("premarket.jsonl",))
    except JournalMissingError:
        pager.fire(
            f"gh:journal-missing:{day}",
            "Gap Hunter pool job refused to start: journal_missing",
            "The pool job's journal file is missing or empty. No pool was built. Run init-journal on a first start.",
            5,
        )
        return 2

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
