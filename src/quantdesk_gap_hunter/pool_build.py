# Ported from trading-lab-research@96b66c09 src/wt/scanner/pool.py and scripts/build_pool.py (scan_failure) and scripts/r3_run.py (ctx_for's columns); changes: data comes through a PoolSource, headlines are classified and dropped, no parquet, no baseline columns
"""The morning pool: every listed name that gapped, with the numbers the selection reads. Built at 09:25 from what is
known by then and nothing later, and saved as JSON for the session to read at the open.

All data arrives through a `PoolSource` (market-data). A source that cannot answer raises `SourceUnavailable`, the
build stops, no pool is saved, and the session takes no entry (fail closed). Nothing here reads a file, the clock or
the network.
"""

from __future__ import annotations

import datetime as dt
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd
from quantdesk_core.clock import et, to_utc_iso
from quantdesk_core.errors import FailClosedError

from quantdesk_gap_hunter.scanner.catalyst import CatalystRules
from quantdesk_gap_hunter.scanner.checklist import (
    atr14,
    former_runner,
    overhead_levels,
    pm_consolidation,
    trend,
    window_ok,
)
from quantdesk_gap_hunter.scanner.corpactions import SplitFactors, suspect_split
from quantdesk_gap_hunter.scanner.quality import bar_counts
from quantdesk_gap_hunter.signals.bars import PM_OPEN, resample_clock
from quantdesk_gap_hunter.signals.patterns import pm_pattern

SPLIT_CHECK_HI, SPLIT_CHECK_LO = 0.90, -0.25
SCAN_FAILURES = ("the universe is empty (no symbol had a prior-day bar)", "no symbol had a pre-market bar")
# the columns of a pool row: everything the selection and the entry rules read, and no headline
ROW_COLUMNS = (
    "date", "symbol", "price_0925", "prev_close_raw", "prev_close_adj", "gap_pct", "pm_volume", "pm_dollar_vol", "pm_high",
    "pm_low", "pm_bars", "rvol_pm", "float_shares", "catalyst_status", "catalyst_category", "catalyst_score",
    "headlines_n", "trend_ok", "hist_bars", "atr14", "window_ok", "window_room", "pm_consolidation", "pm_pattern",
    "pm_pattern_trigger", "pm_pattern_stop", "former_runner", "suspect_split", "overhead_levels", "chart_ok",
)  # fmt: skip


class SourceUnavailable(FailClosedError):
    """market-data cannot give what the pool build needs (an endpoint it does not expose, or a failed read)."""


class PoolSource(Protocol):
    def prior_closes(self, day: dt.date) -> pd.Series: ...  # symbol -> raw close, listed common stocks that traded
    def bars(self, symbols: Sequence[str], start: dt.datetime, end: dt.datetime) -> pd.DataFrame: ...  # 1-minute, SIP
    def premarket_volumes(
        self, symbols: Sequence[str], days: Sequence[dt.date]
    ) -> pd.DataFrame: ...  # symbol, date, pm_volume
    def daily_history(
        self, symbol: str, before: dt.date, n: int
    ) -> pd.DataFrame: ...  # raw daily: symbol,date,o,h,l,c,v
    def split_factors(self, symbols: Sequence[str]) -> SplitFactors: ...
    def shares_outstanding(self, symbol: str, day: dt.date) -> float | None: ...
    def headlines(self, symbols: Sequence[str], start: dt.datetime, end: dt.datetime) -> dict[str, list[str]]: ...


@dataclass
class PoolConfig:
    price_band: tuple[float, float] = (1.00, 30.00)
    gap_min_pct: float = 4.0
    prefilter_prev_close: tuple[float, float] = (0.05, 1000.0)
    snapshot: tuple[str, str] = ("09:00", "09:25")
    rvol_lookback: int = 20
    daily_lookback: int = 300


@dataclass
class PoolStats:
    universe: int = 0
    snapshot_symbols: int = 0
    split_checked: int = 0
    kept: int = 0
    float_unknown: int = 0
    in_band: int = 0
    snap_bars: int = 0
    snap_iex_bars: int = 0
    snap_dup_bars: int = 0
    snap_zero_vol_bars: int = 0
    notes: list[str] = field(default_factory=list)


def scan_failure(stats: PoolStats) -> str | None:
    """Why a pool's own counts say its scan failed, or None. A real universe with nothing kept is a legitimate day."""
    if stats.universe == 0:
        return SCAN_FAILURES[0]
    if stats.snapshot_symbols == 0:
        return SCAN_FAILURES[1]
    return None


def last_print(snap: pd.DataFrame) -> pd.Series:
    """symbol -> close of the last bar starting before 09:25 (bars are stamped at their start)."""
    if snap.empty:
        return pd.Series(dtype=float)
    return snap.sort_values("t").groupby("symbol").c.last()


def build_day(
    d: dt.date,
    p: dt.date,
    source: PoolSource,
    rules: CatalystRules,
    prev_sessions: list[dt.date],
    cfg: PoolConfig | None = None,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], PoolStats]:
    """(pool rows, pre-market bars by symbol, stats) for session `d` with prior session `p`."""
    cfg = cfg or PoolConfig()
    st = PoolStats()
    prev = source.prior_closes(p)
    prev = prev[prev.between(*cfg.prefilter_prev_close)]
    st.universe = len(prev)
    lo, hi = et(d, cfg.snapshot[0]), et(d, cfg.snapshot[1])
    snap = source.bars(sorted(prev.index), lo, hi)
    snap = snap[snap.t < pd.Timestamp(hi)] if len(snap) else snap
    px = last_print(snap)
    st.snapshot_symbols = len(px)
    for k, v in bar_counts(snap).items():
        setattr(st, k, v)
    px = px[px.between(*cfg.price_band)]
    st.in_band = len(px)
    raw_gap = px / prev.reindex(px.index) - 1
    need = sorted(raw_gap[(raw_gap >= SPLIT_CHECK_HI) | (raw_gap <= SPLIT_CHECK_LO)].index)
    splits = source.split_factors(need) if need else SplitFactors()
    st.split_checked = len(need)
    adj_prev = pd.Series({s: splits.adjusted_prev_close(s, p, d, float(prev[s])) for s in px.index}, dtype=float)
    gap = 100 * (px / adj_prev - 1)
    keep = sorted(gap[gap > cfg.gap_min_pct].index)
    st.kept = len(keep)
    if not keep:
        return [], {}, st
    pmb = source.bars(keep, et(d, "04:00"), hi)
    pmb = pmb[pmb.t < pd.Timestamp(hi)] if len(pmb) else pmb
    base_days = prev_sessions[-cfg.rvol_lookback :]
    base = source.premarket_volumes(keep, base_days)
    news = source.headlines(keep, et(p, "16:00"), hi)
    rows: list[dict[str, Any]] = []
    for s in keep:
        g = pmb[pmb.symbol == s].sort_values("t").reset_index(drop=True) if len(pmb) else pd.DataFrame()
        pm_vol = float(g.v.sum()) if len(g) else 0.0
        pm_dv = float((g.c * g.v).sum()) if len(g) else 0.0
        b = base[base.symbol == s].pm_volume.tolist() if len(base) else []
        med = statistics.median(b) if b else 0.0
        rvol = pm_vol / max(med, 1000.0)
        hist = source.daily_history(s, d, cfg.daily_lookback)
        hadj = splits.adjust_asof(hist, d)
        tr_ = trend(hadj)
        atr = atr14(hadj)
        levels = overhead_levels(hadj)
        price = float(px[s])
        win_ok, room = window_ok(price, levels, atr)
        sus = suspect_split(hadj)
        fr = former_runner(hadj)
        pm5 = resample_clock(g, 5, anchor=PM_OPEN)[0] if len(g) else pd.DataFrame()
        pat = pm_pattern(pm5[["o", "h", "l", "c", "v"]].reset_index(drop=True), price) if len(pm5) >= 5 else None
        cons = pm_consolidation(g)
        hl = news.get(s, [])
        status, cat, score = rules.best(hl)
        fl = source.shares_outstanding(s, d)
        if fl is None:
            st.float_unknown += 1
        rows.append({
            "date": d.isoformat(), "symbol": s, "price_0925": price, "prev_close_raw": float(prev[s]),
            "prev_close_adj": float(adj_prev[s]), "gap_pct": float(gap[s]), "pm_volume": pm_vol, "pm_dollar_vol": pm_dv,
            "pm_high": float(g.h.max()) if len(g) else None, "pm_low": float(g.l.min()) if len(g) else None,
            "pm_bars": len(g), "rvol_pm": rvol, "float_shares": fl, "catalyst_status": status,
            "catalyst_category": cat, "catalyst_score": score, "headlines_n": len(hl),
            "trend_ok": bool(tr_.ok) if tr_ else False, "hist_bars": len(hadj), "atr14": atr, "window_ok": bool(win_ok),
            "window_room": room, "pm_consolidation": bool(cons), "pm_pattern": pat.kind if pat else None,
            "pm_pattern_trigger": pat.trigger if pat else None, "pm_pattern_stop": pat.stop if pat else None,
            "former_runner": bool(fr), "suspect_split": bool(sus),
            "overhead_levels": [float(x) for x in levels if x > price][:20],
            "chart_ok": bool(tr_ is not None and tr_.ok and win_ok and cons and not sus),
        })  # fmt: skip
    pm_by: dict[str, list[dict[str, Any]]] = {}
    if len(pmb):
        for s, g in pmb.groupby("symbol"):
            pm_by[str(s)] = [
                {"t": to_utc_iso(pd.Timestamp(r.t).to_pydatetime()), "o": float(r.o), "h": float(r.h), "l": float(r.l),
                 "c": float(r.c), "v": float(r.v)}
                for r in g.sort_values("t").itertuples()
            ]  # fmt: skip
    return [_clean(r) for r in rows], pm_by, st


def _clean(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ROW_COLUMNS:
        v = row.get(k)
        if isinstance(v, float | np.floating) and not np.isfinite(v):
            v = None
        out[k] = v
    return out


def pool_document(
    d: dt.date, rows: list[dict[str, Any]], pm_by: dict[str, list[dict[str, Any]]], stats: PoolStats
) -> dict[str, Any]:
    """The JSON the session reads: the pool, its pre-market bars, the funnel numbers and the build's counts."""
    import yaml

    from quantdesk_gap_hunter.config import package_file

    funnel = yaml.safe_load(package_file("funnel.yaml").read_text(encoding="utf-8"))
    return {"pool": {"day": d.isoformat(), "rows": rows, "pm_bars": pm_by}, "funnel": funnel, "stats": asdict(stats)}
