"""HTTP clients for market-data and for execution's read-only state. Redirects are refused; every request has a
timeout; a stock request always names the SIP feed and a reply that names another feed is refused.

The response shapes below are what this engine assumes of market-data's and execution's internal APIs (WAVE2); the
paths are configuration. They are parsed in this one module, so a different shape is a change here only.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import Any

import httpx
import pandas as pd
from quantdesk_core import contracts
from quantdesk_core.clock import to_utc_iso
from quantdesk_core.errors import FailClosedError

from quantdesk_gap_hunter import view as viewmod
from quantdesk_gap_hunter.config import Settings

STOCK_FEED = "sip"
BAR_PAGES = 20
BAR_CHUNK = 200


class DataError(FailClosedError):
    """A reply the engine will not use: another feed, a malformed body, or an error status."""


def _get(client: httpx.Client, url: str, params: Mapping[str, Any] | None = None) -> Any:
    try:
        r = client.get(url, params=dict(params or {}))
    except httpx.HTTPError as e:
        raise DataError("DATA_TRANSPORT", e.__class__.__name__) from e
    if r.status_code != 200:
        raise DataError("DATA_STATUS", str(r.status_code))
    try:
        return r.json()
    except ValueError as e:
        raise DataError("DATA_BAD_BODY") from e


class HttpMarketData:
    """market-data's internal API (docs/api.md in quantdesk-market-data): `usable: true` is the only "may enter"
    flag; a quote that is not usable is no quote, so it blocks an entry and prices no exit."""

    def __init__(self, s: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self._base = s.market_data.base_url
        self._paths = dict(s.md_paths)
        self._c = httpx.Client(timeout=s.market_data.timeout_s, follow_redirects=False, transport=transport)

    def _url(self, key: str, **kw: str) -> str:
        return self._base + self._paths[key].format(**kw)

    def quote(self, symbol: str) -> tuple[float, float, pd.Timestamp] | None:
        j = _get(self._c, self._url("quote_path", symbol=symbol))
        if not isinstance(j, dict) or str(j.get("feed")) != STOCK_FEED:
            raise DataError("DATA_FEED", "a quote that is not from the consolidated tape")
        bid, ask, t = j.get("bid"), j.get("ask"), j.get("ts")
        if j.get("usable") is not True or not bid or not ask or t is None:
            return None
        bid, ask = float(bid), float(ask)
        if bid <= 0 or ask < bid:
            return None
        return bid, ask, pd.Timestamp(t)

    def minute_bars(self, symbols: list[str], start: dt.datetime, end: dt.datetime) -> dict[str, pd.DataFrame]:
        """One request per symbol (the API serves one). A reply whose quality is not ok is refused."""
        frames: dict[str, pd.DataFrame] = {}
        for sym in symbols:
            j = _get(
                self._c,
                self._url("bars_path"),
                {
                    "symbol": sym,
                    "timeframe": "1Min",
                    "adjustment": "raw",
                    "start": to_utc_iso(start),
                    "end": to_utc_iso(end),
                },
            )
            if not isinstance(j, dict) or str(j.get("feed")) != STOCK_FEED:
                raise DataError("DATA_FEED", "bars that are not from the consolidated tape")
            if not (j.get("quality") or {}).get("ok", False):
                raise DataError("DATA_QUALITY", ",".join((j.get("quality") or {}).get("codes", [])))
            df = pd.DataFrame(j.get("bars") or [])
            if len(df):
                df["t"] = pd.to_datetime(df.t, utc=True)
                frames[sym] = (
                    df[["t", "o", "h", "l", "c", "v"]]
                    .drop_duplicates("t", keep="last")
                    .sort_values("t")
                    .reset_index(drop=True)
                )
        return frames

    def calendar(self, start: dt.date, end: dt.date) -> list[Mapping[str, Any]]:
        j = _get(self._c, self._url("calendar_path"), {"start": start.isoformat(), "end": end.isoformat()})
        rows = j.get("sessions") if isinstance(j, dict) else None
        if not isinstance(rows, list):
            raise DataError("DATA_BAD_BODY", "calendar")
        out: list[Mapping[str, Any]] = []
        for r in rows:
            o, c = dt.datetime.fromisoformat(r["open"]), dt.datetime.fromisoformat(r["close"])
            out.append({"date": r["date"], "open": o.strftime("%H:%M"), "close": c.strftime("%H:%M")})
        return out

    def reference_time(self) -> dt.datetime:
        j = _get(self._c, self._url("health_path"))
        t = j.get("ts") if isinstance(j, dict) else None
        if not isinstance(t, str):
            raise DataError("DATA_BAD_BODY", "ts")
        return dt.datetime.fromisoformat(t)

    def halted(self, symbol: str) -> bool:
        j = _get(self._c, self._url("halt_path", symbol=symbol))
        return not (isinstance(j, dict) and j.get("state") == "trading")  # unknown is halted

    def close(self) -> None:
        self._c.close()


class HttpState:
    """Execution's read-only view of this engine: its entry of the `snapshot` document and its `order_event`s.
    Every document is checked against its contract; one that fails it makes the whole read `ok=False`."""

    def __init__(self, s: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self._engine = s.engine
        self._snap = s.state.base_url + s.snapshot_path
        self._events = s.state.base_url + s.events_path
        self._c = httpx.Client(timeout=s.state.timeout_s, follow_redirects=False, transport=transport)

    def read(self, now: dt.datetime) -> viewmod.EngineView:
        try:
            snap = _get(self._c, self._snap)
            contracts.validate("snapshot", snap)
            mine = next((e for e in snap["engines"] if e["engine"] == self._engine), None)
            evs = _get(self._c, self._events, {"engine": self._engine, "day": now.date().isoformat()})
            rows = evs.get("events") if isinstance(evs, dict) else evs
            if not isinstance(rows, list):
                raise DataError("DATA_BAD_BODY", "events")
            for ev in rows:
                contracts.validate("order_event", ev)
            return viewmod.build(mine, [e for e in rows if e["engine"] == self._engine], now, bool(snap["armed"]))
        except FailClosedError:
            return viewmod.EngineView(as_of=now, ok=False)

    def close(self) -> None:
        self._c.close()
