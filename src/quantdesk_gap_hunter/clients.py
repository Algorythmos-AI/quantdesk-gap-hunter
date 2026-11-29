"""HTTP clients for market-data and for execution's read-only state. Redirects are refused; every request has a
timeout; a stock request always names the SIP feed and a reply that names another feed is refused.

The response shapes below are what this engine assumes of market-data's and execution's internal APIs (WAVE2); the
paths are configuration. They are parsed in this one module, so a different shape is a change here only.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

import httpx
import pandas as pd
from quantdesk_core.clock import to_utc_iso
from quantdesk_core.errors import FailClosedError

from quantdesk_gap_hunter import view as viewmod
from quantdesk_gap_hunter.config import Settings
from quantdesk_gap_hunter.intents import ExecClient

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


def _get_h(
    client: httpx.Client, url: str, params: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], Mapping[str, str]]:
    """`_get`, with the response headers (the feed stamp)."""
    try:
        r = client.get(url, params=dict(params or {}))
    except httpx.HTTPError as e:
        raise DataError("DATA_TRANSPORT", e.__class__.__name__) from e
    if r.status_code != 200:
        raise DataError("DATA_STATUS", str(r.status_code))
    try:
        j = r.json()
    except ValueError as e:
        raise DataError("DATA_BAD_BODY") from e
    if not isinstance(j, dict):
        raise DataError("DATA_BAD_BODY")
    return j, {k.lower(): v for k, v in r.headers.items()}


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
        """`GET /bars?symbols=` (every page read there). The answer must be stamped `x-qd-feed: sip` and its quality ok."""
        frames: dict[str, pd.DataFrame] = {}
        for i in range(0, len(symbols), BAR_CHUNK):
            params = {
                "symbols": ",".join(symbols[i : i + BAR_CHUNK]),
                "timeframe": "1Min",
                "adjustment": "raw",
                "start": to_utc_iso(start),
                "end": to_utc_iso(end),
            }
            j, headers = _get_h(self._c, self._url("bars_path"), params)
            if headers.get("x-qd-feed") != STOCK_FEED or str(j.get("feed", STOCK_FEED)) != STOCK_FEED:
                raise DataError("DATA_FEED", "bars that are not from the consolidated tape")
            if not (j.get("quality") or {}).get("ok", True):
                raise DataError("DATA_QUALITY", ",".join((j.get("quality") or {}).get("codes", [])))
            for sym, rows in (j.get("bars") or {}).items():
                df = pd.DataFrame(rows)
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
    """Execution's `GET /v1/state/{engine}` plus `GET /v1/intents/{id}` for the intents the engine is following.
    Terminal answers are kept (they never change), so a poll asks only about what is still moving. No state, no
    trust: a failed read is `ok=False`."""

    def __init__(self, s: Settings, client: ExecClient) -> None:
        self._engine = s.engine
        self._c = client
        self._done: dict[str, dict[str, Any]] = {}

    def read(self, now: dt.datetime, intent_ids: Sequence[str] = ()) -> viewmod.EngineView:
        state = self._c.get(f"/v1/state/{self._engine}")
        if not isinstance(state, dict):
            return viewmod.EngineView(as_of=now, ok=False)
        docs: list[dict[str, Any]] = []
        for iid in intent_ids:
            doc = self._done.get(iid)
            if doc is None:
                got = self._c.get(f"/v1/intents/{iid}")
                if not isinstance(got, dict):
                    continue  # unknown to the gateway (not yet sent, or lost): no order is invented for it
                doc = got
                legs = doc.get("legs", [])
                settled = doc.get("state") in ("closed", "aborted", "done") or doc.get("status") == "refused"
                if settled and all(_leg_done(leg) for leg in legs):
                    self._done[iid] = doc  # an `absent` entry is never cached: a late fill reopens it
            docs.append(doc)
        return viewmod.build_exec(state, docs, now)

    def close(self) -> None:
        self._c.close()


def _leg_done(leg: Mapping[str, Any]) -> bool:
    if str(leg.get("state")) == "oto_leg":
        return str(leg.get("broker_status")) in viewmod.BROKER_DONE or str(leg.get("broker_status")) == "filled"
    return str(leg.get("state")) in _TERMINAL_LEGS


_TERMINAL_LEGS = frozenset(
    {"filled", "canceled", "expired", "rejected", "refused"}
)  # not "absent": a late fill reopens it
