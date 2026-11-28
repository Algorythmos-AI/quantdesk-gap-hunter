"""What the session loop talks to. Each is a narrow protocol with one production implementation here (HTTP to the
engine network) and, in the tests, a scripted double."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import pandas as pd

from quantdesk_gap_hunter import intents
from quantdesk_gap_hunter.view import EngineView


class MarketData(Protocol):
    """market-data's internal API. Stock data is the consolidated tape (SIP) only; nothing falls back."""

    def quote(self, symbol: str) -> tuple[float, float, pd.Timestamp] | None: ...
    def minute_bars(self, symbols: list[str], start: dt.datetime, end: dt.datetime) -> dict[str, pd.DataFrame]: ...
    def calendar(self, start: dt.date, end: dt.date) -> list[Mapping[str, Any]]: ...
    def reference_time(self) -> dt.datetime: ...
    def halted(self, symbol: str) -> bool: ...


class IntentSink(Protocol):
    def post(self, doc: Mapping[str, Any]) -> intents.Ack: ...


class StateSource(Protocol):
    def read(self, now: dt.datetime, intent_ids: Sequence[str] = ()) -> EngineView: ...


class Pager(Protocol):
    def fire(self, key: str, title: str, message: str, priority: int = 4) -> None: ...
    def resolve(self, key: str, title: str, message: str) -> None: ...


class Clock(Protocol):
    def now(self) -> dt.datetime: ...
    def sleep(self, seconds: float) -> None: ...


Sleep = Callable[[float], None]
