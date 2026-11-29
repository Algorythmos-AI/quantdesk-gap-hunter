"""The engine's journal: hash-chained, fsynced, written through quantdesk-core's ledger.

A row that cannot be written fails closed (H4): `append` returns False, `broken` stays set, and the decision code
turns entries off. Exits keep being managed; the row is not retried (the next poll's state is the record).
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from quantdesk_core import ledger
from quantdesk_core.clock import to_utc_iso


def plain(x: Any) -> Any:
    """`x` as a canonical-JSON value: times as ISO strings with an offset, numpy numbers as Python ones, NaN as null."""
    if x is None or isinstance(x, bool | str):
        return x
    if isinstance(x, pd.Timestamp | dt.datetime):
        return to_utc_iso(x.to_pydatetime() if isinstance(x, pd.Timestamp) else x)
    if isinstance(x, dt.date):
        return x.isoformat()
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer | int):
        return int(x)
    if isinstance(x, np.floating | float):
        f = float(x)
        return f if math.isfinite(f) else None
    if isinstance(x, Mapping):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple | set | frozenset):
        return [plain(v) for v in (sorted(x) if isinstance(x, set | frozenset) else x)]
    return repr(x)[:200]


class Journal:
    def __init__(self, path: Path, clock: Callable[[], dt.datetime]) -> None:
        self.path = path
        self.clock = clock
        self.broken = False

    def append(self, event: str, **kw: Any) -> bool:
        rec: dict[str, Any] = {"ts": to_utc_iso(self.clock()), "event": event, **plain(kw)}
        ident = kw.get("trade_id")
        if ident:
            rec["idem"] = f"{ident}:{event}"
        try:
            ledger.append(self.path, rec)  # a missing or empty file is refused: `init-journal` creates it, once
        except ledger.LedgerWriteError:
            self.broken = True
            return False
        return True

    def rows(self) -> list[dict[str, Any]]:
        """Every row, after the chain check. Raises LedgerChainError on a broken chain."""
        out = ledger.read(self.path)  # a missing file raises: it never reads as an empty journal
        for r in out:
            r.pop(ledger.CHAIN_KEY, None)
        return out

    def chain_problems(self) -> list[str]:
        return ledger.verify_chain(self.path) if self.path.exists() else ["journal file missing"]


class JournalMissingError(RuntimeError):
    """A journal or outbox file is missing or empty: the run does not start (a deleted or unmounted file is never
    silently recreated)."""


FILES = ("journal.jsonl", "intents.jsonl", "premarket.jsonl")


def init_files(root: Path, clock: Callable[[], dt.datetime]) -> list[Path]:
    """The one-time `init-journal` step: create each file with its genesis line. Refuses if any already exists."""
    made = []
    for name in FILES:
        path = root / name
        if path.exists():
            raise JournalMissingError(f"{name} already exists: nothing was created")
    for name in FILES:
        path = root / name
        ledger.create(path, {"ts": to_utc_iso(clock()), "event": "init", "engine": "gap_hunter"})
        made.append(path)
    return made


def require_files(root: Path, names: tuple[str, ...]) -> None:
    """Raise unless each named file exists and is not empty."""
    for name in names:
        f = root / name
        try:
            ok = f.is_file() and f.stat().st_size > 0
        except OSError:
            ok = False
        if not ok:
            raise JournalMissingError(name)
