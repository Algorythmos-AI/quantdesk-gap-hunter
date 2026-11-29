# Ported from trading-lab-research@96b66c09 src/wt/risk/virtual_account.py; changes: the engine's budget book only; latch resets name a QD record; no registry lookup
"""The engine's budget book: virtual equity and settled cash that size a proposal, the loss latch and trade counts. The gateway sizes against the real account; this book only caps what the engine proposes."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

STOP_RULE_PREFIX = "stop rule "
RECORD_ID = re.compile(r"\bQD-DEC-\d{4}\b")


def _fsync_dir(d: Path) -> None:
    try:
        fd = os.open(d, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _durable_write(path: Path, text: str) -> None:
    """Temp file, fsync, rename, fsync the directory: after this returns the new content survives a power cut."""
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _mark_latched(sentinel: Path, reason: str) -> None:
    """Create the sentinel first as an empty file (a directory entry, no data blocks, so it still succeeds on a full
    disk), make that durable, then try to record the reason in it. Only the file's existence is load-bearing."""
    if not sentinel.exists():  # an existing one already latches (and may not be writable: leave it)
        fd = os.open(sentinel, os.O_CREAT | os.O_WRONLY, 0o644)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_dir(sentinel.parent)
    try:
        _durable_write(sentinel, reason)
    except OSError:
        pass  # the empty sentinel already latches; the reason is a nicety


class StateError(RuntimeError):
    """The account state can't be trusted (corrupt file, or a latch sentinel without its account)."""


@dataclass
class VirtualAccount:
    start_equity: float = 600.0
    equity: float = 600.0
    settled_cash: float = 600.0
    unsettled: list[Any] = field(default_factory=list)  # [(settle_date_iso, amount)]
    high_water: float = 600.0
    latched: bool = False
    latch_reason: str = ""
    day_pnl: dict[str, float] = field(default_factory=dict)  # date -> pnl
    trades_by_day: dict[str, int] = field(default_factory=dict)  # date -> entries (counted on first fill)
    counted_entries: list[str] = field(default_factory=list)  # trade ids already counted
    recorded_trades: list[str] = field(default_factory=list)  # trade ids already booked
    latch_history: list[dict[str, Any]] = field(default_factory=list)  # [{at, reason, reset_by}]

    def roll(self, today: dt.date) -> None:
        keep = []
        for d, amt in self.unsettled:
            if dt.date.fromisoformat(d) <= today:
                self.settled_cash += amt
            else:
                keep.append((d, amt))
        self.unsettled = keep

    def count_entry(self, today: dt.date, trade_id: str) -> bool:
        """Count a trade against the day on its first fill. Returns False if it was already counted."""
        if trade_id in self.counted_entries:
            return False
        self.counted_entries.append(trade_id)
        k = today.isoformat()
        self.trades_by_day[k] = self.trades_by_day.get(k, 0) + 1
        return True

    def record_round_trip(
        self, today: dt.date, next_session: dt.date, cost: float, proceeds: float, trade_id: str | None = None
    ) -> bool:
        """Book a completed trade once. Returns False (and changes nothing) if trade_id was already booked."""
        if trade_id is not None:
            if trade_id in self.recorded_trades:
                return False
            self.recorded_trades.append(trade_id)
            self.count_entry(today, trade_id)
        else:
            k = today.isoformat()
            self.trades_by_day[k] = self.trades_by_day.get(k, 0) + 1
        pnl = proceeds - cost
        self.settled_cash -= cost  # bought with settled cash
        self.unsettled.append((next_session.isoformat(), proceeds))  # T+1 settlement
        self.equity += pnl
        self.high_water = max(self.high_water, self.equity)
        k = today.isoformat()
        self.day_pnl[k] = self.day_pnl.get(k, 0.0) + pnl
        self.check_limits(today)
        return True

    def check_limits(self, today: dt.date) -> None:
        k = today.isoformat()
        if self.day_pnl.get(k, 0.0) <= -0.02 * self.equity:
            self.latch("daily loss limit -2%")
        week = sum(v for d, v in self.day_pnl.items() if (today - dt.date.fromisoformat(d)).days < 7)
        if week <= -0.04 * self.equity:
            self.latch("weekly loss limit -4%")
        if self.equity <= 0.90 * self.high_water:
            self.latch("drawdown -10% from high-water mark")

    def latch(self, why: str) -> None:
        if not self.latched:
            self.latched, self.latch_reason = True, why

    @staticmethod
    def sentinel(path: Path) -> Path:
        return path.with_suffix(path.suffix + ".latch")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        s = self.sentinel(path)
        if self.latched:
            _mark_latched(s, self.latch_reason or "latched")
        _durable_write(path, json.dumps(asdict(self), indent=1))
        if not self.latched and s.exists():
            s.unlink()
            _fsync_dir(path.parent)

    @classmethod
    def load(cls, path: Path, start_equity: float = 600.0) -> VirtualAccount:
        if path.exists():
            try:
                raw: dict[str, Any] = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError) as e:
                raise StateError(f"{path.name} is unreadable ({e.__class__.__name__}); refusing to arm") from e
            known = {f.name for f in fields(cls)}
            va = cls(**{k: v for k, v in raw.items() if k in known})
            if cls.sentinel(path).exists() and not va.latched:
                raise StateError(f"{path.name} says unlatched but its latch sentinel exists; refusing to arm")
            return va
        if cls.sentinel(path).exists():
            raise StateError(f"{path.name} is missing but the account was latched; refusing to arm")
        return cls(start_equity, start_equity, start_equity, high_water=start_equity)


class NotLatched(RuntimeError):
    """reset_latch was asked to clear a latch that isn't set (nothing is recorded)."""


def reset_latch(path: Path, reason: str, by: str = "owner") -> VirtualAccount:
    """The only way to clear a latch (`make reset-latch REASON=...`). Keeps a history of every reset. Raises
    NotLatched, recording nothing, when neither the account nor its sentinel says latched."""
    if not reason.strip():
        raise ValueError("a reason is required to reset the latch")
    s = VirtualAccount.sentinel(path)
    try:
        va = VirtualAccount.load(path)
    except StateError:
        if not path.exists():
            raise StateError(
                f"{path.name} is missing while latched: restore it from the backup before resetting, "
                "or the account's history and P&L would start again from zero"
            ) from None
        try:
            raw = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            raise StateError(
                f"{path.name} is unreadable ({e.__class__.__name__}): restore it from the backup before resetting"
            ) from None
        known = {f.name for f in fields(VirtualAccount)}
        va = (
            VirtualAccount(**{k: v for k, v in raw.items() if k in known})
            if isinstance(raw, dict)
            else VirtualAccount()
        )
    if not va.latched and not s.exists():
        raise NotLatched("the account is not latched: nothing to reset")
    why = va.latch_reason
    if not why and s.exists():
        try:
            why = s.read_text().strip()[:200] or "latched (sentinel)"
        except OSError:
            why = "latched (sentinel)"
    if why.startswith(STOP_RULE_PREFIX):
        own = set(RECORD_ID.findall(why))  # the rule's own record, named in the latch
        named = set(RECORD_ID.findall(reason)) - own
        if not named:
            raise StateError(
                f"this latch is the pre-registered stop rule ({why}); only a new decision record clears "
                "it: name that record (QD-DEC-NNNN, not the rule's own) in the reason"
            )
    va.latch_history.append(
        {
            "at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "reason": why,
            "reset_by": by,
            "note": reason.strip()[:200],
        }
    )
    va.latched, va.latch_reason = False, ""
    va.save(path)
    return va
