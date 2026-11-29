"""One order of the engine, from its entry to its close: the engine's memory between polls, one JSON file each.

A plan holds what the engine decided and the ids of the intents it sent for it. What the broker did (fills, a
position, a resting stop) is never stored here as fact: it is read from the gateway's view at each poll.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

ACTIVE_POSITION = ("in_position", "exiting")
TERMINAL = ("closed", "aborted")
TAG = "GH"  # the engine's tag in a trade id: <date>-GH-<symbol>-<attempt>


@dataclass
class Plan:
    date: str
    symbol: str
    qty: int  # the proposal: the gateway sizes on the account
    trigger: float
    limit: float
    stop: float  # where the protective stop should rest now
    attempt: int
    code: str = ""  # which entry rule the order belongs to: e1..e4
    signal_t: str = ""  # start of the bar the order was decided on
    expires: str = ""  # when this order's own life ends (one bar, or the rule's window)
    spread: float = 0.0  # the spread at the decision
    bv: str = ""  # the breakout-volume check the fill carries: "1m", "5m" or none
    stop0: float | None = None  # the stop at entry; None until the stop is first moved
    state: str = "entry_working"  # entry_working | in_position | exiting | closed | aborted
    sends: int = 0  # orders this plan has sent (an entry's keep-alive is not a new order)
    entry_intents: list[str] = field(default_factory=list)
    protect_intents: list[str] = field(default_factory=list)
    exit_intents: list[str] = field(default_factory=list)  # sells that leave the position (including partial)
    partial_intents: list[str] = field(default_factory=list)
    protect_prices: dict[str, float] = field(default_factory=dict)  # stop price each protect intent asked for
    cancel_entry: bool = False  # the rest of the entry is withdrawn: no keep-alive is sent
    filled_qty: int = 0
    avg_entry: float | None = None
    partial_qty: int = 0
    exit_fill_price: float | None = None
    exit_reason: str = ""
    entry_counted: bool = False
    recorded: bool = False
    origin: str = "entry"
    flat_polls: int = 0  # polls in a row that showed the position gone with no sell fill to explain it
    wt: dict[str, Any] = field(default_factory=dict)  # the exit's memory between bars
    log: list[Any] = field(default_factory=list)

    @property
    def trade_id(self) -> str:
        return f"{self.date}-{TAG}-{self.symbol}-{self.attempt}"

    @property
    def active(self) -> bool:
        return self.state not in TERMINAL

    @property
    def initial_stop(self) -> float:
        return self.stop if self.stop0 is None else self.stop0

    @property
    def all_intents(self) -> list[str]:
        return [*self.entry_intents, *self.protect_intents, *self.exit_intents]


def save(path: Path, p: Plan) -> None:
    """Atomic: temp file, fsync, rename. A failed save raises OSError (the caller turns entries off)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w") as fh:
        fh.write(json.dumps(asdict(p), indent=1, default=str))
        fh.flush()
        os.fsync(fh.fileno())
    tmp.replace(path)


def load(path: Path) -> Plan:
    raw: dict[str, Any] = json.loads(path.read_text())
    known = {f.name for f in fields(Plan)}
    return Plan(**{k: v for k, v in raw.items() if k in known})


class PlanStore:
    """One plan file per trade under `folder`. A failed save never stops an order: the plan lives on in memory and
    entries turn off, because a restart could no longer resume it."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.broken = False
        self.unreadable: list[str] = []

    def path(self, trade_id: str) -> Path:
        return self.folder / f"{trade_id}.json"

    def save(self, p: Plan) -> bool:
        try:
            save(self.path(p.trade_id), p)
        except OSError:
            self.broken = True
            return False
        return True

    def load_all(self) -> list[Plan]:
        out: list[Plan] = []
        for f in sorted(self.folder.glob("*.json")) if self.folder.exists() else []:
            try:
                out.append(load(f))
            except (OSError, ValueError, TypeError):
                self.unreadable.append(f.name)
                self.broken = True
        return out
