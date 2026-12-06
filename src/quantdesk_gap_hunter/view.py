"""What this engine may know about the account: its own positions and the life of its own orders.

Execution owns the broker. The engine reads two documents it already has contracts for: the `snapshot` document
(positions with a "protected at broker" flag, working orders, the kill state) and the `order_event` stream for its
own intents. From them it derives, for each intent it sent, one status; and for each symbol, one position. It never
infers a fill from a bar and never adopts a position it did not open.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Final

# The broker's own words for an order that will not change again (kept as the broker gave them, M2).
BROKER_DONE: Final = frozenset({"canceled", "cancelled", "expired", "done_for_day", "replaced", "stopped"})
WORKING: Final = "working"
FILLED: Final = "filled"
CANCELLED: Final = "cancelled"
REJECTED: Final = "rejected"
UNRESOLVED: Final = "unresolved"
ABSENT: Final = "absent"  # execution could not find the entry; a late fill reopens it
TERMINAL: Final = frozenset({FILLED, CANCELLED, REJECTED})


@dataclass(frozen=True)
class OrderView:
    """One order of an intent as the gateway journaled it. An entry intent has two: its entry leg (`e`) and, once
    that is filled, its protective stop leg (`p`); a protect, exit or flatten intent has one."""

    intent_id: str
    leg: str  # e | p | x | f, or "" for an event that names no client order id yet
    status: str  # working | filled | cancelled | rejected | unresolved
    qty_filled: float = 0.0
    avg_price: float | None = None
    last_event: str = ""
    reason_code: str | None = None

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL


@dataclass(frozen=True)
class PositionView:
    symbol: str
    qty: float
    avg_price: float | None
    protected_at_broker: bool


@dataclass(frozen=True)
class EngineView:
    """The engine's read of the world at one poll. `orders` holds only intents the engine itself sent."""

    as_of: dt.datetime | None = None
    positions: Mapping[str, PositionView] = field(default_factory=dict)
    orders: Mapping[tuple[str, str], OrderView] = field(default_factory=dict)
    working_ids: frozenset[str] = frozenset()  # intent ids with a working order at the broker now
    kill_state: int = 0
    entries_off: tuple[str, ...] = ()  # pauses that end by themselves (ENTITLEMENT_LOST, PAGE_LOST)
    armed: bool = True
    latches: tuple[str, ...] = ()
    ok: bool = True  # False when the read failed: nothing below may be trusted

    def order(self, intent_id: str, leg: str) -> OrderView | None:
        """The order of `leg` of an intent; an intent with no leg named yet answers for its own leg."""
        return self.orders.get((intent_id, leg)) or self.orders.get((intent_id, ""))

    def position(self, symbol: str) -> PositionView | None:
        return self.positions.get(symbol)

    def qty(self, symbol: str) -> float:
        p = self.positions.get(symbol)
        return p.qty if p is not None else 0.0


def _intent_of(client_order_id: str) -> str:
    """`<intent_id>-<leg><seq>` to the intent id."""
    head, _, _ = client_order_id.rpartition("-")
    return head


_LEG: Final = re.compile(r"-([epxf])\d{1,3}$")


def derive_orders(events: Iterable[Mapping[str, Any]]) -> dict[tuple[str, str], OrderView]:
    """One OrderView per (intent, leg) from the order events, in the gateway's sequence order."""
    out: dict[tuple[str, str], OrderView] = {}
    for ev in sorted(events, key=lambda e: int(e.get("seq", 0))):
        iid = str(ev["intent_id"])
        cid = ev.get("client_order_id")
        m = _LEG.search(str(cid)) if cid else None
        leg = m.group(1) if m else ""
        prev = out.get((iid, leg))
        status = prev.status if prev is not None else WORKING
        filled = prev.qty_filled if prev is not None else 0.0
        avg = prev.avg_price if prev is not None else None
        name = str(ev.get("event"))
        qf = ev.get("qty_filled")
        if isinstance(qf, int | float) and not isinstance(qf, bool):
            filled = max(filled, float(qf))
        px = ev.get("avg_price")
        if isinstance(px, int | float) and not isinstance(px, bool) and px > 0:
            avg = float(px)
        bs = ev.get("broker_status")
        if name == "fill":
            status = FILLED
        elif name == "cancel_confirmed":
            status = CANCELLED
        elif name == "rejected":
            status = REJECTED
        elif name == "pending_unresolved":
            status = UNRESOLVED
        elif name == "resolved":
            if bs == "filled":
                status = FILLED
            elif bs in BROKER_DONE:
                status = CANCELLED
            elif bs == "rejected":
                status = REJECTED
            else:
                status = WORKING
        elif status == UNRESOLVED and name in (
            "intent_received",
            "sent",
            "broker_response",
            "partial_fill",
            "protected",
            "rerested",
        ):
            status = WORKING
        out[(iid, leg)] = OrderView(iid, leg, status, filled, avg, name, ev.get("reason_code"))
    return out


def build(
    snapshot_engine: Mapping[str, Any] | None,
    events: Iterable[Mapping[str, Any]],
    as_of: dt.datetime,
    armed: bool = True,
) -> EngineView:
    """The view from one engine's `snapshot` entry and its order events."""
    positions: dict[str, PositionView] = {}
    working: set[str] = set()
    kill = 0
    latches: tuple[str, ...] = ()
    if snapshot_engine is not None:
        kill = int(snapshot_engine.get("kill_state", 0))
        latches = tuple(str(x) for x in snapshot_engine.get("latches", []))
        for p in snapshot_engine.get("positions", []):
            if p.get("asset_class") != "stock":
                continue
            avg = p.get("avg_price")
            positions[str(p["symbol"])] = PositionView(
                str(p["symbol"]), float(p["qty"]), None if avg is None else float(avg), bool(p["protected_at_broker"])
            )
        for w in snapshot_engine.get("working_orders", []):
            working.add(_intent_of(str(w["client_order_id"])))
    return EngineView(
        as_of=as_of,
        positions=positions,
        orders=derive_orders(events),
        working_ids=frozenset(working),
        kill_state=kill,
        armed=armed,
        latches=latches,
        ok=snapshot_engine is not None,
    )


_EXEC_LEG: Final = {
    "filled": FILLED, "canceled": CANCELLED, "expired": CANCELLED, "absent": ABSENT,
    "rejected": REJECTED, "refused": REJECTED, "unknown": UNRESOLVED, "pending_unresolved": UNRESOLVED,
}  # fmt: skip
_KIND_LEG: Final = {"entry": "e", "protect": "p", "exit": "x", "flatten": "f"}


def _leg_status(leg: Mapping[str, Any]) -> str:
    state = str(leg.get("state"))
    if state == "oto_leg":  # the stop leg the broker names: its own broker status says how it ended
        bs = str(leg.get("broker_status") or "")
        return FILLED if bs == "filled" else CANCELLED if bs in BROKER_DONE else WORKING
    return _EXEC_LEG.get(state, WORKING)


def build_exec(state: Mapping[str, Any] | None, intents: Iterable[Mapping[str, Any]], as_of: dt.datetime) -> EngineView:
    """The view from execution's `GET /v1/state/{engine}` and the `GET /v1/intents/{id}` documents of this engine's
    own intents. Each intent lists the legs it caused; an entry also lists its OTO stop leg (no client order id).
    A missing state is `ok=False`."""
    if not isinstance(state, Mapping):
        return EngineView(as_of=as_of, ok=False)
    positions: dict[str, PositionView] = {}
    for p in state.get("positions", []):
        if p.get("asset_class") != "stock":
            continue
        avg = p.get("avg_price")
        positions[str(p["symbol"])] = PositionView(
            str(p["symbol"]), float(p["qty"]), None if avg is None else float(avg), bool(p.get("protected_at_broker"))
        )
    orders: dict[tuple[str, str], OrderView] = {}
    for doc in intents:
        iid = str(doc["intent_id"])
        kind = str(doc.get("kind"))
        legs = doc.get("legs", [])
        for leg in legs:
            m = _LEG.search(str(leg.get("client_order_id") or ""))
            letter = m.group(1) if m else _KIND_LEG.get(str(leg.get("kind")), "")
            px = leg.get("avg_price")
            orders[(iid, letter)] = OrderView(
                iid, letter, _leg_status(leg), float(leg.get("filled_qty") or 0.0),
                float(px) if isinstance(px, int | float) and px > 0 else None, str(leg.get("state")), None,
            )  # fmt: skip
        if not legs:  # sent nothing (yet): the answer it got, or "working"/"done" for a non-entry kind
            st = str(doc.get("state"))
            status = (
                REJECTED if doc.get("status") == "refused" else (CANCELLED if st in ("done", "aborted") else WORKING)
            )
            if kind != "entry" or status != WORKING:
                orders[(iid, _KIND_LEG.get(kind, ""))] = OrderView(
                    iid, _KIND_LEG.get(kind, ""), status, 0.0, None, st, None
                )
    kill = state.get("kill_state")
    kill_state = (
        1 if state.get("kill_unreadable") else (kill if isinstance(kill, int) and not isinstance(kill, bool) else 0)
    )
    return EngineView(
        as_of=as_of,
        positions=positions,
        orders=orders,
        working_ids=frozenset(),
        kill_state=kill_state,
        entries_off=tuple(str(x) for x in state.get("entries_off_codes", [])),
        armed=bool(state.get("armed", False)),
        latches=tuple(str(x) for x in state.get("disarmed_codes", [])),
        ok=True,
    )
