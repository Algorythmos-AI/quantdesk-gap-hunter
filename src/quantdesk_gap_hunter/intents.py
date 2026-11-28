"""Order intents: building them (pure), keeping them (an fsynced outbox) and posting them (HTTP, idempotent).

An intent is the engine's whole contact with the broker. Its id is derived from its terms (quantdesk_core.ids), so
posting the same decision twice sends the same id and the gateway answers it once. The engine persists an intent
before it posts it and, after a timeout or a restart, posts the identical document again, never a rebuilt one with
a fresh timestamp (a rebuilt entry is a second order).

`qty` in an intent is a proposal. The gateway sizes against the real account and `risk.max_loss_usd` is binding.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx
from quantdesk_core import contracts, ids
from quantdesk_core.clock import to_utc_iso
from quantdesk_core.ledger import CHAIN_KEY, LedgerWriteError, append, read

ACCEPTED: Final = "accepted"
REFUSED: Final = "refused"
UNKNOWN: Final = "unknown"
DUPLICATE: Final = "duplicate"
_REASON: Final = re.compile(r"[A-Z0-9_]{2,32}")


@dataclass(frozen=True)
class Draft:
    """One order the engine wants, before it has an id. Everything an intent's terms need, and nothing else."""

    kind: str  # entry | protect | exit | flatten
    symbol: str
    side: str  # buy | sell
    qty: int
    order_type: str  # limit | stop_limit | stop | market
    limit_price: float | None
    stop_price: float | None
    tif: str
    ttl_s: int | None
    protection: tuple[float, float | None] | None  # (stop_price, stop_limit_price) of an entry's stop leg
    max_loss_usd: float
    decision_price: float
    decision_ts: dt.datetime  # the bar or poll time the decision was made for; never the wall clock
    reason_code: str  # [A-Z0-9_]{2,32}
    plan_id: str = ""  # the engine's own bookkeeping: not part of the document
    role: str = ""  # entry | stop | partial | exit


def _px(x: float | None, places: int = 2) -> float | None:
    return None if x is None else round(float(x), places)


def build(draft: Draft, engine: str, account_ref: str, session: dt.date, created_at: dt.datetime) -> dict[str, Any]:
    """The intent document for a draft, validated against the contract. Raises ContractError when it is not valid."""
    doc: dict[str, Any] = {
        "schema": "quantdesk/intent@1",
        "engine": engine,
        "account_ref": account_ref,
        "asset_class": "stock",
        "symbol": draft.symbol,
        "occ": None,
        "side": draft.side,
        "kind": draft.kind,
        "order": {
            "type": draft.order_type,
            "limit_price": _px(draft.limit_price),
            "stop_price": _px(draft.stop_price),
            "tif": draft.tif,
            "ttl_s": draft.ttl_s,
        },
        "qty": int(draft.qty),
        "protection": None
        if draft.protection is None
        else {"stop_price": _px(draft.protection[0]), "stop_limit_price": _px(draft.protection[1])},
        "risk": {
            "max_loss_usd": round(float(draft.max_loss_usd), 2),
            "decision_price": _px(draft.decision_price, 4),
            "decision_ts": to_utc_iso(draft.decision_ts),
        },
        "reason_code": draft.reason_code,
        "created_at": to_utc_iso(created_at),
    }
    doc["intent_id"] = ids.intent_id(engine, session, ids.canonical_json(ids.intent_terms(doc)))
    contracts.validate("intent", doc)
    return doc


@dataclass(frozen=True)
class Ack:
    outcome: str  # accepted | duplicate | refused | unknown
    reason: str = ""  # a closed code when the gateway gave one

    @property
    def settled(self) -> bool:
        """The gateway has answered for good: no need to post again."""
        return self.outcome in (ACCEPTED, DUPLICATE, REFUSED)

    @property
    def took(self) -> bool:
        return self.outcome in (ACCEPTED, DUPLICATE)


class IntentClient:
    """POST /v1/intents on execution's per-engine unix socket (the socket is the engine's identity; the engine holds
    no credential). A refusal is a 200 with `status: refused` and codes; a 4xx means the request itself was
    malformed. Redirects are refused; a timeout is `unknown`, never a refusal."""

    def __init__(
        self,
        base_url: str,
        path: str,
        timeout_s: float,
        socket_path: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = base_url.rstrip("/") + path
        self._hb = base_url.rstrip("/") + "/v1/heartbeat"
        if transport is None and socket_path:
            transport = httpx.HTTPTransport(uds=socket_path)
        self._client = httpx.Client(timeout=timeout_s, follow_redirects=False, transport=transport)

    def post(self, doc: Mapping[str, Any]) -> Ack:
        try:
            r = self._client.post(self._url, json=dict(doc))
        except httpx.HTTPError:
            return Ack(UNKNOWN, "TRANSPORT")
        if r.status_code == 200:
            try:
                body = r.json()
            except ValueError:
                return Ack(UNKNOWN, "BAD_BODY")
            status = str(body.get("status", "")) if isinstance(body, dict) else ""
            codes = body.get("codes") if isinstance(body, dict) else None
            reason = str(codes[0]) if isinstance(codes, list) and codes and _REASON.fullmatch(str(codes[0])) else ""
            if status in (ACCEPTED, DUPLICATE):
                return Ack(status)
            if status == REFUSED:
                return Ack(REFUSED, reason or "REFUSED")
            return Ack(UNKNOWN, "BAD_STATUS")
        if r.status_code == 409:
            return Ack(DUPLICATE)
        if 400 <= r.status_code < 500:
            return Ack(REFUSED, _reason(r))
        return Ack(UNKNOWN, f"HTTP_{r.status_code}")

    def heartbeat(self) -> bool:
        """Tell the gateway this engine is alive; a lost heartbeat cancels the engine's entries there."""
        try:
            return self._client.post(self._hb, json={}).status_code == 200
        except httpx.HTTPError:
            return False

    def close(self) -> None:
        self._client.close()


def _reason(r: httpx.Response) -> str:
    try:
        body = r.json()
        code = str(body.get("reason_code", "")) if isinstance(body, dict) else ""
    except ValueError:
        code = ""
    return code if _REASON.fullmatch(code) else f"HTTP_{r.status_code}"


class Outbox:
    """The intents this engine has built, in a hash-chained fsynced file, and what the gateway said to each.

    `record` before `post`; `settle` after. `pending` is what a restart must post again. A write failure raises
    LedgerWriteError: the caller does not post an entry it could not record."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def record(self, doc: Mapping[str, Any]) -> None:
        append(self.path, {"event": "intent", "doc": dict(doc)})

    def settle(self, intent_id: str, ack: Ack, at: dt.datetime) -> None:
        append(
            self.path,
            {
                "event": "ack",
                "intent_id": intent_id,
                "outcome": ack.outcome,
                "reason": ack.reason,
                "at": to_utc_iso(at),
            },
        )

    def rows(self) -> list[dict[str, Any]]:
        out = read(self.path)
        for r in out:
            r.pop(CHAIN_KEY, None)
        return out

    def pending(self) -> list[dict[str, Any]]:
        """Intent documents with no settled answer yet, oldest first."""
        docs: dict[str, dict[str, Any]] = {}
        for r in self.rows():
            if r["event"] == "intent":
                docs[str(r["doc"]["intent_id"])] = r["doc"]
            elif r["event"] == "ack" and r["outcome"] in (ACCEPTED, DUPLICATE, REFUSED):
                docs.pop(str(r["intent_id"]), None)
        return list(docs.values())


def still_valid(doc: Mapping[str, Any], now: dt.datetime) -> bool:
    """A pending intent may be posted again only while its own life has not run out (a stale entry is dropped)."""
    created = dt.datetime.fromisoformat(str(doc["created_at"]))
    ttl = doc["order"]["ttl_s"]
    life = dt.timedelta(seconds=int(ttl) if ttl is not None else 120)
    return now <= created + life


__all__ = ["Ack", "Draft", "IntentClient", "LedgerWriteError", "Outbox", "build", "still_valid"]
