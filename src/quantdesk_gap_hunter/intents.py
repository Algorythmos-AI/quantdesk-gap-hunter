"""Order intents: building them (pure), keeping them (an fsynced outbox) and posting them (HTTP, idempotent).

An intent is the engine's whole contact with the broker. Its id is derived from its terms (quantdesk_core.ids), so
posting the same decision twice sends the same id and the gateway answers it once. The engine persists an intent
before it posts it and, after a timeout or a restart, posts the identical document again, never a rebuilt one with
a fresh timestamp (a rebuilt entry is a second order).

`qty` in an intent is a proposal. The gateway sizes against the real account and `risk.max_loss_usd` is binding.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import httpx
from pydantic import SecretStr
from quantdesk_core import contracts, ids
from quantdesk_core.clock import to_utc_iso
from quantdesk_core.ledger import CHAIN_KEY, LedgerWriteError, append, read
from quantdesk_core.publish import signed_headers

# Refusals of an exit, flatten or protect that pass: execution runs an identical re-post again.
PASSING_REFUSALS: Final = frozenset({"BROKER_UNREADABLE", "EXIT_FAILED", "LEASE_STORE_UNREACHABLE", "LEASE_EXPIRED",
                                     "LEASE_NOT_HELD", "LEASE_MISSING", "LEASE_FENCED"})  # fmt: skip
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
    target_intent_id: str | None = None  # kind cancel only: the intent whose working orders are cancelled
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
        "risk": {
            "max_loss_usd": round(float(draft.max_loss_usd), 2),
            "decision_price": _px(draft.decision_price, 4),
            "decision_ts": to_utc_iso(draft.decision_ts),
        },
        "reason_code": draft.reason_code,
        "created_at": to_utc_iso(created_at),
    }
    if draft.kind == "cancel":
        doc["target_intent_id"] = draft.target_intent_id
    else:
        doc["order"] = {
            "type": draft.order_type,
            "limit_price": _px(draft.limit_price),
            "stop_price": _px(draft.stop_price),
            "tif": draft.tif,
            "ttl_s": draft.ttl_s,
        }
        doc["qty"] = int(draft.qty)
        doc["protection"] = (
            None
            if draft.protection is None
            else {"stop_price": _px(draft.protection[0]), "stop_limit_price": _px(draft.protection[1])}
        )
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


class ExecClient:
    """execution's engine API (`docs/engine-api.md` there): one listener, every request HMAC-signed with core's
    signer (a POST signs its body, a GET the request line `GET <path>[?<query>]`). The key is the engine's own, read
    from `/run/secrets/qd_publish_key`; its id is configuration. Every request is signed at its own second, so a
    retry is never read as a replay. Redirects are refused; a timeout is `unknown`, never a refusal."""

    def __init__(
        self,
        base_url: str,
        key_id: str,
        key: SecretStr,
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._key_id, self._key, self._clock = key_id, key, clock
        self._last_ts = 0
        self._client = httpx.Client(timeout=timeout_s, follow_redirects=False, transport=transport)

    def _headers(self, what: bytes) -> dict[str, str]:
        ts = max(int(self._clock()), self._last_ts + 1)
        self._last_ts = ts
        return signed_headers(what, self._key_id, self._key, ts)

    def post(self, doc: Mapping[str, Any]) -> Ack:
        body = json.dumps(dict(doc), separators=(",", ":")).encode()
        try:
            r = self._client.post(self._base + "/v1/intents", content=body, headers=self._headers(body))
        except httpx.HTTPError:
            return Ack(UNKNOWN, "TRANSPORT")
        reason = _reason(r)
        status = _status(r)
        if r.status_code == 202:
            return Ack(ACCEPTED)
        if r.status_code == 200:
            return Ack(ACCEPTED, "ALREADY_PROTECTED") if status == "already_protected" else Ack(DUPLICATE)
        if r.status_code == 401:
            return Ack(UNKNOWN, reason)  # UNAUTHENTICATED or REPLAYED: never dropped, signed again at a later second
        if r.status_code == 503:
            return Ack(UNKNOWN, reason)  # OUTCOME_UNKNOWN: the same intent is posted again later, never a new one
        if r.status_code == 422 and doc.get("kind") in ("exit", "flatten", "protect") and reason in PASSING_REFUSALS:
            return Ack(UNKNOWN, reason)  # a passing reason: the gateway runs an identical re-post again
        if r.status_code in (400, 409, 422):
            return Ack(REFUSED, reason)
        return Ack(UNKNOWN, f"HTTP_{r.status_code}")

    def heartbeat(self) -> bool:
        """Tell the gateway this engine is alive (at least every 10 s); 30 s of silence is kill state 1."""
        body = b"{}"
        try:
            return (
                self._client.post(self._base + "/v1/heartbeat", content=body, headers=self._headers(body)).status_code
                == 200
            )
        except httpx.HTTPError:
            return False

    def get(self, path: str) -> Any | None:
        """A signed GET; None on any failure or non-200 (the caller treats it as an unread state)."""
        try:
            r = self._client.get(self._base + path, headers=self._headers(f"GET {path}".encode()))
            return r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            return None

    def close(self) -> None:
        self._client.close()


def _status(r: httpx.Response) -> str:
    try:
        body = r.json()
        return str(body.get("status", "")) if isinstance(body, dict) else ""
    except ValueError:
        return ""


def _reason(r: httpx.Response) -> str:
    try:
        body = r.json()
        codes = body.get("codes") if isinstance(body, dict) else None
        code = str(codes[0]) if isinstance(codes, list) and codes else ""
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
        out = read(self.path)  # a missing file raises: it never reads as an empty outbox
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
    ttl = (doc.get("order") or {}).get("ttl_s")
    life = dt.timedelta(seconds=int(ttl) if ttl is not None else 120)
    return now <= created + life


__all__ = ["Ack", "Draft", "ExecClient", "LedgerWriteError", "Outbox", "build", "still_valid"]
