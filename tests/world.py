"""A scripted world for session tests: a clock, a tape of recorded bars and quotes served as of the clock, and a
gateway that fills intents from the bars by the batch engine's rules and reports them as snapshot and order-event
documents. Test code only: nothing here ships in the image."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from quantdesk_core import contracts
from quantdesk_core.clock import ET, to_utc_iso

from quantdesk_gap_hunter import intents, view

MINUTE = dt.timedelta(minutes=1)
ENGINE = "gap_hunter"
ACCOUNT = "live-main"


def utc(t: Any) -> pd.Timestamp:
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


@dataclass
class Tape:
    bars: dict[str, pd.DataFrame]
    quotes: dict[str, pd.DataFrame] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for book in (self.bars, self.quotes):
            for sym, df in list(book.items()):
                d = df.copy()
                d["t"] = pd.to_datetime(d["t"], utc=True)
                book[sym] = d.sort_values("t").drop_duplicates("t").reset_index(drop=True)

    def closed(self, sym: str, start: Any, now: Any) -> pd.DataFrame:
        df = self.bars.get(sym)
        if df is None or not len(df):
            return pd.DataFrame(columns=["t", "o", "h", "l", "c", "v"])
        return df[(df.t >= utc(start)) & (df.t + MINUTE <= utc(now))].reset_index(drop=True)

    def quote_at(self, sym: str, now: Any) -> tuple[float, float, pd.Timestamp] | None:
        df = self.quotes.get(sym)
        if df is None or not len(df):
            return None
        seen = df[df.t <= utc(now)]
        if not len(seen):
            return None
        q = seen.iloc[-1]
        return float(q.bp), float(q.ap), pd.Timestamp(q.t)


class Crash(BaseException):
    """The process dies here (a BaseException: nothing in the engine may catch it)."""


@dataclass
class Ord:
    cid: str
    intent_id: str
    leg: str
    symbol: str
    side: str
    qty: int
    type: str
    limit: float | None
    stop: float | None
    created: pd.Timestamp
    expires: pd.Timestamp | None
    kind: str
    filled: int = 0
    notional: float = 0.0
    status: str = "working"
    triggered: bool = False

    @property
    def avg(self) -> float | None:
        return self.notional / self.filled if self.filled else None


class World:
    """Clock, tape and gateway in one place, so a test can drive a whole session and read what happened."""

    def __init__(
        self,
        tape: Tape,
        sessions: Mapping[dt.date, tuple[str, str]],
        start: dt.datetime,
        *,
        slip: float = 0.01,
        crash_at: dt.datetime | None = None,
        volume_frac: float = 0.10,
    ) -> None:
        self.tape, self.sessions, self.t = tape, dict(sessions), start
        self.slip, self.crash_at, self.volume_frac = slip, crash_at, volume_frac
        self.orders: dict[str, Ord] = {}
        self.docs: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.pos: dict[str, list[float]] = {}
        self.fills: list[dict[str, Any]] = []
        self.pages: list[tuple[str, str, str]] = []
        self.posts: list[dict[str, Any]] = []
        self.refusals: Callable[[dict[str, Any]], str | None] = lambda doc: None
        self.unknown_next = 0  # the next N posts time out without being received
        self.state_down = False
        self.kill_state = 0
        self.skew = 0.0
        self.done_through: dict[str, pd.Timestamp] = {}
        self.entry_bar: dict[str, Any] = {}
        self.hooks: list[Callable[[dt.datetime], None]] = []

    # ---- Clock ---------------------------------------------------------------------------------------------------------
    def now(self) -> dt.datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += dt.timedelta(seconds=max(float(seconds), 0.5))
        if self.crash_at is not None and self.t >= self.crash_at:
            raise Crash(self.t.isoformat())
        self.advance(self.t)
        for h in self.hooks:
            h(self.t)

    # ---- MarketData ----------------------------------------------------------------------------------------------------
    def quote(self, symbol: str) -> tuple[float, float, pd.Timestamp] | None:
        return self.tape.quote_at(symbol, self.t)

    def minute_bars(self, symbols: list[str], start: dt.datetime, end: dt.datetime) -> dict[str, pd.DataFrame]:
        return {s: df for s in symbols if len(df := self.tape.closed(s, start, self.t))}

    def calendar(self, start: dt.date, end: dt.date) -> list[Mapping[str, Any]]:
        return [
            {"date": d.isoformat(), "open": o, "close": c}
            for d, (o, c) in sorted(self.sessions.items())
            if start <= d <= end
        ]

    def reference_time(self) -> dt.datetime:
        return self.t - dt.timedelta(seconds=self.skew)

    def halted(self, symbol: str) -> bool:
        return False

    # ---- Pager ---------------------------------------------------------------------------------------------------------
    def fire(self, key: str, title: str, message: str, priority: int = 4) -> None:
        self.pages.append(("fire", key, title))

    def resolve(self, key: str, title: str, message: str) -> None:
        self.pages.append(("resolve", key, title))

    # ---- IntentSink ----------------------------------------------------------------------------------------------------
    def post(self, doc: Mapping[str, Any]) -> intents.Ack:
        d = dict(doc)
        self.posts.append(d)
        if self.unknown_next > 0:
            self.unknown_next -= 1
            return intents.Ack(intents.UNKNOWN, "TRANSPORT")
        iid = d["intent_id"]
        if iid in self.docs:
            return intents.Ack(intents.DUPLICATE)
        reason = self.refusals(d)
        if reason:
            return intents.Ack(intents.REFUSED, reason)
        contracts.validate("intent", d)
        self.docs[iid] = d
        now = utc(self.t)
        if d["kind"] == "cancel":
            for w in self.orders.values():
                if w.intent_id == d["target_intent_id"] and w.leg == "e" and w.status == "working":
                    self._end(w, "cancel_confirmed", "canceled")
            return intents.Ack(intents.ACCEPTED)
        o = d["order"]
        ttl = o["ttl_s"]
        leg = {"entry": "e", "protect": "p", "exit": "x", "flatten": "f"}[d["kind"]]
        if d["kind"] == "protect":
            for w in self.orders.values():
                if w.symbol == d["symbol"] and w.leg == "p" and w.status == "working":
                    self._end(w, "cancel_confirmed", "canceled")
        order = Ord(
            f"{iid}-{leg}0",
            iid,
            leg,
            d["symbol"],
            d["side"],
            d["qty"],
            o["type"],
            o["limit_price"],
            o["stop_price"],
            now,
            now + pd.Timedelta(seconds=ttl) if ttl else None,
            d["kind"],
        )
        self.orders[order.cid] = order
        self._event("intent_received", iid, None)
        self._event("sent", iid, order.cid)
        self._event("broker_response", iid, order.cid, status="accepted")
        self._try_marketable(order)
        return intents.Ack(intents.ACCEPTED)

    # ---- the gateway's books -------------------------------------------------------------------------------------------
    def _event(
        self,
        name: str,
        iid: str,
        cid: str | None,
        *,
        status: str | None = None,
        qty: float | None = None,
        avg: float | None = None,
        reason: str | None = None,
    ) -> None:
        self.events.append(
            {
                "schema": "quantdesk/order_event@1",
                "event": name,
                "seq": len(self.events),
                "intent_id": iid,
                "engine": ENGINE,
                "account_ref": ACCOUNT,
                "client_order_id": cid,
                "broker_order_id": None,
                "broker_status": status,
                "qty_filled": qty,
                "avg_price": avg,
                "reason_code": reason,
                "raw": None,
                "ts": to_utc_iso(self.t),
            }
        )

    def _end(self, o: Ord, event: str, status: str) -> None:
        o.status = "cancelled" if event != "fill" else "filled"
        self._event(event, o.intent_id, o.cid, status=status, qty=float(o.filled) if o.filled else None, avg=o.avg)

    def _held(self, sym: str) -> int:
        return int(self.pos[sym][0]) if sym in self.pos else 0

    def _fill(self, o: Ord, t: pd.Timestamp, price: float, qty: int, bar: Any = None) -> None:
        if qty < 1:
            return
        price = round(price, 4)
        o.filled += qty
        o.notional += price * qty
        sign = 1 if o.side == "buy" else -1
        p = self.pos.setdefault(o.symbol, [0.0, 0.0])
        if sign > 0:
            p[1] = (p[1] * p[0] + price * qty) / (p[0] + qty)
        p[0] += sign * qty
        self.fills.append(
            {"t": pd.Timestamp(t), "cid": o.cid, "symbol": o.symbol, "side": o.side, "qty": qty, "price": price}
        )
        done = o.filled >= o.qty
        self._event(
            "fill" if done else "partial_fill",
            o.intent_id,
            o.cid,
            status="filled" if done else "partially_filled",
            qty=float(o.filled),
            avg=o.avg,
        )
        if done:
            o.status = "filled"
        if o.side == "buy":
            if bar is not None:
                self.entry_bar[o.symbol] = bar
            self._rest_protection(o)
        elif self._held(o.symbol) <= 0:
            for w in self.orders.values():
                if w.symbol == o.symbol and w.side == "sell" and w.status == "working" and w is not o:
                    self._end(w, "cancel_confirmed", "canceled")
            self.pos.pop(o.symbol, None)

    def _rest_protection(self, entry: Ord) -> None:
        """The OTO stop leg: it rests for the filled quantity as soon as the entry has filled."""
        d = self.docs[entry.intent_id]
        prot = d.get("protection")
        if prot is None:
            return
        cid = f"{entry.intent_id}-p0"
        leg = self.orders.get(cid)
        if leg is None:
            leg = Ord(
                cid,
                entry.intent_id,
                "p",
                entry.symbol,
                "sell",
                entry.filled,
                "stop",
                None,
                prot["stop_price"],
                utc(self.t),
                None,
                "protect",
            )
            self.orders[cid] = leg
            self._event("protected", entry.intent_id, cid, status="accepted")
        else:
            leg.qty = entry.filled

    def _try_marketable(self, o: Ord) -> None:
        """A sell limit at or under a fresh bid, filled at once at the bid: what a broker does with it."""
        if o.side != "sell" or o.type != "limit" or o.limit is None:
            return
        q = self.tape.quote_at(o.symbol, self.t)
        if q is None or (utc(self.t) - q[2]).total_seconds() > 60 or self._held(o.symbol) <= 0:
            return
        if o.limit <= q[0] + 1e-9:
            self._fill(o, utc(self.t), q[0], min(o.qty, self._held(o.symbol)))

    def advance(self, now: dt.datetime) -> None:
        pending = []
        for sym in {o.symbol for o in self.orders.values()} | set(self.entry_bar):
            df = self.tape.bars.get(sym)
            if df is None:
                continue
            new = df[df.t + MINUTE <= utc(now)]
            after = self.done_through.get(sym)
            if after is not None:
                new = new[new.t > after]
            pending += [(pd.Timestamp(b.t), sym, b) for b in new.itertuples()]
        for t, sym, bar in sorted(pending, key=lambda x: (x[0], x[1])):
            self.entry_bar.pop(sym, None)
            self._apply(sym, bar)
            self.done_through[sym] = t
        for o in list(self.orders.values()):  # a short life ends after the bars it covered have been applied
            if o.status == "working" and o.expires is not None and utc(now) >= o.expires:
                self._end(o, "cancel_confirmed", "expired")

    def _apply(self, sym: str, bar: Any) -> None:
        t = pd.Timestamp(bar.t)
        live = [
            o
            for o in self.orders.values()
            if o.symbol == sym
            and o.status == "working"
            and t + MINUTE > o.created
            and (o.expires is None or t < o.expires)
        ]
        rank = {("sell", "stop"): 0, ("sell", "limit"): 2}
        for o in sorted(live, key=lambda x: rank.get((x.side, x.type), 3)):
            if o.status != "working":
                continue
            left = o.qty - o.filled
            if o.side == "sell":
                held = self._held(sym)
                if o.type == "stop" and o.stop is not None and float(bar.l) <= o.stop and held > 0:
                    self._fill(o, t, min(o.stop, float(bar.o)) - self.slip, min(left, held), bar)
                elif o.type == "limit" and o.limit is not None and held > 0 and float(bar.h) >= o.limit - 1e-9:
                    self._fill(o, t, max(o.limit, float(bar.o)), min(left, held), bar)
                continue
            qty = min(left, int(float(bar.v) * self.volume_frac))
            if o.type == "stop_limit" and o.stop is not None and o.limit is not None:
                if o.triggered:
                    if float(bar.l) <= o.limit and qty >= 1:
                        self._fill(o, t, min(o.limit, float(bar.o)), qty, bar)
                elif float(bar.h) >= o.stop:
                    o.triggered = True
                    if float(bar.o) <= o.limit + 1e-9 and qty >= 1:
                        self._fill(o, t, min(max(o.stop, float(bar.o)) + self.slip, o.limit), qty, bar)

    # ---- StateSource ---------------------------------------------------------------------------------------------------
    def read(self, now: dt.datetime, intent_ids: tuple[str, ...] | list[str] = ()) -> view.EngineView:
        if self.state_down:
            return view.EngineView(as_of=now, ok=False)
        positions = []
        for sym, (qty, avg) in sorted(self.pos.items()):
            stops = [o for o in self.orders.values() if o.symbol == sym and o.leg == "p" and o.status == "working"]
            positions.append(
                {
                    "asset_class": "stock",
                    "symbol": sym,
                    "occ": None,
                    "qty": qty,
                    "avg_price": round(avg, 4),
                    "protected_at_broker": sum(o.qty - o.filled for o in stops) >= qty > 0,
                    "stop_order_ids": [o.cid[-20:] for o in stops][:8],
                }
            )
        working = [
            {
                "client_order_id": o.cid,
                "broker_order_id": None,
                "kind": o.kind,
                "side": o.side,
                "type": o.type,
                "qty": float(o.qty),
                "limit_price": o.limit,
                "stop_price": o.stop,
                "broker_status": "new",
            }
            for o in self.orders.values()
            if o.status == "working"
        ]
        snap = {
            "schema": "quantdesk/snapshot@1",
            "as_of": to_utc_iso(now),
            "account_ref": ACCOUNT,
            "armed": True,
            "arm_expires_at": None,
            "kill_state": self.kill_state,
            "engines": [
                {
                    "engine": ENGINE,
                    "armed": True,
                    "kill_state": self.kill_state,
                    "budget_usd": 600.0,
                    "used_usd": 0.0,
                    "left_usd": 600.0,
                    "latches": [],
                    "positions": positions,
                    "working_orders": working,
                    "health": {"status": "ok", "codes": []},
                    "slo": {
                        "order_ack_p95_ms": None,
                        "journal_lag_ms": None,
                        "quote_age_ms": None,
                        "heartbeat_age_s": None,
                    },
                }
            ],
        }
        contracts.validate("snapshot", snap)
        for ev in self.events:
            contracts.validate("order_event", ev)
        mine = snap["engines"][0]
        return view.build(mine, self.events, now, True)

    # ---- reading the result --------------------------------------------------------------------------------------------
    def intents_of(self, kind: str | None = None) -> list[dict[str, Any]]:
        return [d for d in self.docs.values() if kind is None or d["kind"] == kind]

    def flat(self) -> bool:
        return not self.pos and not any(o.status == "working" for o in self.orders.values())


def at(day: dt.date, h: int, m: int, s: int = 0) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(h, m, s), tzinfo=ET)
