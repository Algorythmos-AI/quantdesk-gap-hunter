"""The HTTP edges, against recorded-shape replies: intents, market-data, state."""

from __future__ import annotations

import datetime as dt

import httpx
import pytest
from pydantic import SecretStr
from quantdesk_core.publish import verify

from harness import settings_for
from quantdesk_gap_hunter.clients import DataError, HttpMarketData, HttpState
from quantdesk_gap_hunter.intents import Draft, ExecClient, build
from world import at

NOW = at(dt.date(2024, 3, 1), 9, 31, 5)


def draft(**kw):
    base = dict(
        kind="entry",
        symbol="ABC",
        side="buy",
        qty=46,
        order_type="stop_limit",
        limit_price=5.07,
        stop_price=5.06,
        tif="day",
        ttl_s=55,
        protection=(4.94, None),
        max_loss_usd=5.98,
        decision_price=5.05,
        decision_ts=NOW,
        reason_code="GAP_E2",
    )
    return Draft(**{**base, **kw})


def test_the_intent_id_is_derived_from_the_terms_and_a_resend_has_the_same_id():
    a = build(draft(), "gap_hunter", "live-main", NOW.date(), NOW)
    b = build(draft(), "gap_hunter", "live-main", NOW.date(), NOW + dt.timedelta(seconds=3))
    c = build(draft(limit_price=5.08), "gap_hunter", "live-main", NOW.date(), NOW)
    assert a["intent_id"] == b["intent_id"] != c["intent_id"]


def test_an_entry_without_protection_or_as_a_market_order_is_refused_by_the_contract():
    from quantdesk_core.errors import FailClosedError

    with pytest.raises(FailClosedError):
        build(draft(protection=None), "gap_hunter", "live-main", NOW.date(), NOW)
    with pytest.raises(FailClosedError):
        build(draft(order_type="market", limit_price=None, stop_price=None), "gap_hunter", "live-main", NOW.date(), NOW)


KEY = SecretStr("k" * 32)


def exec_client(handler, clock=lambda: 1_764_000_000.0):
    return ExecClient(
        "http://execution:8000", "gap-hunter-1", KEY, 2.0, transport=httpx.MockTransport(handler), clock=clock
    )


@pytest.mark.parametrize(
    "status, body, outcome, reason",
    [
        (202, {"status": "accepted", "codes": []}, "accepted", ""),
        (200, {"status": "duplicate", "codes": []}, "duplicate", ""),
        (422, {"status": "refused", "codes": ["KILL_1"]}, "refused", "KILL_1"),
        (409, {"status": "refused", "codes": ["DUPLICATE_TERMS_DIFFER"]}, "refused", "DUPLICATE_TERMS_DIFFER"),
        (400, {"status": "refused", "codes": ["INTENT_INVALID"]}, "refused", "INTENT_INVALID"),
        (401, {"status": "refused", "codes": ["UNAUTHENTICATED"]}, "unknown", "UNAUTHENTICATED"),
        (503, {"status": "unknown", "codes": ["OUTCOME_UNKNOWN"]}, "unknown", "OUTCOME_UNKNOWN"),
        (401, {"status": "refused", "codes": ["REPLAYED"]}, "unknown", "REPLAYED"),
        (500, {}, "unknown", "HTTP_500"),
    ],
)
def test_the_exec_client_reads_the_gateways_status_codes(status, body, outcome, reason):
    c = exec_client(lambda req: httpx.Response(status, json=body))
    ack = c.post(build(draft(), "gap_hunter", "live-main", NOW.date(), NOW))
    assert (ack.outcome, ack.reason) == (outcome, reason)


def test_every_request_is_signed_with_the_engines_key_and_never_at_the_same_second_twice():
    seen = []
    c = exec_client(lambda req: (seen.append(req), httpx.Response(202, json={"status": "accepted"}))[1])
    doc = build(draft(), "gap_hunter", "live-main", NOW.date(), NOW)
    c.post(doc)
    c.post(doc)  # the same bytes again: a later second, or the gateway reads a replay
    c.heartbeat()
    c.get("/v1/state/gap_hunter?x=1")
    stamps = [int(r.headers["x-qd-timestamp"]) for r in seen]
    assert stamps == sorted(set(stamps)) and len(stamps) == 4
    for r in seen[:3]:
        assert verify(r.content, dict(r.headers), {"gap-hunter-1": KEY}, now=1_764_000_010.0) == "gap-hunter-1"
    get = seen[3]
    assert verify(b"GET /v1/state/gap_hunter?x=1", dict(get.headers), {"gap-hunter-1": KEY}, now=1_764_000_010.0)
    assert seen[0].url.path == "/v1/intents" and seen[2].url.path == "/v1/heartbeat"


def test_a_timeout_is_unknown_never_a_refusal_and_a_failed_get_is_none():
    def boom(req):
        raise httpx.ConnectTimeout("t")

    c = exec_client(boom)
    assert c.post({"x": 1}).outcome == "unknown" and c.get("/v1/state/gap_hunter") is None and c.heartbeat() is False


def test_a_cancel_intent_names_its_target_and_carries_no_order():
    doc = build(
        draft(kind="cancel", target_intent_id="qd-gap_hunter-20240301-0123456789abcdef", qty=0, max_loss_usd=0.0),
        "gap_hunter",
        "live-main",
        NOW.date(),
        NOW,
    )
    assert doc["kind"] == "cancel" and "order" not in doc and "qty" not in doc and "protection" not in doc


IID = "qd-gap_hunter-20240301-0123456789abcdef"
XID = "qd-gap_hunter-20240301-fedcba9876543210"
STATE = {
    "schema": "quantdesk-execution/engine_state@1",
    "armed": True,
    "kill_state": 0,
    "kill_unreadable": False,
    "disarmed_codes": [],
    "entries_off_codes": [],
    "positions": [
        {
            "intent_id": IID,
            "asset_class": "stock",
            "symbol": "ABC",
            "occ": None,
            "qty": 10,
            "avg_price": 5.07,
            "stop_price": 4.94,
            "protected_at_broker": True,
            "stop_order_ids": ["b-00002"],
        }
    ],
}
LOOKUP = {
    "intent_id": IID,
    "kind": "entry",
    "status": "accepted",
    "codes": [],
    "state": "open",
    "filled_qty": 10,
    "avg_entry": 5.07,
    "held": 10,
    "stop_order_id": "b-00002",
    "legs": [
        {
            "client_order_id": IID + "-e0",
            "broker_order_id": "b-00001",
            "kind": "entry",
            "state": "filled",
            "broker_status": "filled",
            "qty": 10,
            "filled_qty": 10,
            "avg_price": 5.07,
        },
        {
            "client_order_id": None,
            "broker_order_id": "b-00002",
            "kind": "protect",
            "state": "oto_leg",
            "broker_status": "new",
            "qty": 10,
            "filled_qty": 0,
            "avg_price": None,
        },
    ],
}
EXIT_DOC = {
    "intent_id": XID,
    "kind": "exit",
    "status": "accepted",
    "codes": [],
    "state": "done",
    "filled_qty": 10,
    "avg_entry": None,
    "held": 0,
    "stop_order_id": None,
    "legs": [
        {
            "client_order_id": XID + "-x0",
            "broker_order_id": "b-00003",
            "kind": "exit",
            "state": "filled",
            "broker_status": "filled",
            "qty": 10,
            "filled_qty": 10,
            "avg_price": 5.4,
        }
    ],
}


def test_the_state_read_builds_the_view_from_execution_state_and_intent_lookups():
    calls = []

    def h(req):
        calls.append(req.url.path)
        return httpx.Response(200, json=STATE if req.url.path.startswith("/v1/state") else LOOKUP)

    st = HttpState(settings_for(__import__("pathlib").Path("/tmp")), exec_client(h))
    v = st.read(NOW, [IID])
    assert v.ok and v.qty("ABC") == 10 and v.position("ABC").protected_at_broker
    assert (
        v.order(IID, "e").status == "filled"
        and v.order(IID, "e").qty_filled == 10
        and v.order(IID, "e").avg_price == 5.07
    )
    assert v.kill_state == 0 and v.armed
    assert v.order(IID, "p").status == "working"  # the OTO stop leg: no client order id, state oto_leg


def test_a_state_that_cannot_be_read_is_not_ok_and_unreadable_kill_is_kill_1():
    st = HttpState(
        settings_for(__import__("pathlib").Path("/tmp")), exec_client(lambda r: httpx.Response(503, json={}))
    )
    assert st.read(NOW).ok is False
    from quantdesk_gap_hunter.view import build_exec

    assert build_exec({**STATE, "kill_unreadable": True}, [], NOW).kill_state == 1
    assert build_exec({**STATE, "kill_state": 3}, [], NOW).kill_state == 3


def test_terminal_intents_are_not_asked_about_again():
    n = []
    done = {
        **LOOKUP,
        "state": "closed",
        "legs": [{"client_order_id": IID + "-e0", "state": "filled", "filled_qty": 10, "avg_price": 5.07}],
    }

    def h(req):
        n.append(req.url.path)
        return httpx.Response(200, json=STATE if req.url.path.startswith("/v1/state") else done)

    st = HttpState(settings_for(__import__("pathlib").Path("/tmp")), exec_client(h))
    st.read(NOW, [IID])
    st.read(NOW, [IID])
    assert n.count(f"/v1/intents/{IID}") == 1


def md(routes):
    def h(req):
        return routes[req.url.path](req)

    return HttpMarketData(settings_for(__import__("pathlib").Path("/tmp")), httpx.MockTransport(h))


def test_only_a_usable_sip_quote_is_a_quote():
    q = {"symbol": "ABC", "feed": "sip", "bid": 5.0, "ask": 5.02, "ts": "2024-03-01T14:31:00+00:00", "usable": True}
    assert md({"/quote/ABC": lambda r: httpx.Response(200, json=q)}).quote("ABC")[:2] == (5.0, 5.02)
    assert md({"/quote/ABC": lambda r: httpx.Response(200, json={**q, "usable": False})}).quote("ABC") is None
    with pytest.raises(DataError):
        md({"/quote/ABC": lambda r: httpx.Response(200, json={**q, "feed": "iex"})}).quote("ABC")
    with pytest.raises(DataError):
        md({"/quote/ABC": lambda r: httpx.Response(503, json={})}).quote("ABC")


def test_bars_calendar_and_halt_follow_the_market_data_api():
    bars = {
        "feed": "sip",
        "quality": {"ok": True, "codes": []},
        "bars": {"ABC": [{"t": "2024-03-01T14:30:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 5}]},
    }
    cal = {
        "sessions": [{"date": "2024-03-01", "open": "2024-03-01T09:30:00-05:00", "close": "2024-03-01T16:00:00-05:00"}]
    }
    m = md(
        {
            "/bars": lambda r: httpx.Response(200, json=bars, headers={"x-qd-feed": "sip"}),
            "/calendar": lambda r: httpx.Response(200, json=cal),
            "/halt/ABC": lambda r: httpx.Response(200, json={"state": "unknown"}),
        }
    )
    got = m.minute_bars(["ABC"], NOW, NOW)
    assert list(got["ABC"].columns) == ["t", "o", "h", "l", "c", "v"]
    assert m.calendar(NOW.date(), NOW.date()) == [{"date": "2024-03-01", "open": "09:30", "close": "16:00"}]
    assert m.halted("ABC") is True
    bad = md(
        {
            "/bars": lambda r: httpx.Response(
                200, json={**bars, "quality": {"ok": False, "codes": ["BARS_GAP"]}}, headers={"x-qd-feed": "sip"}
            )
        }
    )
    with pytest.raises(DataError):
        bad.minute_bars(["ABC"], NOW, NOW)
    unstamped = md({"/bars": lambda r: httpx.Response(200, json=bars)})
    with pytest.raises(DataError):
        unstamped.minute_bars(["ABC"], NOW, NOW)


def test_split_factors_are_one_after_the_split_and_the_ratio_before_it():
    from quantdesk_gap_hunter.premarket import split_table
    from quantdesk_gap_hunter.scanner.corpactions import SplitFactors

    f = SplitFactors(
        split_table({"reverse_splits": [{"symbol": "ABC", "ex_date": "2024-03-01", "old_rate": 10, "new_rate": 1}]})
    )
    assert f.factor("ABC", dt.date(2024, 3, 1)) == 1.0 and f.factor("ABC", dt.date(2024, 2, 29)) == pytest.approx(0.1)
    assert f.adjusted_prev_close("ABC", dt.date(2024, 2, 29), dt.date(2024, 3, 1), 0.20) == pytest.approx(2.0)


def test_the_pool_source_filters_exchange_and_tradable_and_reads_shares_from_the_owners_file(tmp_path):
    import dataclasses
    import json

    from quantdesk_gap_hunter.premarket import HttpPoolSource, SourceUnavailable

    assets = {
        "assets": [
            {"symbol": "AAA", "exchange": "NASDAQ", "tradable": True},
            {"symbol": "BBB", "exchange": "OTC", "tradable": True},
            {"symbol": "CCC", "exchange": "NYSE", "tradable": False},
            {"symbol": "D.E", "exchange": "NYSE", "tradable": True},
        ]
    }
    daily = {"bars": {"AAA": [{"t": "2024-02-29T05:00:00Z", "o": 1, "h": 2, "l": 1, "c": 1.5, "v": 9}]}}
    asked = []

    def h(req):
        asked.append(req.url.path)
        return httpx.Response(200, json=assets if req.url.path == "/assets" else daily, headers={"x-qd-feed": "sip"})

    shares = tmp_path / "shares.json"
    shares.write_text(json.dumps({"AAA": 12_000_000}))
    s = dataclasses.replace(settings_for(tmp_path), shares_file=shares)
    mdc = HttpMarketData(s, httpx.MockTransport(h))
    src = HttpPoolSource(s, mdc)
    assert src.prior_closes(dt.date(2024, 2, 29)).to_dict() == {"AAA": 1.5}
    assert src.shares_outstanding("AAA", NOW.date()) == 12_000_000 and src.shares_outstanding("ZZZ", NOW.date()) is None
    gone = HttpPoolSource(dataclasses.replace(s, shares_file=tmp_path / "none.json"), mdc)
    with pytest.raises(SourceUnavailable):
        gone.shares_outstanding("AAA", NOW.date())


def test_exit_legs_are_filed_under_their_own_intent_and_a_sold_position_closes_the_plan():
    from quantdesk_gap_hunter.view import build_exec

    v = build_exec({**STATE, "positions": []}, [LOOKUP, EXIT_DOC], NOW)
    assert v.order(XID, "x").status == "filled" and v.order(XID, "x").avg_price == 5.4


def test_an_absent_entry_is_not_cancelled_and_is_never_cached_and_a_refused_intent_is_rejected():
    from quantdesk_gap_hunter.view import ABSENT, REJECTED, build_exec

    absent = {
        **LOOKUP,
        "state": "absent",
        "filled_qty": 0,
        "legs": [{**LOOKUP["legs"][0], "state": "absent", "filled_qty": 0, "avg_price": None}],
    }
    refused = {
        "intent_id": XID,
        "kind": "exit",
        "status": "refused",
        "codes": ["NO_TRADE"],
        "state": "done",
        "legs": [],
    }
    v = build_exec(STATE, [absent, refused], NOW)
    assert v.order(IID, "e").status == ABSENT and v.order(XID, "x").status == REJECTED
    n = []
    st = HttpState(
        settings_for(__import__("pathlib").Path("/tmp")),
        exec_client(lambda r: (n.append(1), httpx.Response(200, json=STATE if "state" in r.url.path else absent))[1]),
    )
    st.read(NOW, [IID])
    st.read(NOW, [IID])
    assert n.count(1) == 4  # the state and the absent intent, both polls: not cached


def test_entries_off_codes_and_the_kill_state_int_reach_the_view():
    from quantdesk_gap_hunter.view import build_exec

    v = build_exec({**STATE, "entries_off_codes": ["ENTITLEMENT_LOST"], "kill_state": 2}, [], NOW)
    assert v.entries_off == ("ENTITLEMENT_LOST",) and v.kill_state == 2


def test_already_protected_is_accepted_and_a_passing_exit_refusal_is_run_again_not_dropped():
    c = exec_client(
        lambda r: httpx.Response(200, json={"status": "already_protected", "codes": [], "stop_price": 4.94})
    )
    assert c.post({"kind": "protect"}).took
    c = exec_client(lambda r: httpx.Response(422, json={"status": "refused", "codes": ["BROKER_UNREADABLE"]}))
    assert c.post({"kind": "exit"}).outcome == "unknown" and c.post({"kind": "entry"}).outcome == "refused"
    c = exec_client(lambda r: httpx.Response(422, json={"status": "refused", "codes": ["STOP_MOVE_DEFERRED"]}))
    ack = c.post({"kind": "protect"})
    assert ack.outcome == "refused" and ack.reason == "STOP_MOVE_DEFERRED"  # settled: never re-posted
