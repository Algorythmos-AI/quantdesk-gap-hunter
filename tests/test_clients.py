"""The HTTP edges, against recorded-shape replies: intents, market-data, state."""

from __future__ import annotations

import datetime as dt

import httpx
import pytest

from harness import settings_for
from quantdesk_gap_hunter import intents
from quantdesk_gap_hunter.clients import DataError, HttpMarketData, HttpState
from quantdesk_gap_hunter.intents import Draft, IntentClient, Outbox, build, still_valid
from world import World, at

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


def handler_for(status, body):
    return httpx.MockTransport(lambda req: httpx.Response(status, json=body))


@pytest.mark.parametrize(
    "status, body, outcome, reason",
    [
        (200, {"status": "accepted", "codes": []}, "accepted", ""),
        (200, {"status": "duplicate", "codes": []}, "duplicate", ""),
        (200, {"status": "refused", "codes": ["RISK_LIMIT"]}, "refused", "RISK_LIMIT"),
        (400, {"reason_code": "BAD_BODY"}, "refused", "BAD_BODY"),
        (503, {}, "unknown", "HTTP_503"),
    ],
)
def test_the_intent_client_reads_the_gateways_answer(status, body, outcome, reason):
    c = IntentClient("http://execution", "/v1/intents", 2.0, transport=handler_for(status, body))
    ack = c.post(build(draft(), "gap_hunter", "live-main", NOW.date(), NOW))
    assert (ack.outcome, ack.reason) == (outcome, reason)


def test_a_timeout_is_unknown_never_a_refusal_and_redirects_are_not_followed():
    def boom(req):
        raise httpx.ConnectTimeout("t")

    assert (
        IntentClient("http://execution", "/v1/intents", 1.0, transport=httpx.MockTransport(boom)).post({"x": 1}).outcome
        == "unknown"
    )
    r = IntentClient(
        "http://execution",
        "/v1/intents",
        1.0,
        transport=httpx.MockTransport(lambda q: httpx.Response(302, headers={"location": "http://evil/"})),
    )
    assert r.post({"x": 1}).outcome == "refused" or r.post({"x": 1}).outcome == "unknown"


def test_the_outbox_keeps_what_has_no_settled_answer_and_a_stale_one_is_not_valid(tmp_path):
    ob = Outbox(tmp_path / "i.jsonl")
    d = build(draft(), "gap_hunter", "live-main", NOW.date(), NOW)
    ob.record(d)
    assert ob.pending() == [d]
    ob.settle(d["intent_id"], intents.Ack(intents.UNKNOWN), NOW)
    assert ob.pending() == [d]
    assert still_valid(d, NOW + dt.timedelta(seconds=50)) and not still_valid(d, NOW + dt.timedelta(seconds=56))
    ob.settle(d["intent_id"], intents.Ack(intents.ACCEPTED), NOW)
    assert ob.pending() == []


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
        "bars": [{"t": "2024-03-01T14:30:00Z", "o": 1, "h": 2, "l": 1, "c": 2, "v": 5}],
    }
    cal = {
        "sessions": [{"date": "2024-03-01", "open": "2024-03-01T09:30:00-05:00", "close": "2024-03-01T16:00:00-05:00"}]
    }
    m = md(
        {
            "/bars": lambda r: httpx.Response(200, json=bars),
            "/calendar": lambda r: httpx.Response(200, json=cal),
            "/halt/ABC": lambda r: httpx.Response(200, json={"state": "unknown"}),
        }
    )
    got = m.minute_bars(["ABC"], NOW, NOW)
    assert list(got["ABC"].columns) == ["t", "o", "h", "l", "c", "v"]
    assert m.calendar(NOW.date(), NOW.date()) == [{"date": "2024-03-01", "open": "09:30", "close": "16:00"}]
    assert m.halted("ABC") is True
    bad = md({"/bars": lambda r: httpx.Response(200, json={**bars, "quality": {"ok": False, "codes": ["BARS_GAP"]}})})
    with pytest.raises(DataError):
        bad.minute_bars(["ABC"], NOW, NOW)


def test_the_state_read_validates_contracts_and_fails_closed():
    w = World.__new__(World)
    s = settings_for(__import__("pathlib").Path("/tmp"))
    st = HttpState(s, httpx.MockTransport(lambda r: httpx.Response(200, json={"schema": "nope"})))
    assert st.read(NOW).ok is False
    assert w is not None
