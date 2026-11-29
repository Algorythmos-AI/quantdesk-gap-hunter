"""Command line: `session`, `premarket`, `health`, `reset-latch`.

    python -m quantdesk_gap_hunter session      the trading-day loop (jobs.yaml: 08:30 New York)
    python -m quantdesk_gap_hunter premarket    the morning pool (jobs.yaml: 07:30 New York)
    python -m quantdesk_gap_hunter init-journal  once, on a first start: create the journal files (refuses if any exists)
    python -m quantdesk_gap_hunter health       the container health check: config loads, contracts match their lock
    python -m quantdesk_gap_hunter reset-latch RECORD "reason"   clear the engine's own latch (owner)

Exit status: 0 complete; 1 incomplete or no pool; 2 refused to start. See `session.py`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path

from quantdesk_core import contracts
from quantdesk_core.alerts import Alerts, Pager
from quantdesk_core.errors import FailClosedError
from quantdesk_core.publish import PublishSecrets

from quantdesk_gap_hunter import config, premarket, session
from quantdesk_gap_hunter.account import NotLatched, StateError, reset_latch
from quantdesk_gap_hunter.clients import HttpMarketData, HttpState
from quantdesk_gap_hunter.intents import ExecClient
from quantdesk_gap_hunter.journal import JournalMissingError, init_files


class SystemClock:
    def now(self) -> dt.datetime:
        return dt.datetime.now(dt.UTC)

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


class CorePager:
    """The core pager (a bounded queue and one thread) behind the engine's two page calls."""

    def __init__(self, settings: config.Settings) -> None:
        # the engines have no egress: pages go to the api's relay (QD_ALERT_RELAY_URL), signed with the publish key
        url = os.environ.get("QD_ALERT_RELAY_URL", "")
        if not url:
            raise config.ConfigError("ALERT_RELAY_NOT_SET", "QD_ALERT_RELAY_URL")
        self._p = Pager(
            Alerts.for_relay_from_secrets(
                settings.state_dir / "alerts", url, settings.exec_key_id, settings.secrets_dir
            )
        )

    def fire(self, key: str, title: str, message: str, priority: int = 4) -> None:
        self._p.fire(key, title, message, priority)

    def resolve(self, key: str, title: str, message: str) -> None:
        self._p.resolve(key, title, message)

    def close(self) -> None:
        self._p.close()


def _settings() -> config.Settings:
    p = os.environ.get(config.CONFIG_ENV)
    return config.load(Path(p) if p else None)


def cmd_health() -> int:
    """The same two checks an arming makes: the configuration loads, and the contracts match their lock."""
    try:
        _settings()
        contracts.assert_lock()
    except FailClosedError as e:
        print(f"unhealthy: {','.join(e.codes) if hasattr(e, 'codes') else e.__class__.__name__}", file=sys.stderr)
        return 1
    return 0


def cmd_session() -> int:
    s = _settings()
    contracts.assert_lock()
    pager = CorePager(s)
    sink = ExecClient(
        s.execution.base_url, s.exec_key_id, PublishSecrets.load(s.secrets_dir).qd_publish_key, s.execution.timeout_s
    )
    md, st = HttpMarketData(s), HttpState(s, sink)
    try:
        ports = session.Ports(md, sink, st, pager, SystemClock())
        return session.run(s, ports)
    finally:
        pager.close()
        md.close()
        sink.close()


def cmd_premarket() -> int:
    s = _settings()
    contracts.assert_lock()
    pager = CorePager(s)
    md = HttpMarketData(s)
    try:
        src = premarket.HttpPoolSource(s, md)
        return premarket.run(s, md, src, pager, SystemClock())
    finally:
        pager.close()
        md.close()


def cmd_init_journal() -> int:
    """First start only: create the journal, the intent outbox and the pool job's journal. Refuses if any exists."""
    s = _settings()
    try:
        made = init_files(s.state_dir, SystemClock().now)
    except (JournalMissingError, FailClosedError) as e:
        print(f"not created: {e}", file=sys.stderr)
        return 1
    print(f"created {len(made)} journal file(s)")
    return 0


def cmd_reset_latch(record: str, reason: str) -> int:
    s = _settings()
    path = s.state_dir / "budget.json"
    try:
        va = reset_latch(path, f"{record} {reason}", by="owner")
    except (StateError, NotLatched, ValueError) as e:
        print(f"not reset: {e}", file=sys.stderr)
        return 1
    print(f"latch cleared; {len(va.latch_history)} reset(s) on record")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quantdesk_gap_hunter")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("session", "premarket", "health", "init-journal"):
        sub.add_parser(name)
    rl = sub.add_parser("reset-latch")
    rl.add_argument("record")
    rl.add_argument("reason")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "health":
            return cmd_health()
        if a.cmd == "init-journal":
            return cmd_init_journal()
        if a.cmd == "session":
            return cmd_session()
        if a.cmd == "premarket":
            return cmd_premarket()
        return cmd_reset_latch(a.record, a.reason)
    except FailClosedError as e:
        print(f"refused: {','.join(e.codes) if hasattr(e, 'codes') else e.__class__.__name__}", file=sys.stderr)
        return session.EXIT_REFUSED


if __name__ == "__main__":
    raise SystemExit(main())
