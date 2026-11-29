"""Engine configuration: one YAML file, validated at load. No secret is read here (secrets are files under
/run/secrets and the engine holds none)."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from quantdesk_core.errors import FailClosedError

PACKAGE_DIR = Path(__file__).resolve().parent
RECORD_RE = re.compile(r"QD-DEC-\d{4}")
CONFIG_ENV = "QD_GAP_HUNTER_CONFIG"  # a path to a config file; the only environment variable this engine reads


class ConfigError(FailClosedError):
    """The configuration is missing or invalid: the engine does not start."""


def package_file(name: str) -> Path:
    """A data file shipped with the engine: in the wheel under `_config`, else the checkout's `config/`."""
    for candidate in (PACKAGE_DIR / "_config" / name, PACKAGE_DIR.parent.parent / "config" / name):
        if candidate.is_file():
            return candidate
    raise ConfigError("CONFIG_MISSING", name)


@dataclass(frozen=True)
class Limits:
    """What the engine holds itself to when it proposes an order (the gateway applies its own on the account)."""

    max_qty: int
    max_notional: float
    max_entries_per_day: int
    max_orders_per_day: int
    max_quote_age_s: float


@dataclass(frozen=True)
class Service:
    base_url: str
    timeout_s: float


@dataclass(frozen=True)
class Settings:
    engine: str
    account_ref: str
    decision_record: str
    budget_usd: float
    switched_on: frozenset[str]
    execution: Service
    exec_key_id: str
    secrets_dir: Path
    market_data: Service
    md_paths: Mapping[str, str]
    state_dir: Path
    entries_off_file: Path
    catalyst_rules: Path
    shares_file: Path
    poll_s: float
    settle_s: float
    skew_max_s: float
    collar_pct: float
    collar_min_usd: float
    limits: Limits
    risk: Mapping[str, Any]

    @property
    def record_accepted(self) -> bool:
        """The owner named the accepted record. An empty or malformed flag is not an accepted record."""
        return bool(RECORD_RE.fullmatch(self.decision_record))


def _service(raw: Mapping[str, Any], what: str) -> Service:
    url = str(raw["base_url"])
    m = re.fullmatch(r"(https?)://([A-Za-z0-9.-]+)(:\d{1,5})?", url)
    if m is None:
        raise ConfigError("CONFIG_BAD_URL", what)
    host = m.group(2)
    if m.group(1) == "http" and "." in host and host != "localhost":
        raise ConfigError("CONFIG_PLAIN_HTTP", f"{what}: plain http is for a service name on the engine network only")
    timeout = float(raw["timeout_s"])
    if not 0 < timeout <= 60:
        raise ConfigError("CONFIG_BAD_TIMEOUT", what)
    return Service(url.rstrip("/"), timeout)


def parse(doc: Mapping[str, Any]) -> Settings:
    try:
        svc, paths, risk = doc["services"], doc["paths"], doc["risk"]
        sess, exits = doc["session"], doc["exits"]
        record = str(doc.get("decision_record") or "")
        if record and not RECORD_RE.fullmatch(record):
            raise ConfigError("CONFIG_BAD_RECORD", "decision_record is a QD-DEC-nnnn id or empty")
        switched = frozenset(str(x) for x in (doc.get("switched_on") or []))
        lim = Limits(
            max_qty=int(risk["max_qty"]),
            max_notional=float(risk["max_notional"]),
            max_entries_per_day=int(risk["max_entries_per_day"]),
            max_orders_per_day=int(risk["max_orders_per_day"]),
            max_quote_age_s=float(risk["max_quote_age_s"]),
        )
        md = svc["market_data"]
        s = Settings(
            engine=str(doc["engine"]),
            account_ref=str(doc["account_ref"]),
            decision_record=record,
            budget_usd=float(doc["budget_usd"]),
            switched_on=switched,
            execution=_service(svc["execution"], "execution"),
            exec_key_id=str(svc["execution"]["key_id"]),
            secrets_dir=Path(str(paths.get("secrets_dir", "/run/secrets"))),
            market_data=_service(md, "market_data"),
            md_paths={k: str(md[k]) for k in ("quote_path", "bars_path", "halt_path", "calendar_path", "health_path")},
            state_dir=Path(str(paths["state_dir"])),
            entries_off_file=Path(str(paths["entries_off_file"])),
            catalyst_rules=Path(str(paths["catalyst_rules"])),
            shares_file=Path(str(paths["shares_file"])),
            poll_s=float(sess["poll_s"]),
            settle_s=float(sess["settle_s"]),
            skew_max_s=float(sess["skew_max_s"]),
            collar_pct=float(exits["collar_pct"]),
            collar_min_usd=float(exits["collar_min_usd"]),
            limits=lim,
            risk=risk,
        )
    except ConfigError:
        raise
    except (KeyError, TypeError, ValueError) as e:
        raise ConfigError("CONFIG_INVALID", e.__class__.__name__) from e
    if s.budget_usd <= 0 or s.collar_pct < 0 or s.collar_min_usd < 0 or s.poll_s <= 0:
        raise ConfigError("CONFIG_INVALID", "a limit is not positive")
    return s


OVERLAY_PATHS = frozenset({"catalyst_rules", "shares_file", "entries_off_file"})


def _overlay(doc: dict[str, Any], path: Path) -> dict[str, Any]:
    """The owner's overlay on the baked config. It may set `decision_record` and the owner's file paths and nothing
    else: a limit, a service address or a rule cannot be changed from outside the image."""
    try:
        over = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError("CONFIG_UNREADABLE", path.name) from e
    if not isinstance(over, dict):
        raise ConfigError("CONFIG_INVALID", "overlay is not a mapping")
    paths = over.get("paths") or {}
    extra = (set(over) - {"decision_record", "paths"}) | (
        set(paths) - OVERLAY_PATHS if isinstance(paths, dict) else {"paths"}
    )
    if extra:
        raise ConfigError("CONFIG_OVERLAY_KEY", ",".join(sorted(str(k) for k in extra)))
    out = {**doc, "paths": {**doc["paths"], **paths}}
    if "decision_record" in over:
        out["decision_record"] = over["decision_record"]
    return out


def load(overlay: Path | None = None) -> Settings:
    """The baked config, with the owner's overlay applied: the file named by `QD_GAP_HUNTER_CONFIG` (or `overlay`)."""
    p = package_file("gap_hunter.yaml")
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError("CONFIG_UNREADABLE", p.name) from e
    if not isinstance(doc, dict):
        raise ConfigError("CONFIG_INVALID", "not a mapping")
    named = overlay or (Path(os.environ[CONFIG_ENV]) if os.environ.get(CONFIG_ENV) else None)
    if named is not None:
        doc = _overlay(doc, named)
    return parse(doc)
