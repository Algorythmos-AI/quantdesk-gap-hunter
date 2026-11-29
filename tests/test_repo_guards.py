"""Repository rules: contracts match core's pin, nothing restricted or test-double ships, jobs.yaml has its shape."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import yaml
from quantdesk_core import contracts

ROOT = Path(__file__).resolve().parents[1]
MARK = re.compile(
    r"(?<!QD-)\b(HYP|DEC|EXP|SPEC|ADR|ENT|SCN|EXE|PAT|FUN|RTN|CHT|EXT)-\d{2,}|\b(ENT|SCN|EXE|PAT|FUN|RTN|CHT|EXT)-[A-Z]+-?\d|research/(specs|decisions)|knowledge/"
)


def test_the_vendored_contracts_are_the_pinned_cores_and_match_their_lock():
    mine = contracts.file_hashes(ROOT / "contracts")
    assert mine == contracts.file_hashes(contracts.contracts_dir())
    assert not contracts.lock_drift(ROOT / "contracts")


def test_core_is_pinned_to_the_sha_file_in_every_requirements_file():
    sha = (ROOT / "CORE_SHA").read_text().strip()
    for f in ("requirements.in", "requirements.txt", "requirements-dev.txt"):
        assert sha in (ROOT / f).read_text()


def test_no_restricted_marker_in_shipped_code_tests_config_or_docs():
    bad = []
    for base in ("src", "tests", "config", "docs"):
        for f in (ROOT / base).rglob("*"):
            if f.is_file() and f.suffix in {".py", ".yaml", ".md", ".json"} and f.name != "test_repo_guards.py":
                for n, line in enumerate(f.read_text().splitlines(), 1):
                    if MARK.search(line):
                        bad.append(f"{f.relative_to(ROOT)}:{n}")
    assert not bad, bad[:10]


def test_no_test_double_or_tests_folder_ships():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/check_no_test_doubles.py"), str(ROOT / "src/quantdesk_gap_hunter")],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


def test_no_shadow_paper_or_broker_path_ships():
    text = "\n".join(f.read_text() for f in (ROOT / "src").rglob("*.py"))
    for word in ("rotation_shadow", "ShadowBroker", "WT_ROLE", "MODE", "is_paper", "APCA_", "alpaca_paper"):
        assert word not in text, word


def test_jobs_yaml_has_the_strict_shape_and_the_two_times():
    jobs = yaml.safe_load((ROOT / "jobs.yaml").read_text())["jobs"]
    assert {j["name"]: j["calendar"] for j in jobs} == {
        "gap-hunter-premarket": "Mon..Fri 07:30",
        "gap-hunter-session": "Mon..Fri 08:30",
    }
    for j in jobs:
        assert set(j) <= {"name", "calendar", "project", "service", "timeout_s", "memory_max", "args"}
        assert isinstance(j["timeout_s"], int) and j["service"] == "job" and "UTC" not in j["calendar"]


def test_every_ported_file_carries_its_header():
    for f in (ROOT / "src").rglob("*.py"):
        head = f.read_text().splitlines()[0] if f.read_text() else ""
        if "Ported from" in f.read_text()[:400]:
            assert head.startswith("# Ported from trading-lab-research@96b66c09 "), f


def test_the_shipped_config_enters_nothing_until_the_owner_names_a_record():
    from quantdesk_gap_hunter import config

    s = config.load()
    assert s.decision_record == "" and not s.record_accepted and s.engine == "gap_hunter"


def test_the_owners_overlay_sets_the_record_and_file_paths_and_nothing_else(tmp_path, monkeypatch):
    import pytest

    from quantdesk_gap_hunter import config

    ov = tmp_path / "overlay.yaml"
    ov.write_text("decision_record: QD-DEC-0007\npaths:\n  shares_file: /data/x/shares.json\n")
    monkeypatch.setenv(config.CONFIG_ENV, str(ov))
    s = config.load()
    assert s.record_accepted and s.decision_record == "QD-DEC-0007" and str(s.shares_file) == "/data/x/shares.json"
    assert s.limits.max_qty == 600 and s.exec_key_id == "gap-hunter-1"
    ov.write_text("risk:\n  max_qty: 100000\n")
    with pytest.raises(config.ConfigError):
        config.load()
    ov.write_text("paths:\n  state_dir: /elsewhere\n")
    with pytest.raises(config.ConfigError):
        config.load()
    ov.write_text("decision_record: later\n")
    with pytest.raises(config.ConfigError):
        config.load()
    monkeypatch.delenv(config.CONFIG_ENV)
    assert not config.load().record_accepted
