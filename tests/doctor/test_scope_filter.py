"""Item 9 — scope filter auto-detect, config, and enforcement tests."""
from __future__ import annotations

import json
from pathlib import Path


def _write_records(path: Path, scopes: list[str | None]) -> None:
    """Write a records.jsonl with the given scope values (None = omit field)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for scope in scopes:
            rec = {"id": "x", "content": "test"}
            if scope is not None:
                rec["scope"] = scope
            fh.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Auto-detect helpers
# ---------------------------------------------------------------------------

def test_single_scope_install_relaxed(tmp_path):
    """Single distinct scope in store → auto-detect chooses 'relaxed'."""
    from daecore.config import auto_detect_scope_mode

    records = tmp_path / "records.jsonl"
    _write_records(records, ["https://github.com/org/repo-a"])
    assert auto_detect_scope_mode(records) == "relaxed"


def test_multi_scope_install_strict(tmp_path):
    """Two or more distinct scopes → auto-detect chooses 'strict'."""
    from daecore.config import auto_detect_scope_mode

    records = tmp_path / "records.jsonl"
    _write_records(records, [
        "https://github.com/org/repo-a",
        "https://github.com/org/repo-b",
    ])
    assert auto_detect_scope_mode(records) == "strict"


def test_empty_store_relaxed(tmp_path):
    """Empty store → auto-detect defaults to 'relaxed'."""
    from daecore.config import auto_detect_scope_mode

    records = tmp_path / "records.jsonl"
    records.parent.mkdir(parents=True, exist_ok=True)
    records.write_text("", encoding="utf-8")
    assert auto_detect_scope_mode(records) == "relaxed"


# ---------------------------------------------------------------------------
# TOML override
# ---------------------------------------------------------------------------

def test_toml_override_wins(tmp_path):
    """Explicit [scope] mode in toml wins over auto-detect."""
    from daecore.config import _build_scope_config

    records = tmp_path / "records.jsonl"
    _write_records(records, [
        "scope-a",
        "scope-b",
    ])
    # Two scopes would auto-detect as 'strict', but explicit 'all' wins.
    cfg = _build_scope_config({"mode": "all"}, records)
    assert cfg.mode == "all"
    assert cfg._auto_detected is False


def test_toml_override_round_trip(tmp_path):
    """toml override 'relaxed' persists even when auto-detect would pick 'strict'."""
    from daecore.config import _build_scope_config

    records = tmp_path / "records.jsonl"
    _write_records(records, ["scope-a", "scope-b"])
    cfg = _build_scope_config({"mode": "relaxed"}, records)
    assert cfg.mode == "relaxed"
    assert cfg._auto_detected is False


# ---------------------------------------------------------------------------
# Scope filter logic
# ---------------------------------------------------------------------------

def _make_entry(scope: str | None, chunk_id: str = "chunk-1") -> dict:
    entry = {"chunk_id": chunk_id, "text": "hello world", "score": 0.8}
    if scope is not None:
        entry["scope"] = scope
    return entry


def test_strict_mode_hides_user_wide(monkeypatch):
    """strict mode hides entries with no scope (user-wide) and foreign scopes."""
    from daecore.server import _scope_filter_memtable_entries

    entries = [
        _make_entry("https://github.com/org/repo-a", "c1"),
        _make_entry(None, "c2"),  # user-wide (no scope)
        _make_entry("https://github.com/org/repo-b", "c3"),
    ]
    result = _scope_filter_memtable_entries(
        entries,
        scope_mode="strict",
        current_scope="https://github.com/org/repo-a",
    )
    ids = [r["chunk_id"] for r in result]
    assert "c1" in ids
    assert "c2" not in ids
    assert "c3" not in ids


def test_all_mode_surfaces_cross_project(monkeypatch):
    """all mode returns entries from every project scope."""
    from daecore.server import _scope_filter_memtable_entries

    entries = [
        _make_entry("scope-a", "c1"),
        _make_entry("scope-b", "c2"),
        _make_entry(None, "c3"),
    ]
    result = _scope_filter_memtable_entries(entries, scope_mode="all", current_scope="scope-a")
    assert len(result) == 3


def test_project_a_does_not_surface_project_b_under_strict():
    """strict mode: project-A query hides project-B chunks."""
    from daecore.server import _scope_filter_memtable_entries

    entries = [
        _make_entry("scope-a", "a-chunk"),
        _make_entry("scope-b", "b-chunk"),
    ]
    result = _scope_filter_memtable_entries(entries, "strict", "scope-a")
    ids = [r["chunk_id"] for r in result]
    assert "a-chunk" in ids
    assert "b-chunk" not in ids


# ---------------------------------------------------------------------------
# Relaxed → strict transition doctor signal
# ---------------------------------------------------------------------------

def _seed_store_marker(home: Path) -> None:
    """A store on disk (path-probe form): scope latching only runs with one —
    doctor writes no state into a zero-state home."""
    store_dir = home / "projects" / "default"
    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "store.enc").write_bytes(b"")


def test_relaxed_to_strict_transition_signal(tmp_path, monkeypatch):
    """_doctor_check_scope_default surfaces INFO on first relaxed→strict transition."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.config import ScopeConfig
    from daecore.doctor.checks import _check_scope_default as _doctor_check_scope_default
    from daecore.doctor.checks import _save_scope_state

    # Seed a store + prior state as relaxed so the transition fires.
    _seed_store_marker(tmp_path)
    _save_scope_state({"mode": "relaxed"})

    class _FakeConfig:
        scope = ScopeConfig(mode="strict", _auto_detected=True)

    _finding_y1 = _doctor_check_scope_default(_FakeConfig())
    name, status, msg = _finding_y1.name, _finding_y1.status, _finding_y1.message
    assert name == "scope-default"
    assert status == "INFO"
    assert "strict" in msg
    assert "auto" in msg.lower() or "flipped" in msg.lower()


def test_first_transition_fires_signal(tmp_path, monkeypatch):
    """INFO fires exactly when prior=relaxed and current=strict+auto."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.config import ScopeConfig
    from daecore.doctor.checks import _check_scope_default as _doctor_check_scope_default
    from daecore.doctor.checks import _save_scope_state

    _seed_store_marker(tmp_path)
    _save_scope_state({"mode": "relaxed"})

    class _StrictAuto:
        scope = ScopeConfig(mode="strict", _auto_detected=True)

    status = _doctor_check_scope_default(_StrictAuto()).status
    assert status == "INFO"


def test_steady_state_no_signal(tmp_path, monkeypatch):
    """No INFO on steady-state strict (prior already strict)."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    from daecore.config import ScopeConfig
    from daecore.doctor.checks import _check_scope_default as _doctor_check_scope_default
    from daecore.doctor.checks import _save_scope_state

    _seed_store_marker(tmp_path)
    _save_scope_state({"mode": "strict"})

    class _StrictAuto:
        scope = ScopeConfig(mode="strict", _auto_detected=True)

    status = _doctor_check_scope_default(_StrictAuto()).status
    assert status == "OK"


# ---------------------------------------------------------------------------
# Re-detection on install --check
# ---------------------------------------------------------------------------

def test_redetection_updates_when_corpus_grew(tmp_path):
    """auto_detect_scope_mode reflects updated records file (second install check)."""
    from daecore.config import auto_detect_scope_mode

    records = tmp_path / "records.jsonl"
    # First check: single scope → relaxed.
    _write_records(records, ["scope-a"])
    assert auto_detect_scope_mode(records) == "relaxed"

    # Corpus grew past 1 scope (simulate second install --check).
    _write_records(records, ["scope-a", "scope-b"])
    assert auto_detect_scope_mode(records) == "strict"
