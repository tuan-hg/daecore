"""Tests for `daecore demo` — DEC-14.5 substantive demonstration."""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path


def _make_args(*, ts: str | None, keep: bool = False, duration: int = 10, name: str = 'local') -> argparse.Namespace:
    return argparse.Namespace(
        name=name,
        duration_minutes=duration,
        keep=keep,
        ts=ts,
    )


def _read_events(home: Path) -> list[dict]:
    events_path = home / 'memory' / 'events.jsonl'
    if not events_path.exists():
        return []
    rows: list[dict] = []
    for line in events_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


def _read_records(home: Path) -> list[dict]:
    records_path = home / 'memory' / 'records.jsonl'
    if not records_path.exists():
        return []
    rows: list[dict] = []
    for line in records_path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        rows.append(json.loads(line))
    return rows


# ---------------------------------------------------------------------------
# Legacy contract: build_demo_plan returns 30 seed records spanning all 10
# content_types and lists the demo steps.
# ---------------------------------------------------------------------------


def test_demo_scripted_flow_uses_sandbox_home(tmp_path):
    from daecore.demo.scripted_flow import build_demo_plan

    plan = build_demo_plan(tmp_path / "demo-home", duration_minutes=10)

    assert str(plan.home).startswith(str(tmp_path))
    assert len(plan.seed_records) == 30
    assert {"recall", "remember", "supersede", "annotate"}.issubset(set(plan.steps))


def test_demo_records_loaded():
    """Pre-load corpus = 30 records spanning all 10 content_types."""
    from daecore.demo.scripted_flow import CONTENT_TYPES, build_demo_plan

    plan = build_demo_plan(Path("/tmp/unused"), duration_minutes=10)
    assert len(plan.seed_records) == 30
    types_seen = {r['content_type'] for r in plan.seed_records}
    assert types_seen == set(CONTENT_TYPES)
    # Exactly 3 records per content_type.
    counts: dict[str, int] = {}
    for r in plan.seed_records:
        counts[r['content_type']] = counts.get(r['content_type'], 0) + 1
    assert all(v == 3 for v in counts.values()), counts


# ---------------------------------------------------------------------------
# cmd_demo end-to-end behavior.
# ---------------------------------------------------------------------------


def test_demo_creates_isolated_home(monkeypatch, tmp_path):
    """With --keep + --ts fixed, sandbox lives at predictable path; ~/.daecore untouched."""
    from daecore.cli.demo_commands import cmd_demo

    # Redirect tempfile.gettempdir() to a controlled location so the test can assert
    # the exact sandbox path without polluting the real %TEMP%.
    fake_temp = tmp_path / 'temp'
    fake_temp.mkdir()
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(fake_temp))

    # Sentinel marker in the operator's real ~/.daecore (or its stand-in) to
    # confirm the demo never touches it.
    fake_home = tmp_path / 'fake-user'
    fake_home.mkdir()
    monkeypatch.setenv('USERPROFILE', str(fake_home))
    monkeypatch.setenv('HOME', str(fake_home))
    real_daecore = fake_home / '.daecore'
    real_daecore.mkdir()
    sentinel = real_daecore / 'sentinel.txt'
    sentinel.write_text('do not touch', encoding='utf-8')

    args = _make_args(ts='fixed-001', keep=True)
    rc = cmd_demo(args)
    assert rc == 0

    expected_home = fake_temp / 'daecore-demo-fixed-001'
    assert expected_home.exists(), f"expected sandbox at {expected_home}"
    assert (expected_home / 'memory' / 'records.jsonl').exists()

    # Operator's real ~/.daecore must be untouched.
    assert sentinel.read_text(encoding='utf-8') == 'do not touch'
    assert list(real_daecore.iterdir()) == [sentinel]


def test_demo_exercises_all_seven_subsystems(monkeypatch, tmp_path):
    """After --keep, events.jsonl has demo_subsystem markers for all seven steps."""
    from daecore.cli.demo_commands import cmd_demo
    from daecore.demo.scripted_flow import DEMO_STEPS, DEMO_SUBSYSTEM_META_KEY

    fake_temp = tmp_path / 'temp'
    fake_temp.mkdir()
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(fake_temp))

    args = _make_args(ts='fixed-002', keep=True)
    rc = cmd_demo(args)
    assert rc == 0

    home = fake_temp / 'daecore-demo-fixed-002'
    events = _read_events(home)
    subsystems_marked = {
        (ev.get('metadata') or {}).get(DEMO_SUBSYSTEM_META_KEY)
        for ev in events
    }
    subsystems_marked.discard(None)
    expected = set(DEMO_STEPS)
    assert expected.issubset(subsystems_marked), (
        f"missing subsystems: {expected - subsystems_marked}; "
        f"observed: {subsystems_marked}"
    )


def test_demo_cleanup_default(monkeypatch, tmp_path):
    """Without --keep, the sandbox is removed after the run."""
    from daecore.cli.demo_commands import cmd_demo

    fake_temp = tmp_path / 'temp'
    fake_temp.mkdir()
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(fake_temp))

    args = _make_args(ts='fixed-003', keep=False)
    rc = cmd_demo(args)
    assert rc == 0

    home = fake_temp / 'daecore-demo-fixed-003'
    assert not home.exists(), f"sandbox should be cleaned up, but {home} remains"


def test_demo_default_ts_is_unique(monkeypatch, tmp_path):
    """Without --ts, the sandbox name embeds an int millis timestamp."""
    from daecore.cli.demo_commands import cmd_demo

    fake_temp = tmp_path / 'temp'
    fake_temp.mkdir()
    monkeypatch.setattr(tempfile, 'gettempdir', lambda: str(fake_temp))

    before = int(time.time() * 1000)
    args = _make_args(ts=None, keep=True)
    rc = cmd_demo(args)
    after = int(time.time() * 1000)
    assert rc == 0

    matches = list(fake_temp.glob('daecore-demo-*'))
    assert len(matches) == 1, matches
    suffix = matches[0].name.removeprefix('daecore-demo-')
    assert suffix.isdigit(), f"non-deterministic suffix should be numeric millis: {suffix}"
    assert before <= int(suffix) <= after + 1
