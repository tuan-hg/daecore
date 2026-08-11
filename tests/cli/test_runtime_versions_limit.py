"""`runtime versions --limit` has one meaning in text and JSON output."""
from __future__ import annotations

import argparse
import json

import pytest

from daecore.cli import exit_codes, runtime_commands
from daecore.daemon.update import read_update_history

EVENT_COUNT = 12  # comfortably more than the default of 5, so `[:-3]` exceeds it


@pytest.fixture
def history_file(tmp_path):
    """Real update events, so an empty result can only be a defect."""
    path = tmp_path / 'daemon_events.jsonl'
    path.write_text(
        ''.join(
            json.dumps({'kind': 'update.applied', 'target_version': f'0.1.{n}'}) + '\n'
            for n in range(EVENT_COUNT)
        ),
        encoding='utf-8',
    )
    return path


def _args(**overrides) -> argparse.Namespace:
    base = {'limit': None, 'json': False, 'config': None}
    base.update(overrides)
    return argparse.Namespace(**base)


@pytest.mark.parametrize('limit', [0, -1])
def test_non_positive_limit_is_refused_in_text_output(limit, capsys):
    code = runtime_commands.cmd_runtime_versions(_args(limit=limit))
    err = capsys.readouterr().err

    assert code == exit_codes.USAGE
    assert '--limit must be 1 or more' in err
    assert str(limit) in err


@pytest.mark.parametrize('limit', [0, -1])
def test_non_positive_limit_is_refused_as_json(limit, capsys):
    code = runtime_commands.cmd_runtime_versions(_args(limit=limit, json=True))
    captured = capsys.readouterr()

    assert code == exit_codes.USAGE
    payload = json.loads(captured.out)
    assert payload['ok'] is False
    assert payload['limit'] == limit
    assert '--limit must be 1 or more' in payload['error']
    assert captured.err == ''


def test_json_limit_caps_history(monkeypatch, capsys):
    seen = []

    monkeypatch.setattr(runtime_commands, '_collect_runtime_targets', lambda: [])
    monkeypatch.setattr(
        runtime_commands,
        'read_update_history',
        lambda *, limit: seen.append(limit) or [{'kind': 'update.applied'}],
    )

    code = runtime_commands.cmd_runtime_versions(_args(limit=3, json=True))

    assert code == exit_codes.OK
    assert seen == [3]
    assert json.loads(capsys.readouterr().out)['history'] == [
        {'kind': 'update.applied'},
    ]


@pytest.mark.parametrize('limit', [0, -3])
def test_reader_refuses_non_positive_limit(limit, history_file):
    with pytest.raises(ValueError, match='limit must be 1 or more'):
        read_update_history(events_path=history_file, limit=limit)


@pytest.mark.parametrize('limit', [1, 3, 12, 99])
def test_positive_limit_caps(limit, history_file):
    rows = read_update_history(events_path=history_file, limit=limit)
    assert len(rows) == min(limit, EVENT_COUNT)


def test_the_default_is_unchanged(history_file):
    assert len(read_update_history(events_path=history_file)) == 5


# Update history moved off `daecore version` (now version-only) onto
# `daecore runtime versions`, which owns the whole side-by-side inventory.
# These two pin the same behaviours on the surface that inherited them:
# history renders when present, and a failed history read is never swallowed.


@pytest.mark.parametrize(
    ("history", "expected"),
    [
        ([], "no update events recorded"),
        (
            [
                {
                    "kind": "update",
                    "timestamp": "2026-07-13T00:00:00Z",
                    "target_version": "0.2.0",
                }
            ],
            "0.2.0",
        ),
    ],
    ids=["empty", "populated"],
)
def test_runtime_versions_reports_optional_update_history(
    monkeypatch,
    capsys,
    history,
    expected,
):
    monkeypatch.setattr(runtime_commands, "_collect_runtime_targets", lambda: [])
    monkeypatch.setattr(
        runtime_commands,
        "read_update_history",
        lambda *, limit: history,
    )

    code = runtime_commands.cmd_runtime_versions(_args())
    out = capsys.readouterr().out

    assert code == exit_codes.OK
    assert "runtime inventory ready" in out
    assert expected in out


def test_runtime_versions_limit_reaches_the_history_reader(monkeypatch, capsys):
    """Explicit and default limits reach the history reader."""
    seen: list[dict] = []

    def _record(**kwargs):
        seen.append(kwargs)
        return []

    monkeypatch.setattr(runtime_commands, "_collect_runtime_targets", lambda: [])
    monkeypatch.setattr(runtime_commands, "read_update_history", _record)

    runtime_commands.cmd_runtime_versions(_args(limit=25))
    runtime_commands.cmd_runtime_versions(_args())

    assert seen == [{"limit": 25}, {"limit": 5}]


@pytest.mark.parametrize(
    "failure", [OSError("history unavailable"), KeyboardInterrupt()],
    ids=["external-failure", "interrupt"],
)
def test_runtime_versions_history_failure_reaches_shared_dispatch_boundary(
    monkeypatch,
    failure,
):
    monkeypatch.setattr(runtime_commands, "_collect_runtime_targets", lambda: [])
    monkeypatch.setattr(
        runtime_commands,
        "read_update_history",
        lambda *, limit: (_ for _ in ()).throw(failure),
    )

    with pytest.raises(type(failure), match=str(failure) or None):
        runtime_commands.cmd_runtime_versions(_args())
