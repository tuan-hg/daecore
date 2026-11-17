from __future__ import annotations

import json

import pytest


def test_background_state_inspection_rejects_malformed_scheduler_state(tmp_path) -> None:
    from daecore.daemon.assurance_provider import inspect_background_state

    (tmp_path / "scheduler_state.json").write_text(
        json.dumps({"version": 1, "tasks": {"release": "yesterday"}}),
        encoding="utf-8",
    )

    inspection = inspect_background_state(tmp_path)

    assert (inspection.task_faults, inspection.pause_faults) == (1, 0)


def test_background_state_inspection_counts_valid_pauses_and_tasks(tmp_path) -> None:
    from daecore.corpus_pause import SCHEMA_VERSION
    from daecore.daemon.assurance_provider import inspect_background_state

    (tmp_path / "watcher-state.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "corpus_pauses": {"ws-1": _PAUSE},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "scheduler_state.json").write_text(
        json.dumps({"version": 1, "tasks": {"release": 1.0}}),
        encoding="utf-8",
    )

    inspection = inspect_background_state(tmp_path)

    assert (inspection.task_faults, inspection.pause_faults) == (0, 0)
    assert inspection.paused_scopes == 1
    assert inspection.scheduler_tasks == 1


_PAUSE = {"scope": "ws-1", "reason": "r", "detail": "d", "required_action": "a", "latched_at": "t"}


@pytest.mark.parametrize(("watcher_state", "faults", "paused"), [
    ({"corpus_pauses": {}}, 0, 0),
    ({}, 0, 0),
    ({"corpus_pauses": {"ws-1": _PAUSE}}, 0, 1),
    ({"corpus_pauses": {"ws-1": {"scope": "ws-1"}}}, 1, 0),
    ({"corpus_pauses": []}, 1, 0),
    ([], 1, 0),
    (None, 1, 0),
], ids=["no-pauses", "no-pause-map", "one-pause", "incomplete-pause", "pause-list", "state-list", "state-null"])
def test_doctor_faults_exactly_the_watcher_state_serving_cannot_read(
    monkeypatch, tmp_path, watcher_state, faults, paused,
) -> None:
    from daecore.corpus_pause import SCHEMA_VERSION, read_corpus_pauses
    from daecore.daemon.assurance_provider import inspect_background_state

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    payload = {"schema_version": SCHEMA_VERSION, **watcher_state} if isinstance(watcher_state, dict) else watcher_state
    state = tmp_path / "watcher-state.json"
    state.write_text(json.dumps(payload), encoding="utf-8")
    before = state.read_bytes()

    inspection = inspect_background_state(tmp_path)

    assert (inspection.pause_faults, inspection.paused_scopes) == (faults, paused)
    unreadable = any(pause.reason == "watcher_state_unreadable" for pause in read_corpus_pauses())
    assert unreadable == bool(faults)
    assert state.read_bytes() == before
