from __future__ import annotations

import json

import pytest


def test_background_state_inspection_rejects_malformed_scheduler_state(tmp_path) -> None:
    from daecore.daemon.assurance_provider.saved_state import inspect_background_state

    (tmp_path / "scheduler_state.json").write_text(
        json.dumps({"version": 1, "tasks": {"release": "yesterday"}}),
        encoding="utf-8",
    )

    inspection = inspect_background_state(tmp_path)

    assert (inspection.task_faults, inspection.pause_faults) == (1, 0)


def test_background_state_inspection_counts_valid_pauses_and_tasks(tmp_path) -> None:
    from daecore.corpus_pause import SCHEMA_VERSION
    from daecore.daemon.assurance_provider.saved_state import inspect_background_state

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
    from daecore.daemon.assurance_provider.saved_state import inspect_background_state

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


@pytest.mark.usefixtures("daemon_scheduler_authority")
@pytest.mark.parametrize("damage", [
    "{this is not valid json}", "[]", "null", '{"version": 1, "tasks": []}', '{"version": 1, "tasks": {"a": "x"}}',
    '{"version": 1, "tasks": {}, "failures": {"a": 5}}', '{"version": 99, "tasks": {}}',
], ids=["not-json", "list", "null", "task-list", "task-text", "failure-number", "other-version"])
def test_the_restart_doctor_names_clears_a_damaged_schedule(tmp_path, damage) -> None:
    """Starting Daecore replays due work, which replaces a schedule Doctor reports as damaged."""
    from daecore.daemon.assurance_provider.saved_state import inspect_background_state
    from daecore.daemon.scheduler import Scheduler
    from daecore.doctor.findings import action_for_reason

    (tmp_path / "scheduler_state.json").write_text(damage, encoding="utf-8")
    assert inspect_background_state(tmp_path).task_faults == 1
    assert "`daecore restart`" in action_for_reason("background_state_invalid")
    scheduler = Scheduler(tmp_path / "scheduler_state.json")
    scheduler.register("any_task", 3600, lambda: None)
    assert scheduler.replay_overdue(now=99.0) == ["any_task"]
    assert inspect_background_state(tmp_path).task_faults == 0


def test_the_full_refresh_doctor_names_clears_an_unreadable_pause_record(monkeypatch, tmp_path) -> None:
    """A finished full refresh clears every pause, so the record Doctor reports as damaged goes too."""
    from daecore.corpus_pause import clear_corpus_pause, read_corpus_pauses
    from daecore.daemon.assurance_provider.saved_state import inspect_background_state
    from daecore.doctor.findings import action_for_reason

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    (tmp_path / "watcher-state.json").write_text("{this is not valid json}", encoding="utf-8")
    assert inspect_background_state(tmp_path).pause_faults == 1
    assert "`daecore refresh --all`" in action_for_reason("live_updates_state_invalid")
    assert clear_corpus_pause() is True  # a full refresh publishes with no workspace scope
    assert inspect_background_state(tmp_path).pause_faults == 0
    assert read_corpus_pauses() == ()
