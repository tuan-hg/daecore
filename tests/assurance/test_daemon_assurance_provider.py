from __future__ import annotations

import json


def test_background_state_inspection_rejects_malformed_scheduler_state(tmp_path) -> None:
    from daecore.daemon.assurance_provider import inspect_background_state

    (tmp_path / "scheduler_state.json").write_text(
        json.dumps({"version": 1, "tasks": {"release": "yesterday"}}),
        encoding="utf-8",
    )

    inspection = inspect_background_state(tmp_path)

    assert inspection.state_faults == 1


def test_background_state_inspection_counts_valid_pauses_and_tasks(tmp_path) -> None:
    from daecore.daemon.assurance_provider import inspect_background_state
    from daecore.server.watcher_state import SCHEMA_VERSION

    (tmp_path / "watcher-state.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "corpus_pauses": {"ws-1": {"scope": "ws-1"}},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "scheduler_state.json").write_text(
        json.dumps({"version": 1, "tasks": {"release": 1.0}}),
        encoding="utf-8",
    )

    inspection = inspect_background_state(tmp_path)

    assert inspection.state_faults == 0
    assert inspection.paused_scopes == 1
    assert inspection.scheduler_tasks == 1
