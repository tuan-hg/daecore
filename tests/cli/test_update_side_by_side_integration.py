"""Runtime retention after the candidate-owned data transaction commits.

Real installed subprocess and relay continuity are qualified by the installation
verifier. These tests keep the local pointer, event, and collection fault signal.
"""

import json

from daecore.daemon import runtime
from daecore.daemon.runtime_retirement import collect_runtime_artifacts
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import transaction
from daecore.runtime_use import RuntimeUsePin
from tests.daemon.test_update_transaction import installation as _installation_fixture

installation = _installation_fixture


def test_committed_update_releases_predecessors_after_their_users_exit(installation):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    item = installation

    def collect():
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
            return collect_runtime_artifacts(item.home)

    historical = item.home / "runtime" / "daecore-0.1.0"
    historical.mkdir()
    (historical / "old-package").write_text("old")
    runtime.enroll_runtime(historical)
    untracked = item.home / 'runtime' / 'daecore-untracked'
    untracked.mkdir()
    (untracked / 'keep').write_text('unknown process ownership')
    with RuntimeUsePin(item.old):
        transaction._execute(item.payload, item.directory)
        assert runtime.current_target() == item.candidate
        collect()
        assert item.old.is_dir() and item.candidate.is_dir()
        assert not historical.exists()
    collect()
    assert not item.old.exists()
    assert item.candidate.is_dir()
    assert (untracked / 'keep').read_text() == 'unknown process ownership'
    events = [
        json.loads(line) for line in (item.home / "daemon_events.jsonl").read_text().splitlines()
    ]
    selected = [event for event in events if event.get("kind") == "update.installed"]
    assert len(selected) == 1
    assert selected[0]["target_dir"] == str(item.candidate)
    assert selected[0]["prior_dir"] == str(item.old)


def test_collection_failure_keeps_the_verified_result_and_completion_event(
    installation, monkeypatch
):
    from daecore.daemon import runtime_retirement

    item = installation
    def fail(*args, **kwargs):
        raise OSError("collection unavailable")

    monkeypatch.setattr(runtime_retirement, "gc_runtimes", fail)
    transaction._execute(item.payload, item.directory)
    assert runtime.current_target() == item.candidate
    assert not update_journal.active_path().exists()
    result = json.loads((item.directory / "result.json").read_text())
    assert result['status'] == 'committed'
    assert 'cleanup is pending' in result['detail']
    state = update_journal.read_state(item.directory)
    assert state['completion_reported'] is True
    assert any('collection unavailable' in note for note in state['cleanup_notes'])
    events = [json.loads(line) for line in (item.home / 'daemon_events.jsonl').read_text().splitlines()]
    assert len([event for event in events if event.get('kind') == 'update.installed']) == 1
