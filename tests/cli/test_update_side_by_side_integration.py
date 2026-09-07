"""Runtime retention after the candidate-owned data transaction commits.

Real installed subprocess and relay continuity are qualified by the installation
verifier. These tests keep the local pointer, event, and collection fault signal.
"""

import json

import pytest

from daecore.daemon import runtime
from daecore.daemon import update_transaction as transaction
from tests.daemon.test_update_transaction import installation as _installation_fixture

installation = _installation_fixture


def test_committed_update_keeps_one_predecessor_and_records_the_selected_runtime(installation):
    item = installation
    historical = item.home / "runtime" / "daecore-0.1.0"
    historical.mkdir()
    (historical / "old-package").write_text("old")
    transaction._execute(item.payload, item.directory)
    assert runtime.current_target() == item.candidate
    assert item.old.is_dir() and item.candidate.is_dir()
    assert not historical.exists()
    events = [
        json.loads(line) for line in (item.home / "daemon_events.jsonl").read_text().splitlines()
    ]
    selected = [event for event in events if event.get("kind") == "update.installed"]
    assert len(selected) == 1
    assert selected[0]["target_dir"] == str(item.candidate)
    assert selected[0]["prior_dir"] == str(item.old)


def test_collection_failure_keeps_the_decided_candidate_and_retries_only_completion(
    installation, monkeypatch
):
    from daecore.daemon import activation

    item = installation
    collect = activation.gc_runtimes

    def fail(*args, **kwargs):
        raise OSError("collection unavailable")

    monkeypatch.setattr(activation, "gc_runtimes", fail)
    transaction._execute(item.payload, item.directory)
    assert runtime.current_target() == item.candidate
    assert transaction.active_path().exists()
    assert (
        json.loads((item.directory / "result.json").read_text())["status"] == "committed-incomplete"
    )
    monkeypatch.setattr(activation, "gc_runtimes", collect)
    monkeypatch.setattr(
        transaction, "_converge", lambda *args: pytest.fail("committed data replayed")
    )
    transaction._execute(item.payload, item.directory)
    assert runtime.current_target() == item.candidate
    assert not transaction.active_path().exists()
    assert json.loads((item.directory / "result.json").read_text())["status"] == "committed"
