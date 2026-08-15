from __future__ import annotations

import io

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def _open_finding(ledger) -> None:
    from daecore.assurance.events import AssuranceEventType

    ledger.append(
        AssuranceEventType.FINDING_OPENED,
        {
            "issue_key": "background.services:global",
            "occurrence_id": "occ-repair-inbox",
            "health_id": "background.services.health",
            "state": "open",
            "reason_code": "daemon_runtime_stale",
            "evidence_digest": "a" * 64,
        },
        correlation_id="corr-repair-inbox",
    )


def test_inbox_discovers_consent_work_without_exposing_finding_ids(tmp_path) -> None:
    from daecore.assurance.repair.builtin import build_builtin_repair_registry
    from daecore.assurance.repair.engine import RepairEngine
    from daecore.doctor.repair.inbox import RepairInbox
    from daecore.doctor.repair.render import render_candidate
    from daecore.storage.meta_store import open_meta_store

    store = open_meta_store(tmp_path, b"r" * 32)
    try:
        ledger = store.assurance_ledger()
        _open_finding(ledger)
        registry = build_builtin_repair_registry()
        inbox = RepairInbox(ledger, registry, RepairEngine(ledger, registry))

        candidates = inbox.candidates()
        assert len(candidates) == 1
        assert candidates[0].binding.recipe.recipe_id == "daemon.stale-runtime.replace"

        output = io.StringIO()
        render_candidate(candidates[0], stream=output)
        text = output.getvalue()
        assert "Replace the stale background service" in text
        assert "Impact" in text
        assert "Expected duration" in text
        assert "Recovery" in text
        assert "occ-repair-inbox" not in text
        assert "background.services:global" not in text
    finally:
        store.close()


def test_noninteractive_missing_input_is_a_skip_not_consent(monkeypatch) -> None:
    from contextlib import contextmanager
    from types import SimpleNamespace

    from daecore.assurance.repair.builtin import build_builtin_repair_registry
    from daecore.doctor.repair.contracts import RepairCandidate
    from daecore.doctor.repair.session import run_repair_inbox

    registry = build_builtin_repair_registry()
    candidate = RepairCandidate(
        registry.require("daemon.stale-runtime.replace"),
        "background.services:global",
        "occ-repair-inbox",
        "global",
        "daemon_runtime_stale",
    )
    admitted: list[object] = []

    class Inbox:
        def __init__(self, *_args):
            pass

        @staticmethod
        def candidates():
            return (candidate,)

        @staticmethod
        def active_work():
            return ()

        @staticmethod
        def admit(value):
            admitted.append(value)
            raise AssertionError("a skipped repair must not be admitted")

    @contextmanager
    def authority(**_kwargs):
        yield SimpleNamespace(home=None, ledger=object())

    monkeypatch.setattr(
        "daecore.doctor.repair.session.open_assurance_authority",
        authority,
    )
    monkeypatch.setattr("daecore.doctor.repair.session.RepairInbox", Inbox)
    output = io.StringIO()

    code = run_repair_inbox(
        stream=output,
        prompt=lambda *_args, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("non-interactive")
        ),
    )

    assert code is True
    assert admitted == []
    assert "Skipped" in output.getvalue()


def test_missing_daemon_runs_admitted_repair_in_foreground(tmp_path) -> None:
    from daecore.assurance.repair.engine import RepairWork
    from daecore.doctor.repair.session import _follow

    queued = RepairWork(
        work_id="RW-foreground",
        recipe_id="repair.foreground",
        issue_key="issue:global",
        occurrence_id="occ-foreground",
        scope_ref="global",
        precondition_digest="a" * 64,
        state="queued",
        attempt=0,
        last_step=None,
        reason_code=None,
    )
    verified = RepairWork(
        work_id=queued.work_id,
        recipe_id=queued.recipe_id,
        issue_key=queued.issue_key,
        occurrence_id=queued.occurrence_id,
        scope_ref=queued.scope_ref,
        precondition_digest=queued.precondition_digest,
        state="verified",
        attempt=1,
        last_step="apply",
        reason_code=None,
    )

    class Engine:
        calls: list[str] = []

        @classmethod
        def run(cls, work_id):
            cls.calls.append(work_id)
            return verified

    output = io.StringIO()
    result = _follow(
        object(),
        Engine(),
        queued,
        "Foreground repair",
        home=tmp_path,
        stream=output,
        worker_available=lambda _home: False,
        sleep=lambda _seconds: None,
    )

    assert result.state == "verified"
    assert Engine.calls == [queued.work_id]
    assert "Running in this command" in output.getvalue()
    assert "Queued safely" not in output.getvalue()
