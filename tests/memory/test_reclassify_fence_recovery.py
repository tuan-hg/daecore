"""A clean re-stamp refusal after cutover must not strand maintenance."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.daemon import classifier_transition
from daecore.daemon.maintenance.records import MaintenancePhase
from daecore.memory import reclassification as memory


class _Fence:
    def __init__(self, operation_context) -> None:
        self.operation_context = operation_context
        self.manifest = SimpleNamespace(phase=MaintenancePhase.FENCED)
        self.reopened = False
        self.evidence = None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def mark_cutover(self):
        self.manifest.phase = MaintenancePhase.CUTOVER

    def verify_current_and_reopen(self, *, evidence):
        self.evidence = evidence
        self.reopened = True

    def verify_frozen_and_reopen(self, *, evidence):
        raise AssertionError(f'cutover failure used frozen identity: {evidence}')


@pytest.mark.parametrize('failure_stage', ['scan', 'commit'])
def test_restamp_failure_after_first_mutation_boundary_reopens_current_state(
    tmp_path, monkeypatch, failure_stage,
):
    config = SimpleNamespace(index_path=tmp_path / 'missing-index.db', memory_root=tmp_path / 'projects')
    record = SimpleNamespace(content_type='observation', content='record')

    def _records(include_inactive):
        assert include_inactive
        if failure_stage == 'scan':
            raise ValueError('record scan isolated invalid bytes')
        return [record]

    store = SimpleNamespace(
        memory_dir=tmp_path / 'memory',
        list_records=_records,
        close=lambda: None,
    )
    captured: dict[str, _Fence] = {}

    def _enter(_config, *, operation_context, **_kwargs):
        fence = _Fence(operation_context)
        captured['fence'] = fence
        return fence

    monkeypatch.setattr('daecore.cli.common._load_config', lambda _args: config)
    monkeypatch.setattr('daecore.memory.store.MemoryStore', lambda _config, **_kwargs: store)
    monkeypatch.setattr(
        memory,
        'owed_classifier_transition',
        lambda _config: memory.ClassifierTransitionPlan(
            current_version='old',
            target_version='new',
            journal_id='classifier-test',
        ),
    )
    monkeypatch.setattr(classifier_transition, '_corpus_reclassify_scope', lambda *_a, **_k: ([], 0))
    monkeypatch.setattr(
        'daecore.held_lock.acquire_held_lock',
        lambda _path: nullcontext(),
    )
    monkeypatch.setattr(
        'daecore.daemon.fence.enter_offline_maintenance', _enter,
    )
    monkeypatch.setattr(
        'daecore.operations.runtime.domain_operation_scope',
        lambda _operation_type: nullcontext(
            SimpleNamespace(require=lambda *_args: None),
        ),
    )
    monkeypatch.setattr(
        'daecore.storage.index.generations.index_exists', lambda _path: False,
    )
    monkeypatch.setattr(
        'daecore.memory.facet_restamp.needs_facet_restamp', lambda _record: False,
    )
    monkeypatch.setattr(
        'daecore.memory.facet_restamp.backup_store', lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        'daecore.memory.facet_restamp.restamp_records',
        lambda *_a, **_k: (_ for _ in ()).throw(ValueError('became unavailable')),
    )
    monkeypatch.setattr(
        'daecore.inference.roles.classifier.load_default',
        lambda: SimpleNamespace(version='test'),
    )
    monkeypatch.setattr('daecore.paths.home', lambda: tmp_path)

    class _Progress:
        def __init__(self, *_args, **_kwargs):
            pass

        def __enter__(self):
            return SimpleNamespace(update=lambda _done: None)

        def __exit__(self, *_args):
            return None

    monkeypatch.setattr('daecore.term.Progress', _Progress)

    from daecore.cli.memory_commands.reclassify import cmd_reclassify

    rc = cmd_reclassify(
        SimpleNamespace(dry_run=False, json=False),
    )

    fence = captured['fence']
    assert rc == exit_codes.FAILED
    assert fence.reopened
    assert fence.evidence['outcome'] == 'restamp-publication-owed'
    assert fence.evidence['error_type'] == 'ValueError'


def test_recovery_refuses_an_obligation_that_reappears_before_return(
    tmp_path,
    monkeypatch,
    offline_store_replacement_authority,
) -> None:
    from daecore.operations.context import current_operation_context

    transition = memory.ClassifierTransitionPlan("old", "new", "classifier-test")
    obligations = iter((transition, transition))
    store = SimpleNamespace(memory_dir=tmp_path, close=lambda: None)
    monkeypatch.setattr(memory, "owed_classifier_transition", lambda _cfg: next(obligations))
    monkeypatch.setattr(
        classifier_transition,
        "_execute_classifier_transition_locked",
        lambda **_kwargs: classifier_transition.ClassifierTransitionStatus.COMPLETED,
    )
    monkeypatch.setattr("daecore.memory.store.MemoryStore", lambda _cfg, **_kwargs: store)
    monkeypatch.setattr(
        "daecore.held_lock.acquire_held_lock",
        lambda _path: nullcontext(),
    )
    monkeypatch.setattr(
        "daecore.storage.index.generations.generation_lease",
        lambda _path: nullcontext(),
    )

    with pytest.raises(RuntimeError, match="outstanding obligation"):
        classifier_transition.recover_classifier_transition(
            SimpleNamespace(index_path=tmp_path / "index.db", memory_root=tmp_path / 'projects'),
            "classifier-test",
            fence=SimpleNamespace(operation_context=current_operation_context()),
        )
