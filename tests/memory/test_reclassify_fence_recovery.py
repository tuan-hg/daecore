"""A clean re-stamp refusal after cutover must not strand maintenance."""
from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes
from daecore.cli import memory_commands as memory
from daecore.daemon.maintenance.manifest import MaintenancePhase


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
    config = SimpleNamespace(index_path=tmp_path / 'missing-index.db')
    record = SimpleNamespace(content_type='observation', content='record')

    def _records(include_inactive):
        assert include_inactive
        if failure_stage == 'scan':
            raise ValueError('record scan isolated invalid bytes')
        return [record]

    store = SimpleNamespace(
        memory_dir=tmp_path / 'memory',
        list_records=_records,
    )
    captured: dict[str, _Fence] = {}

    def _enter(_config, *, operation_context, **_kwargs):
        fence = _Fence(operation_context)
        captured['fence'] = fence
        return fence

    monkeypatch.setattr(memory, '_load_config', lambda _args: config)
    monkeypatch.setattr(memory, '_memory_store', lambda _args, _config=None: store)
    monkeypatch.setattr(memory, '_corpus_reclassify_scope', lambda *_a, **_k: ([], 0))
    monkeypatch.setattr(
        'daecore.daemon.filelock.acquire_held_lock',
        lambda _path: nullcontext(),
    )
    monkeypatch.setattr(
        'daecore.daemon.maintenance.fence.enter_offline_maintenance', _enter,
    )
    monkeypatch.setattr(
        'daecore.operations.runtime.domain_operation_scope',
        lambda _operation_type: nullcontext(
            SimpleNamespace(require=lambda *_args: None),
        ),
    )
    monkeypatch.setattr(
        'daecore.storage.index_generations.index_exists', lambda _path: False,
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
        'daecore.inference.classifier.load_default',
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

    rc = memory.cmd_reclassify(
        SimpleNamespace(all_workspaces=True, dry_run=False),
    )

    fence = captured['fence']
    assert rc == exit_codes.FAILED
    assert fence.reopened
    assert fence.evidence['outcome'] == 'restamp-publication-owed'
    assert fence.evidence['error_type'] == 'ValueError'
