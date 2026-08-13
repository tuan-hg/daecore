"""Verified write-queue residue removal — `doctor --fix` for plaintext-at-rest."""
from __future__ import annotations

import json
from pathlib import Path


def _write_queue(home: Path, records: list[dict]) -> Path:
    projects = home / 'projects'
    projects.mkdir(parents=True, exist_ok=True)
    path = projects / 'write_queue.wal.jsonl'
    path.write_text(
        ''.join(json.dumps(record) + '\n' for record in records),
        encoding='utf-8',
    )
    return path


def _ctx(tmp_path: Path, **kwargs):
    from daecore.doctor.remediation._common import RemediationContext

    return RemediationContext(project_root=tmp_path, **kwargs)


def _stub_store(monkeypatch, served_ids: set[str]) -> None:
    from daecore.memory import store as store_mod

    class _Store:
        def __init__(self, _config, create=True):
            del create

        def get(self, record_id):
            return object() if record_id in served_ids else None

    monkeypatch.setattr(store_mod, 'MemoryStore', _Store)


def test_verify_lines_reports_blocking_ids_only(tmp_path):
    from daecore.doctor.remediation.encryption import _verify_lines_served

    path = _write_queue(tmp_path, [
        {'id': 'mem_served', 'content': 'secret body'},
        {'id': 'mem_missing', 'content': 'other body'},
    ])
    path.write_text(
        path.read_text(encoding='utf-8') + 'not-json\n\n', encoding='utf-8',
    )
    verified, blocking = _verify_lines_served(
        path, lambda record_id: record_id == 'mem_served',
    )
    assert verified == 1
    assert blocking == ['mem_missing', '<unparseable line>']
    # Blocking output never carries record bodies.
    assert all('body' not in entry for entry in blocking)


def test_fully_served_queue_is_removed(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.doctor.remediation.encryption import (
        _remediate_plaintext_residue,
    )

    path = _write_queue(tmp_path, [
        {'id': 'mem_a', 'content': 'x'},
        {'id': 'mem_b', 'content': 'y'},
    ])
    _stub_store(monkeypatch, {'mem_a', 'mem_b'})
    outcome = _remediate_plaintext_residue(_ctx(tmp_path))
    assert outcome.status == 'fixed'
    assert '2 record(s) verified served' in outcome.detail
    assert not path.exists()


def test_unserved_record_preserves_file_and_names_id(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.doctor.remediation.encryption import (
        _remediate_plaintext_residue,
    )

    path = _write_queue(tmp_path, [
        {'id': 'mem_a', 'content': 'x'},
        {'id': 'mem_orphan', 'content': 'y'},
    ])
    _stub_store(monkeypatch, {'mem_a'})
    outcome = _remediate_plaintext_residue(_ctx(tmp_path))
    assert outcome.status == 'skipped'
    assert 'mem_orphan' in outcome.detail
    assert path.exists()
    # Preservation is verbatim: verification must never rewrite the file.
    assert 'mem_orphan' in path.read_text(encoding='utf-8')


def test_dry_run_touches_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.doctor.remediation.encryption import (
        _remediate_plaintext_residue,
    )

    path = _write_queue(tmp_path, [{'id': 'mem_a', 'content': 'x'}])
    outcome = _remediate_plaintext_residue(_ctx(tmp_path, dry_run=True))
    assert outcome.status == 'fixed'
    assert 'dry-run' in outcome.detail
    assert path.exists()


def test_no_residue_is_a_clean_skip(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.doctor.remediation.encryption import (
        _remediate_plaintext_residue,
    )

    outcome = _remediate_plaintext_residue(_ctx(tmp_path))
    assert outcome.status == 'skipped'
    assert 'no write-queue residue' in outcome.detail


def test_store_failure_removes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.doctor.remediation.encryption import (
        _remediate_plaintext_residue,
    )
    from daecore.memory import store as store_mod

    path = _write_queue(tmp_path, [{'id': 'mem_a', 'content': 'x'}])

    class _Broken:
        def __init__(self, _config, create=True):
            raise RuntimeError('keystore locked')

    monkeypatch.setattr(store_mod, 'MemoryStore', _Broken)
    outcome = _remediate_plaintext_residue(_ctx(tmp_path))
    assert outcome.status == 'error'
    assert 'nothing was removed' in outcome.detail
    assert path.exists()


def test_file_appended_during_verification_is_preserved(monkeypatch, tmp_path):
    # The module docstring's live producer: a stale daemon appends between
    # the read and the unlink, and the store reads between them can take
    # seconds. Whatever landed after the read was never verified, so the
    # file must survive this run and be re-verified on the next.
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.doctor.remediation.encryption import (
        _remediate_plaintext_residue,
    )
    from daecore.memory import store as store_mod

    path = _write_queue(tmp_path, [{'id': 'mem_a', 'content': 'x'}])

    class _StoreAppendsMidVerify:
        def __init__(self, _config, create=True):
            del create

        def get(self, record_id):
            del record_id
            with path.open('a', encoding='utf-8') as fh:
                fh.write(json.dumps({'id': 'mem_late', 'content': 'z'}) + '\n')
            return object()

    monkeypatch.setattr(store_mod, 'MemoryStore', _StoreAppendsMidVerify)
    outcome = _remediate_plaintext_residue(_ctx(tmp_path))
    assert outcome.status == 'skipped'
    assert 'changed during verification' in outcome.detail
    assert path.exists()
    assert 'mem_late' in path.read_text(encoding='utf-8')


def test_partial_heal_never_reports_fixed_while_exposure_remains(
    monkeypatch, tmp_path,
):
    # The plaintext-at-rest check also covers the serving index and non-queue
    # residue, and the apply loop never re-runs it after a fix: a green
    # `fixed` here would tell the operator an ACTIVATION-severity exposure is
    # resolved while plaintext is still on disk.
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    from daecore.doctor.checks import encryption as check_mod
    from daecore.doctor.remediation.encryption import (
        _remediate_plaintext_residue,
    )

    path = _write_queue(tmp_path, [{'id': 'mem_a', 'content': 'x'}])
    _stub_store(monkeypatch, {'mem_a'})
    monkeypatch.setattr(
        check_mod, '_serving_index_memory_probe',
        lambda _config: ('exposed', str(tmp_path / 'index.db')),
    )
    outcome = _remediate_plaintext_residue(_ctx(tmp_path))
    # The verified queue file is still removed — only the claim is withheld.
    assert not path.exists()
    assert outcome.status == 'skipped'
    assert 'plaintext exposure remains' in outcome.detail


def test_registry_routes_plaintext_at_rest_to_the_heal():
    from daecore.doctor.remediation import (
        REMEDIATION_REGISTRY,
        SafetyTier,
        _remediate_plaintext_residue,
    )

    entry = REMEDIATION_REGISTRY['plaintext-at-rest']
    # PROMPT, not AUTO: the heal deletes files, so it requires the operator's
    # --yes / TTY confirmation even though every deletion is read-verified.
    assert entry.tier is SafetyTier.PROMPT
    assert entry.fn is _remediate_plaintext_residue
