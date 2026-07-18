"""Home-relocation recovery drills: the pre-move backup is the evidence."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from daecore.cli.relocate_commands import (
    HOME_RELOCATION_RECOVERY_ADAPTER as ADAPTER,
)
from daecore.cli.relocate_commands import (
    _relocation_identity_config,
    _write_retired_marker,
)
from daecore.operations.context import current_operation_context
from daecore.operations.recovery import (
    OperationRecoveryError,
    OperationRecoveryRequest,
)

_JOURNAL_ID = 'a1b2c3d4e5f60718293a4b5c6d7e8f90'


@pytest.fixture
def relocate_authority():
    """Admit the offline relocate operation with its exclusive fence."""
    from daecore.operations.admission import admit_operation
    from daecore.operations.context import activate_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    context = admit_operation(
        'daecore.cli.store.relocate.apply',
        initiator=Initiator.CLI,
    )
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    context._set_offline_phase('rollback')
    try:
        with activate_operation_context(context):
            yield
    finally:
        context.close()


def _request():
    return OperationRecoveryRequest(
        operation_type='daecore.cli.store.relocate.apply',
        journal_kind='home-relocation-v1',
        journal_id=_JOURNAL_ID,
        manifest_hash='a' * 64,
        manifest_phase='cutover',
        frozen_identity_sha256='b' * 64,
    )


@pytest.fixture
def interrupted_move(tmp_path: Path):
    """A relocation crashed mid-move: source partially deleted, target holds
    a partial copy, and the retired-marked backup binds the journal."""
    source = tmp_path / 'daecore-home'
    source.mkdir()
    (source / 'memory').mkdir()
    (source / 'memory' / 'records.jsonl').write_text(
        '{"id": "r1"}\n', encoding='utf-8',
    )
    (source / 'config.toml').write_text('schema_version = 1\n', encoding='utf-8')

    backup = tmp_path / 'daecore-home.backup-20260718T000000Z'
    backup.mkdir()
    _write_retired_marker(
        backup,
        source,
        journal_id=_JOURNAL_ID,
        target=tmp_path / 'new-home',
    )
    shutil.copytree(source, backup, dirs_exist_ok=True)

    # The crash: the cross-volume move copied config.toml to the target and
    # already deleted it (and the index) from the source.
    target = tmp_path / 'new-home'
    target.mkdir()
    shutil.copy2(source / 'config.toml', target / 'config.toml')
    (source / 'config.toml').unlink()

    return _relocation_identity_config(source), source, backup, target


class HomeRelocationRecoveryTests:
    def test_rollback_restores_missing_files_and_keeps_marker_out(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, backup, target = interrupted_move
        context = current_operation_context()
        request = _request()

        plan = ADAPTER.inspect(config, request)
        assert plan.disposition == 'roll_back'
        assert plan.expected_identity_sha256 == request.frozen_identity_sha256

        again = ADAPTER.inspect(config, request)
        assert again.evidence_sha256 == plan.evidence_sha256

        ADAPTER.apply(config, plan, operation_context=context)
        assert (source / 'config.toml').read_text(encoding='utf-8') == (
            'schema_version = 1\n'
        )
        assert (source / 'memory' / 'records.jsonl').is_file()
        assert not (source / 'daecore.retired.json').exists()
        # The backup and the interrupted target copy both survive.
        assert (backup / 'daecore.retired.json').is_file()
        assert (target / 'config.toml').is_file()

        post_apply = ADAPTER.inspect(config, request)
        assert post_apply.evidence_sha256 == plan.evidence_sha256

        ADAPTER.finalize(config, plan, operation_context=context)
        assert backup.is_dir()

    def test_apply_never_overwrites_a_file_still_present_in_source(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, _backup, _target = interrupted_move
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())

        before = (source / 'memory' / 'records.jsonl').read_bytes()
        ADAPTER.apply(config, plan, operation_context=context)
        assert (source / 'memory' / 'records.jsonl').read_bytes() == before

    def test_apply_refuses_a_divergent_file_still_present_in_source(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, _backup, _target = interrupted_move
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())
        records = source / 'memory' / 'records.jsonl'
        records.write_text('{"id": "unexpected"}\n', encoding='utf-8')

        with pytest.raises(OperationRecoveryError, match='conflicts'):
            ADAPTER.apply(config, plan, operation_context=context)

    def test_snapshot_digest_binds_empty_directories(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, _source, backup, _target = interrupted_move
        empty = backup / 'empty-state'
        empty.mkdir()
        before = ADAPTER.inspect(config, _request())

        empty.rmdir()
        after = ADAPTER.inspect(config, _request())

        assert after.artifact_sha256 != before.artifact_sha256

    def test_apply_restores_a_directory_symlink_without_following_it(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, backup, _target = interrupted_move
        runtime = backup / 'runtime'
        target = runtime / 'runtime-1'
        target.mkdir(parents=True)
        link = runtime / 'current'
        try:
            os.symlink('runtime-1', link, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip('directory symlinks are unavailable on this host')

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        restored = source / 'runtime' / 'current'
        assert restored.is_symlink()
        assert os.readlink(restored) == os.readlink(link)

    def test_inspect_refuses_without_exactly_one_bound_backup(
        self,
        relocate_authority: None,
        interrupted_move,
        tmp_path: Path,
    ) -> None:
        config, source, backup, _target = interrupted_move

        twin = tmp_path / 'daecore-home.backup-20260718T000001Z'
        shutil.copytree(backup, twin)
        with pytest.raises(OperationRecoveryError, match='exactly one'):
            ADAPTER.inspect(config, _request())

        shutil.rmtree(twin)
        shutil.rmtree(backup)
        with pytest.raises(OperationRecoveryError, match='exactly one'):
            ADAPTER.inspect(config, _request())

    def test_inspect_ignores_a_backup_bound_to_another_journal(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        _config, source, backup, _target = interrupted_move
        marker = backup / 'daecore.retired.json'
        payload = json.loads(marker.read_text(encoding='utf-8'))
        payload['journal_id'] = 'f' * 32
        marker.write_text(json.dumps(payload), encoding='utf-8')

        with pytest.raises(OperationRecoveryError, match='exactly one'):
            ADAPTER.inspect(
                _relocation_identity_config(source), _request(),
            )

    def test_inspect_refuses_a_symlinked_backup_root(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, _source, backup, _target = interrupted_move
        real = backup.with_name(backup.name + '-real')
        backup.rename(real)
        try:
            os.symlink(real.name, backup, target_is_directory=True)
        except (NotImplementedError, OSError):
            real.rename(backup)
            pytest.skip('directory symlinks are unavailable on this host')

        with pytest.raises(OperationRecoveryError, match='real directory'):
            ADAPTER.inspect(config, _request())

    def test_recovery_config_resolves_source_through_the_target_marker(
        self,
        interrupted_move,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """After the profile/marker flip, a fresh shell resolves the TARGET
        home; the target's relocation.json still names the source, and the
        journal-bound backup next to it proves the resolution."""
        from daecore.cli.maintenance_commands import _relocation_source_home

        _config, source, _backup, target = interrupted_move
        (target / 'relocation.json').write_text(
            json.dumps({'source': str(source), 'target': str(target)}),
            encoding='utf-8',
        )
        monkeypatch.setenv('DAECORE_HOME', str(target))
        assert _relocation_source_home(_JOURNAL_ID) == source

        monkeypatch.setenv('DAECORE_HOME', str(source))
        assert _relocation_source_home(_JOURNAL_ID) == source

    def test_apply_refuses_a_backup_changed_after_adjudication(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, backup, _target = interrupted_move
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())

        (backup / 'memory' / 'records.jsonl').write_text(
            '{"id": "tampered"}\n', encoding='utf-8',
        )
        with pytest.raises(OperationRecoveryError, match='changed after'):
            ADAPTER.apply(config, plan, operation_context=context)
        assert not (source / 'config.toml').exists()
