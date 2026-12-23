"""What status and Doctor name for an index whose control files cannot be read repairs it.

Real: adding a folder, the index files, `daecore refresh --all`, status and a whole Doctor run. The embedding model
is a double.
"""
from __future__ import annotations

import json
from argparse import Namespace

import pytest

from daecore.storage.index.pointer import (
    GenerationSchemaError,
    generation_activation_marker,
    pointer_path,
)

pytestmark = pytest.mark.usefixtures('isolated_daecore_home', 'controlled_embedder', 'index_and_store_write_authority')


def _rewrite(path, **changes):
    path.write_text(json.dumps({**json.loads(path.read_text(encoding='utf-8')), **changes}), encoding='utf-8')


def _index_unreadable(folder) -> bool:
    from daecore.status.snapshot import build_status_snapshot

    return 'index_generation_unreadable' in build_status_snapshot(requested_root=folder).degradation


def _doctor():
    """Doctor's three index checks, by name."""
    from daecore.doctor.session import run_doctor
    from daecore.paths import home

    records = {record.provider_id: record for record in run_doctor(home_dir=home()).scan.providers}
    return {name: records[f'index.{name}.provider'] for name in ('retrieval', 'workspace_files', 'workspace_folders')}


def _doctor_is_satisfied() -> bool:
    return {name: record.reason_code for name, record in _doctor().items()} == {
        'retrieval': 'retrieval_generation_verified', 'workspace_files': 'workspace_files_current',
        'workspace_folders': 'workspace_folders_listed'}


def _explained_by(reason: str) -> str:
    """The fix Doctor shows for ``reason``, once the other two checks point their reader to it."""
    from daecore.doctor.findings import action_for_reason

    found = _doctor()
    assert found['retrieval'].reason_code == reason
    assert found['workspace_files'].reason_code == found['workspace_folders'].reason_code == 'index_not_checked'
    return action_for_reason(reason)


@pytest.fixture
def indexed(tmp_path, isolated_daecore_home):
    """The base path of an index over one added folder, which status can read."""
    from daecore.cli.commands.add import cmd_add

    folder = tmp_path / 'repo'
    (folder / 'docs').mkdir(parents=True)
    (folder / 'docs' / 'note.md').write_text('# Note\n\nOne lesson worth finding.\n', encoding='utf-8')
    isolated_daecore_home.mkdir(exist_ok=True)
    assert cmd_add(Namespace(path=str(folder), yes=True)) == 0
    assert not _index_unreadable(tmp_path) and _doctor_is_satisfied()
    return isolated_daecore_home / 'index.db'


def _refresh_all():
    from daecore.cli.commands.retrieval.refresh import cmd_refresh

    return cmd_refresh(Namespace(workspace_root=None, rebuild_global=True))


@pytest.mark.parametrize('damage', [
    lambda base: pointer_path(base).unlink(),
    lambda base: pointer_path(base).write_bytes(b'{'),
    lambda base: _rewrite(pointer_path(base), filename='index.db.gen-9999'),
], ids=['missing', 'malformed', 'names a missing file'])
def test_a_refresh_repairs_a_damaged_index_pointer(indexed, tmp_path, damage):
    damage(indexed)
    assert _index_unreadable(tmp_path)
    assert _explained_by('retrieval_index_unusable') == 'Run `daecore refresh --all`.'
    assert _refresh_all() == 0
    assert not _index_unreadable(tmp_path) and _doctor_is_satisfied()


@pytest.mark.parametrize('control_file', [pointer_path, generation_activation_marker])
def test_a_refresh_names_the_index_file_a_newer_version_wrote(indexed, tmp_path, control_file):
    """A newer version's index must survive, so the refresh stops instead of rebuilding over it."""
    path = control_file(indexed)
    _rewrite(path, schema=999)
    written = path.read_bytes()
    assert _index_unreadable(tmp_path)
    with pytest.raises(GenerationSchemaError, match=path.name):
        _refresh_all()
    assert path.read_bytes() == written and _index_unreadable(tmp_path)


@pytest.mark.parametrize('damage', [
    lambda base: _rewrite(pointer_path(base), schema=999),
    lambda base: _rewrite(generation_activation_marker(base), schema=999),
    lambda base: generation_activation_marker(base).write_bytes(b'{'),
], ids=['pointer', 'activation record', 'damaged activation record'])
def test_doctor_names_the_control_file_to_delete_and_that_repairs_the_index(indexed, tmp_path, damage):
    damage(indexed)
    fix = _explained_by('retrieval_index_format_unknown')
    assert fix.startswith('Delete the file named here, then run `daecore refresh --all`.')
    [detail] = _doctor()['retrieval'].details
    [named] = [path for path in (pointer_path(indexed), generation_activation_marker(indexed)) if str(path) in detail]
    named.unlink()
    assert _refresh_all() == 0
    assert not _index_unreadable(tmp_path) and _doctor_is_satisfied()
