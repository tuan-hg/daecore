"""The command status names for an unreadable index repairs it, or says which file stopped it.

Real: adding a folder, the index files, `daecore refresh --all` and status. The embedding model is a double.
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


@pytest.fixture
def indexed(tmp_path, isolated_daecore_home):
    """The base path of an index over one added folder, which status can read."""
    from daecore.cli.commands.add import cmd_add

    folder = tmp_path / 'repo'
    (folder / 'docs').mkdir(parents=True)
    (folder / 'docs' / 'note.md').write_text('# Note\n\nOne lesson worth finding.\n', encoding='utf-8')
    isolated_daecore_home.mkdir(exist_ok=True)
    assert cmd_add(Namespace(path=str(folder), yes=True)) == 0
    assert not _index_unreadable(tmp_path)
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
    assert _refresh_all() == 0
    assert not _index_unreadable(tmp_path)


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
