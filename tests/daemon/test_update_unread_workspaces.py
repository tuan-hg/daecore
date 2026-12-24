"""An update checks that the index rebuild it owes can run, before it pauses Daecore."""
from __future__ import annotations

import json
import re
import shlex
import shutil
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.cli.handlers import _build_command_handlers
from daecore.cli.parser.builder import build_parser
from daecore.config import load_config
from daecore.daemon import fence, runtime
from daecore.daemon.maintenance.status import read_maintenance_status
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import proof as update_proof
from daecore.daemon.update import transaction
from daecore.daemon.update.convergence import rebuild_blocker
from daecore.operations.contract import Initiator
from daecore.operations.registry import operation_type_for_cli
from daecore.operations.runtime import operation_scope
from daecore.reconcile import RECONCILE_RULES, package_fingerprints
from daecore.retrieval.build.source_selection import LEFT_OUT, describe_unread
from daecore.storage.index import connections, metadata, pointer
from daecore.workspace.filesystem import parse_root_identity, root_identity
from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry
from daecore.workspace.scope import command_argument
from tests._helpers.workspace_registry import register_workspace, save_registry
from tests.daemon.test_update_transaction import installation as _installation_fixture

installation = _installation_fixture

# Passages cut by other rules: only the files can give the new ones.
FROM_FILES = 'chunking_contract_version'
# Another layout of the index itself, which only a rebuild from the files fills.
NEW_LAYOUT = 'schema_version'
# Other settings, which a copy of the index can take.
BY_COPY = 'authority_geometry_hash'
# Another way to split text into keywords, which a copy does again from the text it stores.
KEYWORDS = 'word_rule'
# Another embedding model.
NEW_MODEL = 'embedder_fingerprint'


class _Indexed:
    """An installation whose index holds one passage each of the workspaces ``notes`` and ``photos``."""

    def __init__(self, item, root: Path, monkeypatch):
        self.item = item
        self.folders = {name: root / name for name in ('notes', 'photos')}
        self.moved = root / 'moved'
        self.pauses = []
        enter = fence.enter_offline_maintenance
        monkeypatch.setattr(fence, 'enter_offline_maintenance',
                            lambda *args, **kwargs: self.pauses.append(1) or enter(*args, **kwargs))

    @property
    def config(self):
        return load_config()

    def owe(self, key: str | None) -> None:
        """Stamp the index as a version with another rule left it, or as the running version's own."""
        config = self.config
        with closing(connections.open_db(config.index_path)) as conn:
            for name, value in package_fingerprints(RECONCILE_RULES, config=config).items():
                metadata.set_meta(conn, name, 'another rule' if name == key else value)
            conn.commit()

    def lose(self, how: str) -> None:
        """Leave the update nothing to read for ``photos``."""
        if how == 'disabled':
            assert self.run('disable photos') == 0
        elif how == 'unlisted':  # Deleted by hand from the workspace list and the settings.
            from tests.indexing.test_global_build import _sync_stanzas

            save_registry(Registry(workspaces=tuple(e for e in load_registry().workspaces if e.display_name != 'photos')))
            _sync_stanzas()
        elif how == 'deleted':
            shutil.rmtree(self.folders['photos'])
        elif how == 'replaced':  # As by a fresh clone. The copy exists beside the original, so it is another folder.
            shutil.copytree(self.folders['photos'], self.moved)
            shutil.rmtree(self.folders['photos'])
            self.moved.rename(self.folders['photos'])
        elif how == 'copied':  # As to another drive, which leaves nothing to prove that the folder is the same.
            shutil.copytree(self.folders['photos'], self.moved)
            shutil.rmtree(self.folders['photos'])
        else:
            self.folders['photos'].rename(self.moved)

    def run(self, command: str) -> int:
        """Run one command, given as the update prints it."""
        args = build_parser().parse_args(shlex.split(command))
        with operation_scope(operation_type_for_cli(args), initiator=Initiator.CLI):
            return _build_command_handlers()[args.cmd](args)

    def holds(self) -> dict[str, int]:
        with closing(connections.open_db_readonly(self.config.index_path, allow_wal=True)) as conn:
            return dict(tuple(row) for row in conn.execute(
                'SELECT workspace_id, count(*) FROM chunks WHERE memory_id IS NULL GROUP BY workspace_id'))

    def update(self) -> dict:
        self.pauses.clear()
        payload, directory = self.item.payload, self.item.directory
        if (directory / 'result.json').exists():
            payload, directory = update_journal.read_request(
                update_journal.prepare_request(SimpleNamespace(**self.item.payload), self.item.candidate))
        transaction._execute(payload, directory)
        return json.loads((directory / 'result.json').read_text(encoding='utf-8'))


@pytest.fixture
def indexed(installation, monkeypatch, tmp_path):
    from daecore.retrieval import embedders, rebuild
    from tests._helpers.build_contract import install_controlled_embedder_assets
    from tests.indexing.test_global_build import (
        _entry,
        _FakeEmbedder,
        _make_workspace,
        _sync_stanzas,
    )

    monkeypatch.setattr(update_proof, 'prove', lambda *_args: None)  # The candidate here is a fixture.
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kwargs: _FakeEmbedder())
    install_controlled_embedder_assets(installation.home, monkeypatch)
    indexed = _Indexed(installation, tmp_path, monkeypatch)
    for name, folder in indexed.folders.items():
        _make_workspace(folder, doc_name=f'{name}.md', body=f'# {name}\n\nWhat the {name} workspace says.\n')
        register_workspace(replace(_entry(f'ws-{name}', folder, name), root_identity=root_identity(folder)))
    _sync_stanzas()
    with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
        rebuild.build_global_index(indexed.config, load_registry())
    indexed.owe(None)
    return indexed


_FOLDER_FIX = ('reconnect the folder, or run `daecore add <new folder>` if it moved '
               'or `daecore remove photos` if it is gone, then run `daecore update`')
_DISABLED_FIX = ('run `daecore enable photos`, or `daecore remove photos` if you no longer need it, '
                 'then run `daecore update`')


@pytest.mark.parametrize('lost, problem, advice, fix', [
    ('deleted', 'the folder of photos is missing ({folder})', _FOLDER_FIX, 'remove'),
    ('moved', 'the folder of photos {moved} ({folder})', _FOLDER_FIX, 'add'),
    ('copied', 'the folder of photos is missing ({folder})', _FOLDER_FIX, 'add'),
    ('moved', 'the folder of photos {moved} ({folder})', _FOLDER_FIX, 'reconnect'),
    ('replaced', 'the folder of photos was replaced by another one ({folder})',
     'run `daecore add {folder}` to use the folder that is there now, then run `daecore update`', 'add'),
    ('disabled', 'photos is disabled', _DISABLED_FIX, 'enable'),
    ('disabled', 'photos is disabled', _DISABLED_FIX, 'remove'),
    ('unlisted', 'ws-photos is not registered',
     'run `daecore remove ws-photos` to clear what is left of it, then run `daecore update`', 'remove'),
])
def test_an_update_that_cannot_read_every_file_changes_nothing_until_its_advice_is_followed(
        indexed, monkeypatch, lost, problem, advice, fix):
    indexed.lose(lost)
    indexed.owe(FROM_FILES)
    before = pointer.read_pointer(indexed.config.index_path), indexed.holds()

    result = indexed.update()

    photos = load_registry().get('ws-photos')
    folder = photos.root_path if photos else ''
    # A move is proven by the folder's number and creation time, which not every system gives.
    moved = 'has moved' if photos and all(parse_root_identity(photos.root_identity)[1:3]) else 'is missing'
    assert (result['status'], indexed.pauses) == ('failed', [])
    assert result['detail'] == ('the search index cannot be rebuilt for this version: a full rebuild reads every file '
                                f'again, but {problem.format(folder=folder, moved=moved)}')
    assert result['repair'] == advice.format(folder=command_argument(folder))
    assert (pointer.read_pointer(indexed.config.index_path), indexed.holds()) == before
    assert runtime.current_target() == indexed.item.old
    assert not read_maintenance_status().active and not update_journal.active_path().exists()

    indexed.owe(None)  # The installed version, which runs the advice, owes its own index nothing.
    if fix == 'reconnect':
        indexed.moved.rename(indexed.folders['photos'])
    else:
        command = next(text for text in re.findall('`daecore ([^`]+)`', result['repair']) if text.startswith(fix))
        command = command.replace('<new folder>', shlex.quote(indexed.moved.as_posix()))
        # Adding a folder that may have moved asks a question which only a person can answer.
        monkeypatch.setattr('sys.stdin', SimpleNamespace(isatty=lambda: True))
        monkeypatch.setattr('builtins.input', lambda *_prompt: 'y')
        assert indexed.run(command if fix == 'enable' or lost in {'moved', 'copied'} else f'{command} --yes') == 0
    indexed.owe(FROM_FILES)

    assert indexed.update()['status'] == 'committed' and indexed.pauses == [1]
    assert indexed.holds() == ({'ws-notes': 1} if fix == 'remove' else {'ws-notes': 1, 'ws-photos': 1})


@pytest.mark.parametrize('rule', [BY_COPY, KEYWORDS])
@pytest.mark.parametrize('lost', ['deleted', 'disabled'])
def test_an_update_that_can_copy_the_index_keeps_a_workspace_it_cannot_read(indexed, lost, rule):
    indexed.lose(lost)
    indexed.owe(rule)

    assert indexed.update()['status'] == 'committed'
    assert indexed.holds() == {'ws-notes': 1, 'ws-photos': 1}


@pytest.mark.parametrize('registered, advice', [
    (['notes', 'photos'], 'run `daecore enable <workspace>` for at least one of them'),
    (['notes'], 'run `daecore enable notes`'),
])
def test_an_update_that_must_rebuild_the_index_needs_one_enabled_workspace(indexed, registered, advice):
    if 'photos' not in registered:
        assert indexed.run('remove photos --yes') == 0
    for name in registered:
        assert indexed.run(f'disable {name}') == 0
    indexed.owe(BY_COPY)

    result = indexed.update()

    assert (result['status'], indexed.pauses) == ('failed', [])
    assert result['detail'] == 'the search index cannot be rebuilt for this version: every workspace is disabled'
    assert result['repair'] == f'{advice}, then run `daecore update`'

    assert indexed.run('enable notes') == 0
    assert indexed.update()['status'] == 'committed'
    assert indexed.holds() == {f'ws-{name}': 1 for name in registered}


def test_an_update_allowed_to_lose_passages_drops_a_workspace_it_cannot_read(indexed, monkeypatch):
    monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
    indexed.lose('deleted')
    indexed.owe(FROM_FILES)

    assert indexed.update()['status'] == 'committed'
    assert indexed.holds() == {'ws-notes': 1}


@pytest.mark.parametrize('lost', ['copied', 'moved', 'replaced'])
def test_a_folder_lost_after_the_check_is_refused_by_the_build_and_the_update_is_undone(indexed, monkeypatch, lost):
    def checked_then_lost(config):
        found = rebuild_blocker(config)
        indexed.lose(lost)
        return found

    monkeypatch.setattr(transaction.update_convergence, 'rebuild_blocker', checked_then_lost)
    indexed.owe(FROM_FILES)

    result = indexed.update()

    assert (result['status'], indexed.pauses) == ('failed-restored', [1])
    # The build refuses in the words the check would have used, had the folder been lost before it.
    problem, fix = rebuild_blocker(indexed.config)
    assert f'{problem}; {fix}, then try again' in result['detail']
    assert indexed.holds() == {'ws-notes': 1, 'ws-photos': 1}


def test_only_a_rebuild_from_the_files_needs_every_workspace_the_index_holds(indexed, monkeypatch, tmp_path):
    from daecore.inference import passage_geometry
    from daecore.workspace import availability
    from tests.indexing.test_global_build import _entry, _make_workspace, _sync_stanzas

    def stopped():
        return rebuild_blocker(indexed.config) is not None

    # Added and disabled before it was ever indexed, so the index loses nothing without it.
    _make_workspace(tmp_path / 'drafts', doc_name='drafts.md', body='# drafts\n\nNever indexed.\n')
    register_workspace(replace(_entry('ws-drafts', tmp_path / 'drafts', 'drafts'), disabled=True))
    _sync_stanzas()
    indexed.owe(FROM_FILES)
    assert not stopped()

    indexed.lose('deleted')
    for rule in (NEW_LAYOUT, FROM_FILES):
        indexed.owe(rule)
        assert stopped()
    with monkeypatch.context() as broken:
        broken.setattr(availability, 'left_out_now', lambda _entries: 1 / 0)
        assert not stopped()  # Only a certain finding stops an update.
    indexed.owe(None)
    assert not stopped()

    # The update prepares its models after the pause. Only a new model is known to need the files again.
    monkeypatch.setattr(passage_geometry, 'resolve_staged_embedder_bundle', lambda *_args, **_kwargs: None)
    indexed.owe(BY_COPY)
    assert not stopped()
    indexed.owe(NEW_MODEL)
    assert stopped()


def test_the_message_names_every_workspace_and_gives_each_kind_of_problem_its_own_fix():
    registry = Registry(workspaces=(
        WorkspaceEntry('ws-1', 'notes', 'D:/notes'), WorkspaceEntry('ws-2', 'photos', 'D:/photos'),
        WorkspaceEntry('ws-3', 'old site', 'D:/site', disabled=True),
        WorkspaceEntry('ws-4', 'drafts', 'D:/drafts', availability='removing'),
        WorkspaceEntry('ws-5', 'tools', 'D:/my tools'),
    ))

    problem, fix = describe_unread(registry, {'ws-1': 'missing', 'ws-2': 'inaccessible', 'ws-3': 'disabled',
                                              'ws-4': 'removing', 'ws-5': 'replaced', 'ws-6': LEFT_OUT})

    assert problem == ('a full rebuild reads every file again, but the folder of notes is missing (D:/notes); '
                       'the folder of photos cannot be read (D:/photos); old site is disabled; drafts is still being '
                       'removed; the folder of tools was replaced by another one (D:/my tools); ws-6 is not registered')
    assert fix == ('reconnect each folder, or run `daecore add <new folder>` if it moved '
                   'or `daecore remove <workspace>` if it is gone; '
                   "run `daecore add 'D:/my tools'` to use the folder that is there now; "
                   "run `daecore enable 'old site'`, or `daecore remove 'old site'` if you no longer need it; "
                   'run `daecore remove drafts` to finish removing it; '
                   'run `daecore remove ws-6` to clear what is left of it')
