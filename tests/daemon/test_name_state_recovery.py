"""Automatic name-state recovery through real scans, canonical history and reads."""
import os
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore.config import SourceConfig, load_authority, resolve_workspace_policy
from daecore.daemon.name_observation import observe_names
from daecore.memory import name_state
from daecore.memory.name_state import ABSENCE_SECONDS
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.retrieval.name_history import (
    read_name_support,
    read_names_upkeep,
    reconcile_name_history,
)
from daecore.storage.index.connections import open_db, open_db_readonly
from daecore.storage.index.metadata import get_meta, set_meta
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry, save_registry
from tests._authority_fixtures import write_authority
from tests.retrieval._workspace_manifest_support import persist_workspace_manifest

pytest_plugins = ('tests.daemon.test_name_observation',)
NOW = datetime(2026, 10, 20, tzinfo=UTC)


@pytest.fixture
def prepared_workspace(installed_workspace):
    config, home, entry = installed_workspace
    # The producer fixture intentionally omits admission identity. The real
    # read path requires the root identity that workspace publication records.
    entry = replace(entry, root_identity=root_identity(config.repo_root))
    save_registry(Registry((entry,)))
    return config, home, entry


def git_root(root):
    (root / '.git').mkdir(exist_ok=True)
    (root / '.git/HEAD').write_text('ref: refs/heads/main\n')
    (root / '.git/config').write_text('[core]\nignorecase = false\n')


def roundtrip(config, store, record, offset):
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        registry = load_registry()
        scans = observe_names(config, boot_id='scan-boot', registry=registry,
                              clock=lambda: NOW.timestamp() + offset)
        assert all(scan.complete for scan in scans)
        changed = reconcile_name_history(store, config, scans, registry=registry, boot_id='scan-boot')
        assert changed is not None
    with store.database.query_snapshot() as reader, closing(open_db_readonly(
        config.index_path, allow_wal=True, metadata_only=True, require_current_schema=True,
    )) as index:
        index.execute('BEGIN')
        view = read_name_support(reader, index, boot_id='scan-boot')
        names = [item.name for item in view.missing(reader.get_record(record.id))]
        index.rollback()
    return names


@pytest.mark.parametrize('own_ignore', (False, True), ids=('plain-deletion-control', 'deleted-folder-ignore'))
def test_deleted_folder_should_report_its_missing_name(prepared_workspace, canonical_store_authority, own_ignore):
    config, _, entry = prepared_workspace
    root = Path(entry.root_path)
    git_root(root)
    folder = root / 'package'
    folder.mkdir()
    target = folder / 'source.py'
    target.write_text('old_name = True\n')
    if own_ignore:
        (folder / '.gitignore').write_text('*.cache\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        target.unlink()
        if own_ignore:
            (folder / '.gitignore').unlink()
        folder.rmdir()
        assert not roundtrip(config, store, record, 100)
        assert roundtrip(config, store, record, 100 + ABSENCE_SECONDS) == ['old_name']


@pytest.mark.parametrize('narrow', (False, True), ids=('broader-coverage', 'narrowed-coverage-control'))
def test_changed_coverage_must_distinguish_loss_from_gain(prepared_workspace, canonical_store_authority, narrow):
    config, _, entry = prepared_workspace
    root = Path(entry.root_path)
    git_root(root)
    (root / 'other').mkdir()
    (root / 'other/unrelated.py').write_text('unrelated_name = True\n')
    (root / '.gitignore').write_text('other/\n')
    target = root / 'code.py'
    target.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        if narrow:
            (root / '.gitignore').write_text('other/\ncode.py\n')
        else:
            target.write_text('new_name = True\n')
            (root / '.gitignore').write_text('!other/\n')
        assert not roundtrip(config, store, record, 100)
        actual = roundtrip(config, store, record, 100 + ABSENCE_SECONDS)
        assert actual == ([] if narrow else ['old_name'])


@pytest.mark.parametrize('preserve_timestamp', (False, True), ids=('changed-metadata-control', 'preserved-metadata'))
def test_a_returning_name_clears_the_warning(prepared_workspace, canonical_store_authority, preserve_timestamp):
    config, _, entry = prepared_workspace
    target = Path(entry.root_path) / 'code.py'
    target.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        target.write_text('new_name = True\n')
        assert not roundtrip(config, store, record, 100)
        assert roundtrip(config, store, record, 100 + ABSENCE_SECONDS) == ['old_name']
        saved = target.stat()
        target.write_text('old_name = True\n')
        if preserve_timestamp:
            os.utime(target, ns=(saved.st_atime_ns, saved.st_mtime_ns))
        assert 'old_name' in target.read_text()
        assert not roundtrip(config, store, record, 200 + ABSENCE_SECONDS)


@pytest.mark.parametrize('change_other', (False, True), ids=('two-workspace-control', 'unrelated-workspace-change'))
def test_other_workspace_cannot_permanently_poison_absence(prepared_workspace, canonical_store_authority, tmp_path, change_other):
    from daecore.retrieval.workspace_resolution import ws_source_manifest_key

    config, home, entry = prepared_workspace
    other = tmp_path / 'other-project'
    (other / 'docs').mkdir(parents=True)
    (other / 'docs/guide.md').write_text('Unrelated project notes.')
    (other / 'unused').mkdir()
    (other / 'unused/file.py').write_text('unrelated_name = True\n')
    git_root(other)
    (other / '.gitignore').write_text('unused/\n')
    second = WorkspaceEntry(workspace_id='ws-other', display_name='Other', root_path=str(other),
                            root_identity=root_identity(other))
    save_registry(Registry((entry, second)))
    write_authority(home, workspace_ids=(entry.workspace_id, second.workspace_id))
    policy = resolve_workspace_policy(load_authority('ordinary'), second.workspace_id)
    other_index = persist_workspace_manifest(other, second.workspace_id,
        (SourceConfig(name='docs', path='docs', files=('*.md',)),), ignore_sha256=policy.policy_hash)
    key = ws_source_manifest_key(second.workspace_id)
    with closing(open_db(other_index)) as source, closing(open_db(config.index_path)) as target:
        set_meta(target, key, get_meta(source, key))
        target.commit()
    code = config.repo_root / 'code.py'
    code.write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        code.write_text('new_name = True\n')
        if change_other:
            (other / '.gitignore').write_text('!unused/\n')
        assert not roundtrip(config, store, record, 100)
        # A second day of complete scans cannot cure the mismatch either.
        roundtrip(config, store, record, 100 + ABSENCE_SECONDS)
        assert roundtrip(config, store, record, 100 + 2 * ABSENCE_SECONDS) == ['old_name']



def test_unknown_history_is_not_presented_as_nothing_to_recheck(prepared_workspace, canonical_store_authority):
    import copy

    from daecore.cli.commands.memory.health import render_memory_health
    from daecore.retrieval.name_history import read_names_upkeep
    from tests.cli.test_memory_health import REPORT
    from tests.term.streams import Utf8Pipe

    config, _, _ = prepared_workspace
    root = config.repo_root
    git_root(root)
    (root / 'other').mkdir()
    (root / 'other/unrelated.py').write_text('unrelated_name = True\n')
    (root / '.gitignore').write_text('other/\n')
    (root / 'code.py').write_text('old_name = True\n')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        roundtrip(config, store, record, 1)
        (root / 'code.py').write_text('new_name = True\n')
        (root / '.gitignore').write_text('other/\ncode.py\n')
        roundtrip(config, store, record, 100)
        roundtrip(config, store, record, 100 + ABSENCE_SECONDS)
        assert all(item.state == 'unknown' for rows in store.name_histories((record.id,)).values() for item in rows.values())
        names = read_names_upkeep(store, config.index_path, config=config, boot_id='scan-boot')
        assert names == {'flagged_memories': 0, 'unknown_memories': 1}
        # The remaining report sections are benign renderer inputs. The name
        # count above came from the real store/index path, not a mocked result.
        report = copy.deepcopy(REPORT)
        report['names'] = {'state': 'available', **names}
        report['citations'] = {'state': 'available', 'memories': [],
                              'counts': dict.fromkeys(REPORT['citations']['counts'], 0)}
        screen = Utf8Pipe()
        render_memory_health(report, stream=screen)
        summary = screen.getvalue().splitlines()[-1]
        assert 'nothing to recheck' not in summary


def flagged_memory(config, store):
    """One memory whose written name a real scan saw and then saw disappear."""
    root = config.repo_root
    git_root(root)
    (root / 'code.py').write_text('old_name = True\n')
    record = store.remember('Use `old_name`.', now=NOW).record
    assert roundtrip(config, store, record, 100) == []
    (root / 'code.py').write_text('new_name = True\n')
    assert roundtrip(config, store, record, 200) == []
    assert roundtrip(config, store, record, 300 + ABSENCE_SECONDS) == ['old_name']
    return record


def test_a_scanned_memory_is_assessed_without_extracting_its_names_again(
    prepared_workspace, canonical_store_authority, monkeypatch,
):
    config, _, _ = prepared_workspace
    with closing(MemoryStore(config)) as store:
        flagged_memory(config, store)
        monkeypatch.setattr(name_state, 'extract_names', lambda _text: pytest.fail('stored names were extracted again'))
        names = read_names_upkeep(store, config.index_path, config=config, boot_id='scan-boot')
    assert names == {'flagged_memories': 1, 'unknown_memories': 0}


def test_a_memory_saved_after_the_last_scan_is_unresolved_not_clean(prepared_workspace, canonical_store_authority):
    config, _, _ = prepared_workspace
    with closing(MemoryStore(config)) as store:
        flagged_memory(config, store)
        store.remember('Use `later_name`.', now=NOW)
        names = read_names_upkeep(store, config.index_path, config=config, boot_id='scan-boot')
    assert names == {'flagged_memories': 1, 'unknown_memories': 1}


def test_a_name_the_rules_no_longer_find_leaves_with_the_next_scan(
    prepared_workspace, canonical_store_authority, monkeypatch,
):
    config, _, _ = prepared_workspace
    with closing(MemoryStore(config)) as store:
        record = flagged_memory(config, store)
        assert store.database.name_targets()
        monkeypatch.setattr(name_state, 'extract_names', lambda _text: ())
        assert roundtrip(config, store, record, 400 + ABSENCE_SECONDS) == []
        assert store.database.name_targets() == ()
        assert store.name_histories((record.id,)) == {}
