"""Builds take prior ownership from the served generation, including its passages before the ledger existed."""
import json
from contextlib import ExitStack, closing
from dataclasses import replace

import pytest

from daecore.retrieval.build.ledger_candidate import LossNotProven
from daecore.storage.index import connections, file_ledger, metadata, search_atoms
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests.indexing.test_ledger_candidate import (
    _damaged_after_settling,
    _note,
    _rows,
    _stopped,
    _texts,
    _unlistable,
    _Workspaces,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _layout_39(conn):
    metadata.set_meta(conn, 'schema_version', '39')
    conn.execute('DROP TABLE ledger_files')
    conn.execute('DROP TABLE ledger_workspaces')
    conn.execute('DROP INDEX lexical_file_completion')


@pytest.mark.parametrize('start', ['copy', 'cold', 'layout-39'])
def test_a_previous_declared_link_holds_ownership_even_when_the_candidate_starts_empty(tmp_path, monkeypatch, start):
    key = 'docs/a.md'
    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a')}})
    root = spaces.roots['ws-a']
    (root / 'docs/good.md').write_bytes(_note('good'))
    held_texts = _texts(spaces.served_path(), key)
    (root / 'blind').mkdir()
    sync_authority_with_registry({'ws-a': '\n'.join((
        docs_source_stanza('ws-a', name='docs', path='blind', files=('*',)),
        '[[workspace."ws-a".sources]]\nname = "second"\npath = "docs/a.md"\n',
        '[[workspace."ws-a".sources]]\nname = "good"\npath = "docs/good.md"\n',
    ))})
    # Recreate only the durable facts from a predecessor that saw blind/link/a.md
    # reach docs/a.md. The new walk cannot enumerate blind/ or inspect that link.
    with closing(connections.open_db(spaces.served_path())) as conn:
        record = file_ledger.read_workspace(conn, 'ws-a')
        row = replace(file_ledger.read_file(conn, 'ws-a', key), selected_as='link/a.md')
        file_ledger.write_files(conn, [row])
        file_ledger.write_workspace(conn, replace(record, declared_anchors=json.dumps({'docs': ['blind', 'folder']})))
        if start == 'layout-39':
            _layout_39(conn)
        conn.commit()
    with _unlistable(root / 'blind'):
        if start == 'copy':
            path, _ = spaces.candidate('ws-a')
            after = _rows(path, 'ws-a')
            assert after['ledger'][key] == row
            with closing(connections.open_db(path)) as candidate, closing(connections.open_db(spaces.served_path())) as old:
                query = 'SELECT * FROM chunks WHERE workspace_id=? AND source_path=? ORDER BY id'
                assert list(candidate.execute(query, ('ws-a', key))) == list(old.execute(query, ('ws-a', key)))
            assert row.passage_count
        else:
            with pytest.raises(LossNotProven, match=r'ws-a: docs/a\.md \([^)]+\)'):
                spaces.candidate('ws-a', cold=start == 'cold')
            assert held_texts and set(held_texts).isdisjoint(spaces.embedded)
            monkeypatch.setenv('DAECORE_ALLOW_EMPTY_REBUILD', '1')
            path, result = spaces.candidate('ws-a', cold=start == 'cold')
            assert any(f'ws-a: {key} (' in loss for loss in result['dropped'])
            assert key not in _rows(path, 'ws-a')['ledger'] and not _texts(path, key)


def test_a_complete_layout_39_conversion_keeps_the_first_owner_and_lends_every_vector(tmp_path):
    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a')}})
    root = spaces.roots['ws-a']
    (root / 'other.md').write_bytes(_note('other'))
    sync_authority_with_registry({'ws-a': '\n'.join((
        docs_source_stanza('ws-a', name='first', path='docs', files=('*',)),
        docs_source_stanza('ws-a', name='second', path='docs', files=('*',)),
        '[workspace."ws-a".discovery]\nenabled = true\n',
    ))})
    spaces.full_build()
    old = spaces.served_path()
    texts = _texts(old)
    query = 'SELECT id, source_path, origin, source FROM chunks WHERE memory_id IS NULL ORDER BY id'
    with closing(connections.open_db(old)) as conn:
        passages = list(map(tuple, conn.execute(query)))
        vectors = search_atoms.vectors_for_texts(conn, texts)
        assert len(vectors) == 2 and {p[2:] for p in passages} == {('declared', 'first'), ('discovered', 'discovered')}
        _layout_39(conn)
        conn.commit()
    path, result = spaces.candidate('ws-a')
    assert result['start'] == 'fresh' and result['dropped'] == [] and spaces.embedded == []
    with closing(connections.open_db(path)) as conn:
        assert list(map(tuple, conn.execute(query))) == passages
        assert search_atoms.vectors_for_texts(conn, texts) == vectors


def test_native_link_on_a_cold_build(tmp_path):
    """The predecessor's original selection was made by a real directory link."""
    from tests.indexing.test_workspace_survey import _link

    key = 'docs/a.md'
    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a')}})
    root = spaces.roots['ws-a']
    (root / 'blind').mkdir()
    _link(root / 'blind/link', root / 'docs')
    sync_authority_with_registry({'ws-a': '\n'.join((
        docs_source_stanza('ws-a', name='first', path='blind', files=('link/a.md',)),
        '[[workspace."ws-a".sources]]\nname = "second"\npath = "docs/a.md"\n',
    ))})
    spaces.full_build()
    before = _rows(spaces.served_path(), 'ws-a')
    row = before['ledger'][key]
    assert (row.source_name, row.selected_as) == ('first', 'link/a.md')
    with _unlistable(root / 'blind'):
        try:
            path, _ = spaces.candidate('ws-a', cold=True)
        except LossNotProven as exc:
            assert key in str(exc)
            return
    after = _rows(path, 'ws-a')
    assert after['ledger'][key] == row
    assert after['chunks'] == before['chunks']


@pytest.mark.parametrize('cold', [False, True], ids=['copy', 'cold'])
def test_a_later_incomplete_look_cannot_seal_a_changed_predecessor_file(tmp_path, monkeypatch, cold):
    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a'), 'other.md': _note('other')}})
    old = spaces.served_path()
    spaces.write('ws-a', 'a.md', _note('changed'))
    embed = spaces.embed
    blocked = False
    with ExitStack() as stack:
        def block_after_read(chunks):
            nonlocal blocked
            if not blocked:
                stack.enter_context(_unlistable(spaces.roots['ws-a'] / 'docs'))
                blocked = True
            return embed(chunks)

        monkeypatch.setattr(spaces, 'embed', block_after_read)
        with pytest.raises(LossNotProven, match=r'ws-a: docs/a\.md \([^)]+\)'):
            spaces.candidate('ws-a', cold=cold)
    assert blocked and spaces.served_path() == old


def test_a_copy_must_keep_the_passages_as_well_as_the_undecided_row(tmp_path, monkeypatch):
    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a')}})
    _damaged_after_settling(monkeypatch, lambda conn: conn.execute(
        "UPDATE chunks SET title = 'a changed title' WHERE workspace_id='ws-a' AND source_path='docs/a.md'"))
    with _unlistable(spaces.roots['ws-a'] / 'docs'), pytest.raises(LossNotProven, match='docs/a.md'):
        spaces.candidate('ws-a')


def test_every_declaration_named_by_old_passages_can_hold_the_path(tmp_path):
    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a') + b'\n## Two\n\nA different passage.'}})
    root = spaces.roots['ws-a']
    (root / 'blind').mkdir()
    sync_authority_with_registry({'ws-a': '\n'.join((
        docs_source_stanza('ws-a', name='z', path='blind', files=('*',)),
        '[[workspace."ws-a".sources]]\nname = "second"\npath = "docs/a.md"\n',
    ))})
    with closing(connections.open_db(spaces.served_path())) as conn:
        # The older layout can name more than one source for the same file. 'z' sorts after 'docs'.
        ids = [row[0] for row in conn.execute("SELECT id FROM chunks WHERE source_path='docs/a.md'")]
        assert len(ids) >= 2
        conn.execute("UPDATE chunks SET source='z' WHERE id=?", (ids[0],))
        _layout_39(conn)
        conn.commit()
    with _unlistable(root / 'blind'), pytest.raises(LossNotProven, match=r"docs/a\.md \(the earlier declaration 'z' could not be checked\)"):
        spaces.candidate('ws-a')


def test_a_resumed_copy_keeps_the_policy_hold_when_its_next_look_meets_new_rules(tmp_path, monkeypatch):
    from daecore.retrieval import sweep
    from tests._helpers.git import run_git

    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a')}})
    root = spaces.roots['ws-a']
    run_git(root, 'init', '-q')
    sync_authority_with_registry({})
    spaces.full_build()
    spaces.write('ws-a', 'a.md', _note('edited'))
    stopped = _stopped(spaces, monkeypatch, 'ws-a', at='after a file')
    assert _texts(stopped, 'docs/a.md') != _texts(spaces.served_path(), 'docs/a.md')
    ignore = root / '.gitignore'
    ignore.write_bytes(b'one-unused-name\n')
    real = sweep.apply_policy

    def apply_then_change_rules(*args, **kwargs):
        result = real(*args, **kwargs)
        assert result.applied and 'docs/a.md' in result.sweep.membership_wait
        ignore.write_bytes(b'another-unused-name\n')
        return result

    monkeypatch.setattr(sweep, 'apply_policy', apply_then_change_rules)
    with _unlistable(root / 'docs'), pytest.raises(LossNotProven, match=r'ws-a: docs/a\.md \([^)]+\)'):
        spaces.resume('ws-a')
