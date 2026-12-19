"""The private build keeps the workspace's selection evidence alongside the passages it owns."""
import json
from contextlib import closing

import pytest

from daecore.eligibility.path_verdict import decide_path
from daecore.retrieval.build.loss_checks import EmptyRebuildError
from daecore.retrieval.build.workspaces import Approval
from daecore.storage.index import connections, file_ledger, metadata, search_atoms
from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
from tests.indexing.test_ledger_candidate import _note, _passage_ids, _texts, _Workspaces
from tests.indexing.test_ledger_publication import _publish

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def test_discovery_can_be_turned_off_without_declaring_a_source(tmp_path):
    spaces = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('guide')}})
    sync_authority_with_registry({'ws-a': '[workspace."ws-a".discovery]\nenabled = false\n'})
    ws = spaces.workspace('ws-a')
    assert ws.config is not None and ws.config.sources == ()
    assert ws.survey().files == {}


def test_approval_and_ledger_keep_all_selectors_and_store_only_the_first_owners_passages(tmp_path):
    spaces = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('guide')}})
    root = spaces.roots['ws-a']
    (root / 'other.md').write_bytes(_note('other'))
    (root / 'docs/empty.md').touch()
    sync_authority_with_registry({'ws-a': '\n'.join(
        docs_source_stanza('ws-a', name=name, path='docs', files=('*.md',)) for name in ('discovered', 'second')
    )})
    ws = spaces.workspace('ws-a')
    survey = ws.survey()
    assert survey.selectors['docs/empty.md'] == ('discovered', 'second')
    assert survey.declared_matches == {'discovered': 2, 'second': 2}
    assert set(survey.files) == {'docs/guide.md', 'other.md'}
    verdict = decide_path(root, root / 'docs/empty.md', declarations=ws.policy.sources, discovers=True,
                          ignore_rules=ws.ignore_rules())
    assert (verdict.lane, verdict.reason) == (None, 'empty file')
    approval = Approval.listed(ws.policy, survey)
    restored = Approval.from_export(json.loads(json.dumps(approval.export())))
    assert restored == approval
    path, _ = spaces.candidate('ws-a', approvals={'ws-a': restored})
    with closing(connections.open_db(path)) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
        assert set(rows) == {'docs/guide.md', 'other.md'}
        assert json.loads(rows['docs/guide.md'].selectors) == ['discovered', 'second']
        assert json.loads(rows['other.md'].selectors) == []
        passages = {tuple(row) for row in conn.execute(
            'SELECT source_path, source, origin, origin_subtype FROM chunks WHERE memory_id IS NULL')}
        assert passages == {('docs/guide.md', 'discovered', 'declared', None),
                            ('other.md', 'discovered', 'discovered', 'convention')}


def test_a_scoped_publication_cannot_use_another_workspaces_passages_to_excuse_an_empty_one(tmp_path):
    spaces = _Workspaces(tmp_path, {'ws-a': {}, 'ws-b': {'b.md': _note('b')}})
    only_file = spaces.roots['ws-a'] / 'only.md'
    only_file.write_bytes(_note('only'))
    spaces.full_build()
    before = spaces.served_path()
    only_file.unlink()
    _, build = spaces.candidate('ws-a', scope='ws-a')
    with pytest.raises(EmptyRebuildError, match='ws-a'):
        _publish(spaces, built=build['build_id'])
    assert spaces.served_path() == before
    assert _passage_ids(before, 'ws-a') and _passage_ids(before, 'ws-b')


def test_a_positive_empty_file_does_not_explain_another_files_loss_in_the_same_workspace(tmp_path):
    spaces = _Workspaces(tmp_path, {'ws-a': {'empty.md': _note('empty'), 'missing.md': _note('missing')}})
    before = spaces.served_path()
    spaces.write('ws-a', 'empty.md', b'')
    (spaces.roots['ws-a'] / 'docs/missing.md').unlink()
    spaces.candidate('ws-a', scope='ws-a')
    with pytest.raises(EmptyRebuildError, match='ws-a'):
        _publish(spaces)
    assert spaces.served_path() == before


def test_an_older_layout_lends_vectors_without_reading_its_workspace_or_file_records(tmp_path, monkeypatch):
    from daecore.retrieval.build import pipeline

    spaces = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('guide')}})
    ids = _passage_ids(spaces.served_path(), 'ws-a')
    texts = _texts(spaces.served_path())
    with closing(connections.open_db(spaces.served_path())) as conn:
        vectors = search_atoms.vectors_for_texts(conn, texts)
        assert vectors and ids
        metadata.set_meta(conn, 'schema_version', '39')
        conn.execute('DROP TABLE ledger_files')
        conn.execute('DROP TABLE ledger_workspaces')
        conn.execute('DROP INDEX lexical_file_completion')
        conn.commit()
    statements = []
    open_serving = pipeline.open_serving

    def trace_predecessor(*args, **kwargs):
        conn, reusable = open_serving(*args, **kwargs)
        conn.set_trace_callback(statements.append)
        return conn, reusable

    monkeypatch.setattr(pipeline, 'open_serving', trace_predecessor)
    path, result = spaces.candidate('ws-a')
    sql = '\n'.join(statements).lower()
    assert 'from chunks' in sql and 'ledger_files' not in sql and 'ledger_workspaces' not in sql
    assert result['start'] == 'fresh'
    assert spaces.embedded == spaces.memory_embedded == []
    assert _passage_ids(path, 'ws-a') == ids
    with closing(connections.open_db(path)) as conn:
        assert search_atoms.vectors_for_texts(conn, texts) == vectors


@pytest.mark.parametrize('kind', ['file', 'folder'])
def test_a_build_remembers_the_kind_of_each_anchor_across_successive_looks(tmp_path, monkeypatch, kind):
    spaces = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('guide')}})
    root = spaces.roots['ws-a']
    path = 'docs/guide.md' if kind == 'file' else 'docs'
    lines = () if kind == 'file' else ('*.md',)
    sync_authority_with_registry({'ws-a': '\n'.join(
        docs_source_stanza('ws-a', name=name, path=path, files=lines) for name in ('first', 'also')
    )})
    (root / 'stable.md').write_bytes(_note('stable'))
    embed = spaces.embed

    def removed_when_reading(chunks):
        if (root / path).exists():
            (root / path).rename(tmp_path / 'moved')
        return embed(chunks)

    monkeypatch.setattr(spaces, 'embed', removed_when_reading)
    if kind == 'folder':
        with pytest.raises(EmptyRebuildError, match='docs'):
            spaces.candidate('ws-a')
        assert _passage_ids(spaces.served_path(), 'ws-a', 'docs/guide.md')
    else:
        target, _ = spaces.candidate('ws-a')
        assert not _passage_ids(target, 'ws-a', 'docs/guide.md')
        with closing(connections.open_db(target)) as conn:
            anchors = json.loads(file_ledger.read_workspace(conn, 'ws-a').declared_anchors)
            assert anchors == {name: [path, 'file'] for name in ('first', 'also')}


def test_a_file_emptied_after_selection_is_withdrawn_by_its_turn(tmp_path):
    from tests.indexing.test_sweep import _T0, _opens, _Workspace

    index = _Workspace(tmp_path, {'docs/guide.md': b'The guide contains a passage.'})
    key = 'docs/guide.md'
    assert index.row(key).verdict == 'indexed'
    (index.root / key).write_text('Changed enough to queue a read.')
    assert key in index.sweep(_T0).due
    (index.root / key).write_bytes(b'')
    with _opens() as opened:
        index.drain(_T0)
    assert opened == []
    assert index.row(key) is None
    with index.connect() as conn:
        assert not conn.execute('SELECT 1 FROM chunks WHERE source_path = ?', (key,)).fetchone()


def test_a_scoped_build_keeps_its_neighbors_rows_and_the_served_memory_projection(tmp_path):
    from daecore.memory.store import MemoryStore

    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a')}, 'ws-b': {'b.md': _note('b')}})
    store = MemoryStore(spaces.config)
    store.remember('Keep a distinct projection of this stored memory.')
    spaces.full_build()

    def copied(path):
        with closing(connections.open_db(path)) as conn:
            return (file_ledger.read_workspace(conn, 'ws-b'), file_ledger.read_files(conn, 'ws-b'),
                    [tuple(row) for row in conn.execute(
                        "SELECT * FROM chunks WHERE workspace_id = 'ws-b' OR memory_id IS NOT NULL ORDER BY id")],
                    metadata.get_meta(conn, 'memory_projection_status'))

    before = copied(spaces.served_path())
    store.remember('A new memory which has not been projected in the serving generation.')
    spaces.write('ws-a', 'a.md', _note('updated'))
    path, _ = spaces.candidate('ws-a', scope='ws-a')
    assert before[1] and before[2] and before[3]
    assert copied(path) == before
    assert spaces.memory_embedded == []


def test_the_seal_refuses_a_discovered_passage_with_a_declarations_label(tmp_path, monkeypatch):
    from daecore.retrieval.build.state import BuildStateIntegrityError
    from tests.indexing.test_ledger_candidate import _damaged_after_settling

    spaces = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('guide')}})
    (spaces.roots['ws-a'] / 'discovery.md').write_bytes(_note('discovery'))
    _damaged_after_settling(monkeypatch, lambda conn: conn.execute(
        "UPDATE chunks SET source = 'docs' WHERE source_path = 'discovery.md' AND origin = 'discovered'"))
    with pytest.raises(BuildStateIntegrityError, match='discovery.md has passages built under another owner'):
        spaces.candidate('ws-a')


def test_a_scoped_build_refuses_a_copied_neighbor_missing_its_vector(tmp_path):
    from daecore.retrieval import rebuild
    from daecore.retrieval.build.state import BuildStateIntegrityError
    from daecore.workspace.registry import load_registry

    spaces = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('a')}, 'ws-b': {'b.md': _note('b')}})
    with closing(connections.open_db(spaces.served_path())) as conn:
        atom = conn.execute('SELECT r.atom_id FROM chunk_search_atoms r JOIN chunks c ON c.id = r.chunk_id '
                            "WHERE c.workspace_id = 'ws-b' AND c.memory_id IS NULL").fetchone()[0]
        conn.execute('DELETE FROM vec_chunks WHERE rowid = ?', (atom,))
        conn.execute('DELETE FROM vec_codes WHERE rowid = ?', (atom,))
        conn.commit()
    previous = spaces.served_path()
    with pytest.raises(BuildStateIntegrityError, match=r'missing.*vector.*refresh --all'):
        rebuild.rebuild_index(spaces.config, load_registry(), workspace_id='ws-a')
    assert spaces.served_path() == previous
    spaces.full_build()
    with closing(connections.open_db(spaces.served_path())) as conn:
        assert conn.execute('SELECT 1 FROM vec_chunks WHERE rowid=?', (atom,)).fetchone()


@pytest.mark.parametrize(('first', 'name', 'expected'), [
    ('docs', 'first', 'docs'), ('locked', 'first', 'second'), ('locked', 'docs', 'second'),
])
def test_a_policy_reassigns_a_removed_owner_only_outside_the_unlistable_claim(tmp_path, first, name, expected):
    from tests.indexing.test_ledger_candidate import _unlistable

    spaces = _Workspaces(tmp_path, {'ws-a': {'guide.md': _note('guide')}})
    root = spaces.roots['ws-a']
    (root / 'locked').mkdir()
    sync_authority_with_registry({'ws-a': '\n'.join((
        docs_source_stanza('ws-a', name=name, path=first, files=('*',)),
        '[[workspace."ws-a".sources]]\nname = "second"\npath = "docs/guide.md"\n',
    ))})
    with _unlistable(root / first):
        path, result = spaces.candidate('ws-a')
    assert result['outcomes'] == {'ws-a': 'settled'}
    with closing(connections.open_db(path)) as conn:
        row = file_ledger.read_file(conn, 'ws-a', 'docs/guide.md')
        assert (row.source_name, row.stored_source_name) == (expected, expected)
        assert file_ledger.read_workspace(conn, 'ws-a').policy_owed is None
