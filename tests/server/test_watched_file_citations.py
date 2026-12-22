"""A path to a workspace file no index holds is watched through the memory's text, never cited."""
from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import pytest

from daecore.documents.identity import document_id
from daecore.file_read import lexical_path
from daecore.name_presence import NameMatcher
from daecore.named_references import extract_names
from daecore.server.lifecycle import get_context
from daecore.server.tools import citations, correction, memory
from daecore.storage.index import connections
from daecore.storage.index import generations as gens
from tests._helpers.chunks import write_records_document, write_source_document
from tests._helpers.evidence_ids import stored
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import shown_packet
from tests._helpers.serving_index import create_index
from tests._server_test_helpers import _BASIC_TOML, configured_server

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


HOME_ROOT = 'workspace'


@pytest.fixture
def workspace():
    """Publish an index holding ``documents`` beside the workspace's files, and the paths, under each
    workspace's root, that its scan saw, as the code-name watch matches them. ``other`` files go to a second
    workspace. ``data`` files are indexed as records."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.retrieval import name_scan
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    configured_server(_BASIC_TOML)
    serving = get_context()
    home = Path(os.environ['DAECORE_HOME'])
    roots = {'ws-test': home / HOME_ROOT}

    def publish(*paths, scanned=True, documents=('docs/guide.md',), data=(), other=()):
        if other and 'ws-other' not in roots:
            roots['ws-other'] = home / 'other'
            roots['ws-other'].mkdir()
            register_workspace(WorkspaceEntry(workspace_id='ws-other', display_name='other',
                                              root_path=str(roots['ws-other'])))
        for workspace_id, written in (('ws-test', paths), ('ws-other', other)):
            for path in written:
                (roots[workspace_id] / path).parent.mkdir(parents=True, exist_ok=True)
                (roots[workspace_id] / path).write_text('worker_count = 4\n', encoding='utf-8')
        base = serving.config().index_path
        generation = gens.begin_generation(base)
        create_index(generation)
        with closing(connections.open_db(generation)) as conn:
            for document in documents:
                write_source_document(conn, workspace_id='ws-test', source_path=document, text='# Guide\n\nRun it.\n')
            for path in data:
                write_records_document(conn, workspace_id='ws-test', source_path=path)
            conn.commit()
            for workspace_id, root in roots.items() if scanned else ():
                name_scan.scan_workspace(conn, root=root, workspace_id=workspace_id, policy_hash='policy',
                                         boot_id='boot')
            inventory = [(lexical_path(roots[str(row[0])]) / str(row[1])).as_posix()
                         for row in conn.execute('SELECT workspace_id, path FROM name_files')]
        with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL):
            gens.commit_generation(base, generation)
        return serving.memory_store(), inventory

    return publish


def _remember(content, citations):
    return shown_packet(memory.remember(content, model='claude-test', citations=citations))


def test_a_path_no_index_holds_is_watched_through_the_text_that_names_it(workspace):
    store, inventory = workspace('src/app.py')
    content = 'The worker pool size lives in src/app.py.'
    citations = [{'target_path': 'docs/guide.md', 'target_quote': 'Run it.'}, {'target_path': 'src/app.py'}]

    saved = _remember(content, citations)

    assert saved['ok'] is True, saved
    assert saved['watched_files'] == [{'entry': 'citations[1]', 'state': 'present'}]
    # Only the indexed guide is a citation; the text alone keeps the file watched.
    (cited,) = store.get(stored(store, saved['id'])).citations
    assert cited['target_id'] == document_id('ws-test', 'docs/guide.md')
    assert [path.rsplit('/', 2)[-2:] for path in inventory] == [['src', 'app.py']]
    # The identical retry replays the report, which keeps entry positions only.
    replayed = _remember(content, citations)
    assert replayed['retry']['replayed'] and replayed['watched_files'] == saved['watched_files'], replayed


def test_a_data_file_no_index_holds_is_watched_though_an_indexed_one_shares_its_name(workspace):
    store, _inventory = workspace('run-b/results.json', data=('run-a/results.json',))

    saved = _remember('The scores are in run-b/results.json.', [{'target_path': 'run-b/results.json'}])

    assert saved['ok'] is True and saved.get('watched_files') == [{'entry': 'citations[0]', 'state': 'present'}], saved
    assert store.get(stored(store, saved['id'])).citations == []


@pytest.mark.parametrize(('content', 'path', 'state'), [
    pytest.param('The pool size lives in `app.py`.', 'src/app.py', 'present', id='filename-the-watch-matches'),
    pytest.param('The pool size lives in src/App.py.', 'src/App.py', 'not_seen', id='case-the-watch-keeps'),
    pytest.param('The pool size lives in src/gone.py.', 'src/gone.py', 'not_seen', id='no-such-file'),
    # A colon after the path introduces what follows, so the text still names the file.
    pytest.param('The pool size lives in src/app.py: four workers.', 'src/app.py', 'present', id='path-then-colon'),
    pytest.param('The pool (src/app.py): four workers.', 'src/app.py', 'present', id='bracketed-path-then-colon'),
])
def test_a_watched_files_state_is_whether_the_watch_will_see_it(workspace, content, path, state):
    _store, inventory = workspace('src/app.py')

    saved = _remember(content, [{'target_path': path}])

    assert saved['ok'] is True and saved['watched_files'] == [{'entry': 'citations[0]', 'state': state}], saved
    # The watch matches the text's names against the paths the scan saw under the workspace root, as written.
    names = NameMatcher(extract_names(content))
    assert any(names.in_file(seen) for seen in inventory) == (state == 'present')


def test_only_the_copy_the_text_names_decides_a_watched_files_state(workspace):
    store, inventory = workspace(other=('src/app.py',))
    own = (lexical_path(Path(os.environ['DAECORE_HOME']) / HOME_ROOT) / 'src/app.py').as_posix()

    # A call from outside every workspace reads a relative path in each of them. This text names only the first
    # workspace's copy, which that workspace's scan never saw; the second workspace's copy does not count.
    by_own_path = _remember(f'The pool size lives in {own}.', [{'target_path': 'src/app.py'}])
    by_any_path = _remember('The pool size lives in src/app.py.', [{'target_path': 'src/app.py'}])

    assert by_own_path['watched_files'] == [{'entry': 'citations[0]', 'state': 'not_seen'}], by_own_path
    assert by_any_path['watched_files'] == [{'entry': 'citations[0]', 'state': 'present'}], by_any_path
    assert not any(NameMatcher(extract_names(own)).in_file(seen) for seen in inventory)


def test_the_last_lookup_in_a_call_decides_which_files_are_watched(workspace):
    from daecore.memory.records.citations import CitationInput
    from daecore.server.tools._evidence import corpus_citation_resolver, text_names

    workspace('docs/new.md')
    citation = CitationInput(None, entry='citations[0]', target_path='docs/new.md')
    names = text_names('See docs/new.md.', (citation,))
    watched: dict[str, str] = {}

    corpus_citation_resolver((citation,), names=names, watched=watched)(('path', 'docs/new.md'))
    assert watched == {'docs/new.md': 'present'}
    # The file is indexed before a correction's commit looks it up again: it is cited there, not watched.
    workspace(documents=('docs/guide.md', 'docs/new.md'))
    corpus_citation_resolver((citation,), names=names, watched=watched)(('path', 'docs/new.md'))
    assert watched == {}


def test_a_watched_file_is_unknown_before_any_scan_completes(workspace):
    store, _inventory = workspace('src/app.py', scanned=False)

    saved = _remember('The pool size lives in src/app.py.', [{'target_path': 'src/app.py'}])

    assert saved['ok'] is True and saved['watched_files'] == [{'entry': 'citations[0]', 'state': 'unknown'}], saved
    # A save that names only watched files records no change to the memory's citations.
    record = store.get(stored(store, saved['id']))
    assert (record.citations, record.citations_revision) == ([], None)


@pytest.mark.parametrize(('content', 'citation', 'code', 'field', 'says'), [
    pytest.param('The pool size lives in src/app.py.', {'target_path': 'src/app.py', 'target_quote': 'worker_count'},
                 'invalid_request', 'citations[0].target_quote', ('can only watch it', 'remove the quote'),
                 id='quoted'),
    pytest.param('The pool size is four.', {'target_path': 'src/app.py'},
                 'invalid_request', 'citations[0].target_path',
                 ('can only watch it', "only when the memory's text names it", 'write the path into the text'),
                 id='text-does-not-name-it'),
    pytest.param('The pool size lives in src/app.py.', {'target_path': 'src/app.py#Top'},
                 'not_indexed', None, ('no index holds the file',), id='heading-of-a-file-no-index-holds'),
    pytest.param('The pool size lives in elsewhere.py.', {'target_path': 'OUTSIDE'},
                 'not_indexed', None, ('in no enabled workspace',), id='in-no-enabled-workspace'),
])
def test_a_path_that_cannot_be_watched_is_refused_and_saves_nothing(workspace, content, citation, code, field, says):
    store, _inventory = workspace('src/app.py')
    if citation['target_path'] == 'OUTSIDE':
        citation = {'target_path': str(Path(os.environ['DAECORE_HOME']).parent / 'elsewhere.py')}

    refused = _remember(content, [citation])

    assert (refused['ok'], refused['code'], refused.get('field')) == (False, code, field), refused
    assert refused['error'].startswith('citations[0]: ')
    # The refusal says why the path cannot be cited and what to change.
    assert all(fact in refused['error'] for fact in says), refused['error']
    assert not [record for record in store.list_records() if record.content == content]


def test_update_citations_naming_only_watched_files_changes_nothing(workspace):
    store, _inventory = workspace('src/app.py')
    target = store.remember('The pool size lives in src/app.py.').record
    arguments = tool_revision_arguments(target.id)

    result = shown_packet(citations.update_citations(
        target.id, model='claude-test', add=[{'target_path': 'src/app.py'}], **arguments))

    assert (result['ok'], result['outcome']) == (True, 'unchanged'), result
    assert result['watched_files'] == [{'entry': 'add[0]', 'state': 'present'}]
    assert result['memory_revision'] == arguments['memory_revision']
    assert tool_revision_arguments(target.id)['memory_revision'] == arguments['memory_revision']


def test_a_watched_file_never_replaces_a_citation(workspace):
    store, _inventory = workspace('src/app.py')
    target = store.remember('The pool size lives in src/app.py, as the guide says.').record
    added = shown_packet(citations.update_citations(
        target.id, model='claude-test', add=[{'target_path': 'docs/guide.md', 'target_quote': 'Run it.'}],
        **tool_revision_arguments(target.id)))
    assert added['ok'] is True, added
    (made,) = store.get(target.id).citations
    before = store.get(target.id).to_dict()

    refused = shown_packet(citations.update_citations(
        target.id, model='claude-test', edit=[{'edge_id': made['edge_id'], 'target_path': 'src/app.py'}],
        **tool_revision_arguments(target.id)))

    assert (refused['ok'], refused['code'], refused['field']) == (False, 'invalid_request', 'edit[0].target_path')
    assert 'can only watch it' in refused['error'], refused['error']
    assert 'give an indexed target, or remove the citation' in refused['error'], refused['error']
    assert store.get(target.id).to_dict() == before


def test_a_correction_watches_a_file_its_new_text_names(workspace):
    store, _inventory = workspace('src/app.py')
    target = store.remember('The pool size is four.').record
    replacement = 'The pool size is four; it lives in src/app.py.'

    corrected = shown_packet(correction.correct_memory(
        operation='replace', correction_reason='Where it lives.', model='claude-test', new_content=replacement,
        citations=[{'target_path': 'src/app.py'}], **correction_arguments(target.id, replacement)))

    assert corrected['ok'] is True, corrected
    assert corrected['watched_files'] == [{'entry': 'citations[0]', 'state': 'present'}]
    assert store.get(stored(store, corrected['id'])).citations == []


def test_a_correction_naming_an_existing_memory_watches_a_file_that_memory_names(workspace):
    store, _inventory = workspace('src/app.py')
    target = store.remember('The pool size is four.').record
    successor = store.remember('The pool size is four; it lives in src/app.py.').record

    corrected = shown_packet(correction.correct_memory(
        operation='replace', correction_reason='Where it lives.', model='claude-test',
        citations=[{'target_path': 'src/app.py'}], **correction_arguments(target.id, successor.content)))

    assert corrected['ok'] is True, corrected
    assert corrected['watched_files'] == [{'entry': 'citations[0]', 'state': 'present'}]
    assert store.get(target.id).superseded_by == successor.id


def test_inspect_lists_the_files_the_name_watch_stored_for_a_memorys_text(workspace, monkeypatch):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.server.tools import inspect as inspect_tool
    from tests._helpers.name_rounds import publish_round
    from tests._helpers.replies import rendered

    store, _inventory = workspace('src/app.py')
    record = store.remember('The pool size lives in src/app.py and `.env`; `worker.run` reads it.').record
    assert 'watched_files' not in rendered(inspect_tool.inspect(id=record.id)), 'none until the watch read it'

    # One published name round over the workspace stores the names the watch tracks for the text.
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert publish_round(store, record.created_at.timestamp() + 1, True, workspaces=('ws-test',)).published
    # The names are read as the watch stored them, never extracted from the text again.
    monkeypatch.setattr('daecore.memory.name_state.extract_names', lambda _text: pytest.fail('extracted again'))
    shown = rendered(inspect_tool.inspect(id=record.id))

    # A dotted name that may as well be code, such as worker.run, is not a file.
    assert shown['watched_files'] == ['.env', 'src/app.py'], shown
