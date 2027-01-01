"""A memory quotes the source file it rests on, and every view checks the quote against the file as it is now."""
from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import pytest

from daecore.documents.identity import document_id
from daecore.memory import index_projection
from daecore.memory.review_queues import citation_queue
from daecore.server.lifecycle import get_context
from daecore.storage.index import connections
from daecore.workspace import files
from tests._helpers.chunks import write_records_document, write_source_document
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import rendered, shown_packet
from tests.server.test_recall_support import WS, _in_workspace, _recall
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'generation_publication_authority')

MODEL = 'test-model'
CLIENT = 'import time\n\nMAX_RETRIES = 3\n\n\ndef upload(data):\n    for attempt in range(MAX_RETRIES):\n        send(data)\n'
QUOTE = 'MAX_RETRIES = 3'
EDITED = CLIENT.replace(QUOTE, 'MAX_RETRIES = 30')
# The quoted words also stand in a place the memory never cited.
EDITED_BESIDE_A_COPY = f'{EDITED}\n\nclass Download:\n    {QUOTE}\n'
CLAIM = 'The upload client retries three times.'


@pytest.fixture(autouse=True)
def patient(monkeypatch):
    """A busy machine can need more than the half second one file may hold a reply. That limit has tests of its own."""
    monkeypatch.setattr(files, 'ANSWER_SECONDS', 60)


def _root() -> Path:
    return Path(os.environ['DAECORE_HOME']) / 'workspace'


def _write(path, text, root=None):
    target = (root or _root()) / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(text if isinstance(text, bytes) else text.encode('utf-8'))
    return target


def _scan(base):
    """List the workspace's files, as the background scan does."""
    from daecore.retrieval import name_scan

    with closing(connections.open_db(base)) as conn:
        name_scan.scan_workspace(conn, root=_root(), workspace_id=WS, policy_hash='policy', boot_id='boot')


def _citation(path='src/client.py', quote=QUOTE):
    return {'target_path': path, **({'target_quote': quote} if quote is not None else {})}


def _save(tools, *, content=CLAIM, **citation):
    return shown_packet(tools['remember'](
        content=content, model=MODEL, citations=[_citation(**citation)], ctx=_in_workspace()))


def _cited(world, **citation):
    """A saved memory that quotes the client, in the search index as the projection leaves it."""
    tools, base, store = world
    if not (_root() / 'src/client.py').exists():
        _write('src/client.py', CLIENT)
    saved = _save(tools, **citation)
    assert saved['ok'], saved
    memory = stored(store, saved['id'])
    with closing(connections.open_db(base)) as conn:
        index_projection.project_record(conn, store.get(memory), [1., 0., 0.])
        conn.commit()
    return memory


def _support(tools, memory):
    (item,) = [item for item in _recall(tools['recall'], 'upload client')['items'] if item['id'] == shown(memory)]
    return item.get('support')


def _update(tools, memory, **changes):
    return shown_packet(tools['update_citations'](
        id=memory, model=MODEL, ctx=_in_workspace(), **changes, **tool_revision_arguments(memory)))


# -- saving -------------------------------------------------------------------


def test_a_source_file_is_cited_by_the_words_it_holds(served):
    tools, _base, store = served
    _write('src/client.py', CLIENT)
    saved = _save(tools)
    assert saved['ok'], saved
    (entry,) = store.get(stored(store, saved['id'])).citations
    assert (entry['target_id'], entry['target_quote']) == (document_id(WS, 'src/client.py'), QUOTE)
    assert (entry['target_binding']['scope'], entry['target_binding']['path']) == (WS, 'src/client.py')
    # Its id opens nothing, so replies name the file by its path.
    (link,) = saved['outgoing']['items']
    assert link['target_path'] == 'src/client.py' and 'target_id' not in link
    (cited,) = rendered(tools['inspect'](id=saved['id']))['citations']
    assert cited['target_path'] == 'src/client.py' and not {'target_id', 'status'} & cited.keys()


@pytest.mark.parametrize('path', ['client.py', 'SRC/client.py', './src/client.py', 'src/client.py#L3', 'ABSOLUTE'])
def test_a_path_names_the_one_file_it_ends(served, path):
    tools, base, store = served
    absolute = _write('src/client.py', CLIENT)
    _write('src/server.py', 'PORT = 80\n')
    _scan(base)
    saved = _save(tools, path=str(absolute) if path == 'ABSOLUTE' else path)
    assert saved['ok'], saved
    (entry,) = store.get(stored(store, saved['id'])).citations
    assert entry['target_binding']['path'] == 'src/client.py'


@pytest.mark.parametrize(('citation', 'code', 'field', 'says'), [
    pytest.param({'quote': None}, 'quote_required', 'target_quote', 'copied from the file', id='no-quote'),
    pytest.param({'quote': 'MAX_RETRIES = 4'}, 'quote_not_found', None, 'as it is now', id='other-words'),
    pytest.param({'quote': 'MAX_RETRIES'}, 'ambiguous_quote', None, 'occurs 2 times', id='repeated'),
    # Half a word is not the word: a 3 must never stand for a 30.
    pytest.param({'quote': 'RETRIES = 3'}, 'quote_not_found', None, 'whole words', id='half-a-word'),
    pytest.param({'path': 'src/missing.py'}, 'not_indexed', 'target_path', 'no file is at', id='no-such-file'),
    pytest.param({'path': 'lib/client.py'}, 'not_indexed', 'target_path', 'files of that name: src/client.py', id='wrong-folder'),
    pytest.param({'path': 'src/missing.py', 'quote': None}, 'not_indexed', 'target_path', 'no file is at', id='neither'),
    pytest.param({'path': 'utils.py', 'quote': 'x'}, 'ambiguous_name', 'target_path', 'a/utils.py, b/utils.py', id='two-files'),
    pytest.param({'path': '.env', 'quote': 'TOKEN'}, 'invalid_request', 'target_path', 'never reads it', id='secrets'),
    pytest.param({'path': 'node_modules/kit/a.py', 'quote': 'x'}, 'invalid_request', 'target_path',
                 'the pattern "node_modules/" in daecore.toml leaves out node_modules', id='ignored'),
    pytest.param({'path': 'tool.bin', 'quote': 'MZ'}, 'invalid_request', 'target_path', 'not a text file', id='binary'),
    pytest.param({'path': 'notes.md', 'quote': 'Plain'}, 'not_indexed', 'target_path', 'quoted from its index', id='document'),
])
def test_a_source_file_that_cannot_be_cited_is_refused_and_adds_nothing(served, citation, code, field, says):
    tools, base, store = served
    for path, text in (('src/client.py', CLIENT), ('a/utils.py', 'x = 1\n'), ('b/utils.py', 'x = 2\n'),
                       ('.env', 'TOKEN = 1\n'), ('node_modules/kit/a.py', 'x = 1\n'), ('tool.bin', b'MZ\0\1'), ('notes.md', 'Plain words.\n')):
        _write(path, text)
    _scan(base)
    memory = store.remember(CLAIM).record.id
    refused = _update(tools, memory, add=[_citation(**citation)])
    assert (refused['ok'], refused['code']) == (False, code), refused
    assert refused.get('field') == (f'add[0].{field}' if field else None), refused
    assert refused['error'].startswith('add[0]: ') and says in refused['error'], refused
    assert store.get(memory).citations == []


@pytest.mark.parametrize('path', ['src/words.py', 'docs/words.md'])
def test_a_quote_its_file_spaces_past_the_limit_is_refused_and_adds_nothing(served, path):
    tools, base, store = served
    memory = store.remember(CLAIM).record.id
    words = [f'word{number:02d}' for number in range(70)]
    spaced = '    '.join(words)
    _write(path, spaced + '\n')
    if path.endswith('.md'):
        with closing(connections.open_db(base)) as conn:
            write_source_document(conn, workspace_id=WS, source_path=path, text=spaced + '\n')
            conn.commit()
    assert len(' '.join(words)) < 512 < len(spaced)
    refused = _update(tools, memory, add=[_citation(path, ' '.join(words))])
    assert (refused['ok'], refused['code'], refused['field']) == (False, 'invalid_request', 'add[0].target_quote')
    assert f'take {len(spaced)} characters as the file spaces them' in refused['error'], refused
    assert store.get(memory).citations == []
    assert _update(tools, memory, add=[_citation(path, ' '.join(words[:40]))])['ok']


def test_a_file_that_cannot_be_read_just_now_is_worth_a_retry(served, monkeypatch):
    from daecore.workspace import files

    tools, _base, store = served
    _write('src/client.py', CLIENT)

    def failing(*_args, **_kwargs):
        raise PermissionError('in use')

    monkeypatch.setattr(files, 'read_regular_observation', failing)
    refused = _save(tools)
    assert (refused['code'], refused['retryable']) == ('citation_lookup_failed', True), refused
    assert store.list_records() == []


def test_a_settings_mistake_refuses_a_quote_and_names_the_setting_to_correct(served):
    """The ignore rules are in that file, so an agent waits for the operator instead of retrying."""
    tools, _base, store = served
    memory = _cited(served)
    settings = Path(os.environ['DAECORE_HOME']) / 'daecore.toml'
    accepted = settings.read_bytes()
    settings.write_bytes(accepted + b'\n[daemon]\nkeep_runing = true\n')
    later = 'The upload client sends one block at a time.'

    refused = _save(tools, content=later)

    assert (refused['outcome'], refused['code'], refused['retryable'], refused['by']) == (
        'error', 'settings_invalid', False, 'operator'), refused
    assert 'daecore.toml: daemon.keep_runing is not a known setting' in refused['error']
    assert str(settings.parent) not in refused['error'] and len(store.list_records()) == 1
    assert _support(tools, memory) == {'status': 'unavailable'}
    settings.write_bytes(accepted)
    assert _save(tools, content=later)['ok'] and _support(tools, memory) is None


# -- judging ------------------------------------------------------------------


def _every_view(world, memory):
    """The one citation's condition in each view, as (status, was, now, moved_to)."""
    tools, base, store = world
    (cited,) = rendered(tools['inspect'](id=memory))['citations']
    (row,) = [row for row in rendered(tools['inspect'](id=memory, links=True, workspaces='all'))['items'] if row['kind'] == 'cites']
    walk = shown_packet(tools['explore_link'](root=memory, kinds=['cites'], direction='out', workspaces='all'))
    queue = citation_queue(store, base, config=get_context().config())
    problems = [_support(tools, memory) or {}, cited, row.get('repair', {}),
                (walk.get('attention') or [{}])[0].get('repair', {}),
                queue.rows[0]['repair'] if queue.rows else {}]
    conditions = {tuple(shown.get(name) for name in ('status', 'was', 'now', 'moved_to')) for shown in problems}
    assert len(conditions) == 1, problems
    (condition,) = conditions
    status = condition[0] or 'current'
    assert row['status'] == status and row['path'] == 'src/client.py' and walk['counts'].get('outside') == (
        None if status == 'gone' else 1), (row, walk)
    listed = shown_packet(tools['browse'](
        query={'where': {'id_prefix': ['mem_'], 'links': [{'kind': 'cites', 'status': [status]}]}}, workspaces='all'))
    assert [item['id'] for item in listed['items']] == [shown(memory)], listed
    assert queue.counts[status] == 1 and queue.counts['needs_rechecking'] == (status != 'current')
    return condition


def test_every_view_shows_what_the_quoted_words_were_and_are(served):
    memory = _cited(served)
    assert _every_view(served, memory) == (None, None, None, None)
    # Code around the quote is free to change, and so is its indentation.
    _write('src/client.py', '"""Upload."""\n' + CLIENT.replace(QUOTE, f'if True:\n    {QUOTE}\n    PAUSE = 1'))
    assert _every_view(served, memory) == (None, None, None, None)
    for edited in (EDITED, EDITED_BESIDE_A_COPY):
        _write('src/client.py', edited)
        assert _every_view(served, memory) == ('changed', QUOTE, 'MAX_RETRIES = 30', None)
    _write('src/client.py', 'def upload(data):\n    queue.put(data)\n')
    assert _every_view(served, memory) == ('gone', None, None, None)


def test_a_flag_names_the_file_and_the_citation_to_repair(served):
    tools, _base, store = served
    memory = _cited(served)
    _write('src/client.py', EDITED)
    support = _support(tools, memory)
    (entry,) = store.get(memory).citations
    assert (support['target_path'], support['edge_id']) == ('src/client.py', shown(entry['edge_id']))
    assert 'target_id' not in support


def test_a_file_that_moved_is_followed_by_its_name_and_its_words(served):
    _tools, base, _store = served
    memory = _cited(served)
    (_root() / 'src/client.py').unlink()
    _write('lib/upload/client.py', '# moved\n' + CLIENT)
    _write('old/client.py', 'MAX_RETRIES = 30\n')
    _scan(base)
    assert _every_view(served, memory) == ('moved', None, None, 'lib/upload/client.py')
    # Two files that hold the words leave the place unknown.
    _write('old/client.py', CLIENT)
    assert _every_view(served, memory) == ('gone', None, None, None)


def test_a_file_that_cannot_be_read_is_never_called_gone(served, monkeypatch):
    from daecore.workspace import files

    tools, base, store = served
    memory = _cited(served)

    def failing(*_args, **_kwargs):
        raise OSError('the drive is asleep')

    monkeypatch.setattr(files, 'read_regular_observation', failing)
    assert _support(tools, memory) == {'status': 'unavailable'}
    queue = citation_queue(store, base, config=get_context().config())
    assert (queue.rows, queue.counts['pending'], queue.counts['needs_rechecking']) == ([], 1, 0)
    waiting = {'where': {'id_prefix': ['mem_'], 'links': [{'kind': 'cites', 'status': ['pending']}]}}
    assert len(shown_packet(tools['browse'](query=waiting, workspaces='all'))['items']) == 1


def test_a_file_the_project_now_ignores_is_hidden_not_gone(served):
    tools, _base, _store = served
    memory = _cited(served)
    _write('.git/HEAD', 'ref: refs/heads/main\n')
    _write('.gitignore', 'src/\n')
    assert _support(tools, memory)['status'] == 'unresolved'


def test_the_file_judges_its_quote_whatever_the_index_holds(served):
    """A data file indexed after it was quoted keeps its judge, and the walk from it reaches the memory."""
    tools, base, _store = served
    _write('package.json', '{"name": "client", "version": "1.2.0"}\n')
    memory = _cited(served, path='package.json', quote='"version": "1.2.0"')
    with closing(connections.open_db(base)) as conn:
        write_records_document(conn, workspace_id=WS, source_path='package.json')
        conn.commit()
    assert _support(tools, memory) is None
    into = shown_packet(tools['explore_link'](root='package.json', direction='in', kinds=['cites'], workspaces='all'))
    assert shown(memory) in {item['id'] for item in into['items']}, into
    _write('package.json', '{"name": "client", "version": "1.3.0"}\n')
    assert (_support(tools, memory)['was'], _support(tools, memory)['now']) == ('"version": "1.2.0"', '"version": "1.3.0"')


# -- repairing ----------------------------------------------------------------


@pytest.mark.parametrize('edited', [EDITED, EDITED_BESIDE_A_COPY], ids=['alone', 'beside-a-copy'])
def test_a_changed_quote_is_edited_to_the_words_that_stand_now(served, edited):
    tools, _base, store = served
    memory = _cited(served)
    _write('src/client.py', edited)
    support = _support(tools, memory)
    # Words edited where they were cited cannot be renewed; the edit quotes the ones shown.
    refused = _update(tools, memory, renew=[support['edge_id']])
    assert (refused['ok'], refused['code']) == (False, 'quote_not_found'), refused
    edited = _update(tools, memory, edit=[{'edge_id': support['edge_id'], 'target_quote': support['now']}])
    assert edited['ok'], edited
    (entry,) = store.get(memory).citations
    assert (entry['target_quote'], entry['target_binding']['path']) == ('MAX_RETRIES = 30', 'src/client.py')
    assert _support(tools, memory) is None
    # Source code is cited by the words it holds, so an edit cannot drop them.
    refused = _update(tools, memory, edit=[{'edge_id': entry['edge_id'], 'target_quote': None}])
    assert (refused['code'], refused['field']) == ('quote_required', 'edit[0].target_quote')


def test_words_that_moved_are_quoted_again_where_they_stand(served):
    """Another line took their place, so a renewal cannot tell the move from an edit; naming the words settles it."""
    tools, _base, store = served
    memory = _cited(served)
    _write('src/client.py', f'{CLIENT.replace(QUOTE, "import asyncio")}\n\n{QUOTE}\n')
    support = _support(tools, memory)
    assert (support['status'], support['now']) == ('changed', 'import asyncio')
    refused = _update(tools, memory, renew=[support['edge_id']])
    assert refused['code'] == 'quote_not_found' and 'the same ones if they only moved' in refused['error'], refused
    again = _update(tools, memory, edit=[{'edge_id': support['edge_id'], 'target_quote': QUOTE}])
    assert again['ok'], again
    (entry,) = store.get(memory).citations
    assert (entry['target_quote'], entry['target_binding']['suffix']) == (QUOTE, '\n')
    assert _support(tools, memory) is None


def test_a_moved_file_is_followed_by_its_new_path_alone(served):
    tools, base, store = served
    memory = _cited(served)
    (_root() / 'src/client.py').unlink()
    _write('lib/client.py', CLIENT)
    _scan(base)
    support = _support(tools, memory)
    assert support['status'] == 'moved'
    edited = _update(tools, memory, edit=[{'edge_id': support['edge_id'], 'target_path': support['moved_to']}])
    assert edited['ok'], edited
    (entry,) = store.get(memory).citations
    assert (entry['target_quote'], entry['target_binding']['path']) == (QUOTE, 'lib/client.py')
    assert _support(tools, memory) is None


def test_a_renewed_quote_keeps_the_text_beside_it_as_it_is_now(served):
    """The words beside a quote find what replaced it, so a renewal must store those that stand there now."""
    tools, _base, store = served
    memory = _cited(served)
    _write('src/client.py', CLIENT.replace('import time', 'import asyncio'))
    (entry,) = store.get(memory).citations
    renewed = _update(tools, memory, renew=[entry['edge_id']])
    assert renewed['ok'] and renewed['reasserted'] == [shown(entry['edge_id'])], renewed
    (again,) = store.get(memory).citations
    assert 'asyncio' in again['target_binding']['prefix'] and again['target_binding']['path'] == 'src/client.py'


@pytest.mark.parametrize('edited', [EDITED, EDITED_BESIDE_A_COPY], ids=['alone', 'beside-a-copy'])
def test_a_correction_carries_a_quote_that_stands_and_drops_one_that_does_not(served, edited):
    tools, _base, store = served
    memory = _cited(served)

    def correct(target, text):
        reply = shown_packet(tools['correct_memory'](
            operation='replace', correction_reason='Stated exactly.', model=MODEL, new_content=text,
            ctx=_in_workspace(), **correction_arguments(target, text)))
        assert reply['ok'], reply
        return stored(store, reply['id']), reply

    second, reply = correct(memory, 'The upload client tries three times.')
    assert reply['citations_carried'] == ['src/client.py'] and reply['citations_dropped'] == []
    assert [entry['target_quote'] for entry in store.get(second).citations] == [QUOTE]
    _write('src/client.py', edited)
    third, reply = correct(second, 'The upload client tries thirty times.')
    assert reply['citations_dropped'] == [{'target_path': 'src/client.py', 'reason': 'stale'}], reply
    assert store.get(third).citations == []


# -- files a memory both names and cites ---------------------------------------


def _lost(world, *, kept=()):
    """The hourly checks find every file, then for a day none but ``kept``."""
    from daecore.memory.code_references.results import ABSENCE_SECONDS
    from daecore.time_utils import utc_now
    from tests._helpers.name_rounds import publish_round

    now = utc_now().timestamp()
    for at, present in ((1, True), (100, False), (101 + ABSENCE_SECONDS, False)):
        found = present or (lambda target, _workspace: target.reference.value in kept)
        assert publish_round(world[2], now + at, found, workspaces=(WS,)).published


def _missing(tools, memory):
    section = rendered(tools['inspect'](id=memory, include=['code_references']))['code_references']
    return [item['reference'] for item in section.get('items', ())]


def _flagged(tools):
    return rendered(tools['health'](include=['code_references']))['code_references']['flagged_memories']


@pytest.mark.parametrize('name', ['client.py', 'src/client.py', './src/client.py', 'ABSOLUTE'])
def test_a_lost_file_is_reported_once_by_the_citation_of_it(served, name):
    tools, _base, _store = served
    client = _write('src/client.py', CLIENT)
    memory = _cited(served, content=f'The upload client in `{client.as_posix() if name == "ABSOLUTE" else name}` retries.')
    client.unlink()
    _lost(served)
    support = _support(tools, memory)
    assert support['status'] == 'gone' and 'code_references' not in support
    assert _missing(tools, memory) == [] and _flagged(tools) == 0
    listed = rendered(tools['browse'](query={'where': {'code_references': 'flagged'}}, workspaces='all'))
    assert listed['outcome'] == 'empty'


@pytest.mark.parametrize('name', ['server.py', 'other/client.py', 'app/src/client.py', 'Client.py'])
def test_a_lost_file_the_memory_only_names_is_still_flagged(served, name):
    tools, _base, _store = served
    memory = _cited(served, content=f'The upload client retries three times, unlike `{name}`.')
    _lost(served)
    support = _support(tools, memory)
    assert 'status' not in support and support['code_references']['missing'] == 1
    assert _missing(tools, memory) == [name] and _flagged(tools) == 1


def test_a_lost_document_a_memory_cites_counts_in_no_state_of_its_name(served):
    tools, base, _store = served
    with closing(connections.open_db(base)) as conn:
        write_source_document(conn, workspace_id=WS, source_path='docs/guide.md', text='# Guide\n\nRetry three times.\n')
        conn.commit()
    memory = _cited(served, content='The upload client follows `docs/guide.md`.', path='docs/guide.md',
                    quote='Retry three times.')
    # Neither before a check has read the text nor once the file is lost.
    assert 'awaiting_check' not in rendered(tools['health'](include=['code_references']))['code_references']
    _lost(served)
    assert _missing(tools, memory) == [] and _flagged(tools) == 0


def test_a_name_is_flagged_again_once_its_citation_is_removed(served):
    tools, _base, store = served
    memory = _cited(served, content='The upload client in `src/client.py` retries three times.')
    (_root() / 'src/client.py').unlink()
    _lost(served)
    assert _flagged(tools) == 0
    (entry,) = store.get(memory).citations
    assert _update(tools, memory, remove=[entry['edge_id']])['ok']
    assert _missing(tools, memory) == ['src/client.py'] and _flagged(tools) == 1
