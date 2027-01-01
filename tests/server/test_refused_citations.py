"""A write over bad citations names every one, with whole citations that could replace it. A save goes through without them;
a correction or a citation change writes nothing."""
from __future__ import annotations

import json
import threading
from contextlib import closing

import pytest

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.memory.citation_resolution import CITATION_FAULTS
from daecore.server.lifecycle import get_context
from daecore.server.reads import refused_citations
from daecore.server.refusals import next_step
from daecore.server.tool_calls.audit import call_audit, emit_call_audit
from daecore.server.tools import correction
from daecore.storage.index import connections
from daecore.storage.index.document_writers import IndexedDocument, write_document
from daecore.workspace import files
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.memory_revisions import correction_arguments, tool_revision_arguments
from tests._helpers.replies import rendered
from tests.server.test_recall_support import WS, _in_workspace
from tests.server.test_recall_support import _write as _write_guide
from tests.server.test_recall_support import served as served
from tests.server.test_source_quotes import _write

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'generation_publication_authority')

MODEL = 'test-model'
GUIDE = (
    '# Guide\n\nThe guide has two steps.\n\n'
    '## Step 1\n\nPress Go.\n\n### Checks\n\nLook twice.\n\n'
    '## Step 2\n\nPress Go.\n\n### Checks\n\nLook twice.\nLook twice.\n'
)
CODE = 'class Upload:\n    MAX_RETRIES = 3\n    TIMEOUT = 30\n\n\nclass Download:\n    MAX_RETRIES = 3\n    CHUNK = 4096\n'
GOOD = {'target_path': 'docs/guide.md', 'target_quote': 'The guide has two steps.'}
REPEATED = {'target_path': 'docs/guide.md', 'target_quote': 'Press Go.'}
IN_CODE = {'target_path': 'src/client.py', 'target_quote': 'MAX_RETRIES = 3'}
MISSING = {'target_path': 'src/client.py', 'target_quote': 'MAX_RETRIES = 4'}
STEPS = [{**REPEATED, 'target_path': f'docs/guide.md#Step {step}'} for step in (1, 2)]
CLASSES = [{**IN_CODE, 'target_quote': f'class {name}: MAX_RETRIES = 3'} for name in ('Upload', 'Download')]


@pytest.fixture
def tools(served, monkeypatch):
    """The registered tools and their store, over an indexed guide and a source file that both repeat themselves. A busy
    machine must not run out of time here: what the limits do has tests of its own."""
    registered, base, store = served
    monkeypatch.setattr(files, 'ANSWER_SECONDS', 60)
    monkeypatch.setattr(refused_citations, 'CHOICES_SECONDS', 60.0)
    _write_guide(base, GUIDE)
    _write('src/client.py', CODE)
    return registered, store


def _save(tools, *citations, content='Go starts each step.'):
    return tools[0]['remember'](content=content, model=MODEL, citations=list(citations), ctx=_in_workspace())


def _memory(tools):
    """A saved memory with one good citation."""
    return stored(tools[1], rendered(_save(tools, GOOD))['id'])


def _correct(tools, *citations):
    memory, text = _memory(tools), 'Go starts every step.'
    return tools[0]['correct_memory'](
        operation='replace', correction_reason='Stated exactly.', model=MODEL, new_content=text,
        citations=list(citations), ctx=_in_workspace(), **correction_arguments(memory, text))


def _update(tools, memory, **changes):
    return tools[0]['update_citations'](
        id=memory, model=MODEL, ctx=_in_workspace(), **changes, **tool_revision_arguments(memory))


def _add(tools, *citations):
    return _update(tools, _memory(tools), add=list(citations))


def _index(base, path, text):
    with closing(connections.open_db(base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=WS, source_path=path, corpus_state='live', input_sha256='ab' * 32,
            outline=outline_document(text, markdown=True)))
        conn.commit()


def _state(store):
    return [record.to_dict() for record in store.list_records()], len(store.list_events())


BAD = REPEATED, IN_CODE, MISSING, {**GOOD, 'target_path': 'docs/none.md'}


def test_a_save_keeps_the_citations_that_hold_and_hands_back_the_others(tools):
    reply = _save(tools, GOOD, *BAD)
    body = rendered(reply)
    assert (reply.is_error, body['outcome']) == (False, 'created')
    (record,) = tools[1].list_records()
    assert (record.content, [entry['target_quote'] for entry in record.citations]) == (
        'Go starts each step.', [GOOD['target_quote']])
    repeated, code, missing, no_file = body['citations_refused']
    assert repeated['message'].startswith('the citation of docs/guide.md: target_quote occurs 2 times')
    assert (repeated['citation'], repeated['choices'], code['choices']) == ('citations[1]', STEPS, CLASSES)
    assert (missing['part_found'], no_file['code']) == ('MAX_RETRIES =', 'not_indexed')
    assert body['evidence_policy'] == refused_citations.EVIDENCE_LINE
    # The suggested call repairs them, once the agent has picked.
    (call,) = body['next']
    assert call['arguments'] == {'id': body['id'], 'memory_revision': body['memory_revision']}
    repaired = rendered(tools[0][call['tool']](
        **call['arguments'], model=MODEL, add=[STEPS[1], CLASSES[0]], ctx=_in_workspace()))
    assert (repaired['outcome'], repaired['active_citations']) == ('updated', 3), repaired


def test_a_memory_is_saved_even_when_none_of_its_citations_hold(tools):
    body = rendered(_save(tools, MISSING))
    assert (body['outcome'], [item['code'] for item in body['citations_refused']]) == ('created', ['quote_not_found'])
    assert tools[1].list_records()[0].citations == []


def test_saving_the_text_again_adds_what_holds_now(tools):
    first = rendered(_save(tools, REPEATED))
    again = rendered(_save(tools, STEPS[0], MISSING))
    assert (again['outcome'], again['id'], len(again['citations_refused'])) == ('reaffirmed', first['id'], 1)
    assert len(tools[1].list_records()[0].citations) == 1


def test_a_retired_memory_is_readopted_with_the_citations_that_hold(tools):
    memory = _memory(tools)
    assert rendered(tools[0]['correct_memory'](
        operation='retire', correction_reason='Retired by mistake.', model=MODEL, ctx=_in_workspace(),
        **correction_arguments(memory)))['outcome'] == 'retired'
    token = rendered(_save(tools))['retirement']['retirement_revision']
    body = rendered(tools[0]['remember'](
        content='Go starts each step.', model=MODEL, citations=[STEPS[0], MISSING], ctx=_in_workspace(),
        readopt={'retirement_revision': token, 'correction_reason': 'It holds after all.'}))
    assert (body['outcome'], [item['citation'] for item in body['citations_refused']]) == ('readopted', ['citations[1]'])
    assert [entry['target_quote'] for entry in tools[1].get(memory).citations] == [GOOD['target_quote'], 'Press Go.']


def test_a_repeated_save_says_where_and_why_but_keeps_none_of_the_words(tools):
    """The replay ledger outlives the reply, and a message or a choice can hold words of a source."""
    first, again = (rendered(_save(tools, GOOD, REPEATED)) for _ in range(2))
    assert again['retry']['replayed'] and again['citations_refused'] == [{'citation': 'citations[1]', 'code': 'ambiguous_quote'}]
    assert 'holds no `choices`' in again['next'][0]['reason']
    assert again['next'][0]['arguments'] == first['next'][0]['arguments']
    # Once the memory changed, perhaps by this repair, the call is no longer suggested.
    assert rendered(_update(tools, stored(tools[1], first['id']), add=[STEPS[0]]))['outcome'] == 'updated'
    assert 'next' not in rendered(_save(tools, GOOD, REPEATED))


def test_choices_are_sought_only_once_the_memory_is_saved(tools, monkeypatch):
    seen = []

    def search(*_refused, **_until):
        seen.append([record.content for record in tools[1].list_records()])
        raise RuntimeError('no choices today')

    monkeypatch.setattr(refused_citations, 'citation_choices', search)
    body = rendered(_save(tools, REPEATED))
    assert seen == [['Go starts each step.']]
    assert (body['outcome'], 'choices' in body['citations_refused'][0], len(body['next'])) == ('created', False, 1)


def test_a_save_without_some_citations_asks_for_those_alone(tools):
    """It names the guide, which it does not cite now, but `citations_refused` already says so."""
    content = 'Go starts each step; see [the guide](docs/guide.md).'
    assert 'files_mentioned_uncited' not in str(rendered(_save(tools, REPEATED, content=content)))
    assert 'files_mentioned_uncited' in str(rendered(_save(tools, content=f'{content} Twice.')))


def test_a_save_without_some_citations_records_their_number_and_no_words(tools, monkeypatch):
    rows = []
    monkeypatch.setattr('daecore.observability.event_log.append_mcp_event',
                        lambda kind, _level, **row: rows.append((kind, row)))
    with call_audit('remember', {}) as audit:
        reply = _save(tools, GOOD, REPEATED, MISSING)
        emit_call_audit(audit, None, result=reply, failure=None, duration_ms=1.0, registered=True)
    ((kind, row),) = rows
    assert (kind, row['citations_refused']) == ('write_audit', 2) and 'Press Go.' not in str(row)


def test_another_write_never_waits_for_the_search(tools, monkeypatch):
    """The file changes between the two checks of one correction, so the second refuses it with the store already held.
    Another write must be over before the search, not only once the call ends."""
    _write('src/client.py', CODE.replace('MAX_RETRIES = 3', 'MAX_RETRIES = 5', 1))
    memory, text, lookups, finished = _memory(tools), 'Go starts every step.', [], []
    find, search = correction.corpus_citation_resolver, refused_citations.citation_choices

    def lookup(citations, **home):
        lookups.append(citations)
        if len(lookups) == 2:
            _write('src/client.py', CODE)
        return find(citations, **home)

    def searching(*refused, **until):
        other = threading.Thread(target=tools[1].remember, args=('Another write.',))
        other.start()
        other.join(timeout=20)
        finished.append(not other.is_alive())
        return search(*refused, **until)

    monkeypatch.setattr(correction, 'corpus_citation_resolver', lookup)
    monkeypatch.setattr(refused_citations, 'citation_choices', searching)
    body = rendered(tools[0]['correct_memory'](
        operation='replace', correction_reason='Stated exactly.', model=MODEL, new_content=text, citations=[IN_CODE],
        ctx=_in_workspace(), **correction_arguments(memory, text)))
    assert (body['outcome'], finished) == ('refused', [True])
    assert body['citations_refused'][0]['choices'] == CLASSES
    assert tools[1].get(memory).is_current


@pytest.mark.parametrize(('write', 'where'), [(_correct, 'citations'), (_add, 'add')],
                         ids=['correct_memory', 'update_citations'])
def test_a_refused_write_names_every_bad_citation_and_what_could_replace_it(tools, write, where):
    reply = write(tools, GOOD, *BAD)
    body, saved = rendered(reply), _state(tools[1])
    assert (reply.is_error, body['outcome'], body['error']['code']) == (True, 'refused', 'ambiguous_quote')
    # `error` describes the first; the others each say what is wrong.
    first, code, missing, no_file = body['citations_refused']
    assert body['error']['message'].startswith(f'{where}[1]: the citation of docs/guide.md: target_quote occurs 2 times')
    assert first == {'citation': f'{where}[1]', 'code': 'ambiguous_quote', 'choices': STEPS}
    assert (code['citation'], code['choices']) == (f'{where}[2]', CLASSES) and 'on line 2 and on line 7' in code['message']
    assert (missing['code'], missing['part_found'], 'choices' in missing) == ('quote_not_found', 'MAX_RETRIES =', False)
    assert (no_file['citation'], no_file['code']) == (f'{where}[4]', 'not_indexed')
    assert '`citations_refused`' in body['error']['action'] and '`choices`' in body['error']['action']
    assert body['evidence_policy'] == refused_citations.EVIDENCE_LINE
    assert _state(tools[1]) == saved and not any('Press Go.' in str(record) for record in saved[0])


@pytest.mark.parametrize('citation', [
    REPEATED, IN_CODE, {**REPEATED, 'target_quote': 'Look twice.'}, {**REPEATED, 'target_path': 'guide.md'},
    {**REPEATED, 'target_path': 'docs/guide.md#Guide', 'source_quote': 'Go'},
    {**REPEATED, 'target_path': 'docs/guide.md#checks'}, {**REPEATED, 'source_quote': 'not in the text'},
    {'target_id': shown(document_id(WS, 'docs/guide.md')), 'target_quote': 'Press Go.'},
], ids=['headings', 'code', 'repeated-in-one-section', 'by-filename', 'under-a-heading', 'under-another-heading',
        'with-a-bad-quote-of-the-memory', 'by-id'])
def test_every_choice_is_accepted_as_written_and_lands_on_a_place_of_its_own(tools, citation):
    (refused,) = rendered(_save(tools, citation))['citations_refused']
    spans = []
    for number, choice in enumerate(refused['choices']):
        saved = rendered(_save(tools, choice, content=f'Go starts step {number}.'))
        assert 'citations_refused' not in saved, saved
        (entry,) = tools[1].get(stored(tools[1], saved['id'])).citations
        assert ' '.join(entry['target_quote'].split()) == choice['target_quote']
        spans.append(tuple(entry['target_span']))
    # The quote stands this often, and each choice names one of those places.
    text = CODE if citation is IN_CODE else GUIDE
    assert len(set(spans)) == len(spans) == text.count(citation['target_quote'])


def test_a_heading_with_no_title_of_its_own_is_named_by_its_slug_and_the_words_over_it_by_their_lines(tools, served):
    """Each step holds the words itself and in a section every step has, so no title says which copy is meant."""
    page = '## {}\n\nPress Go.\n\n### Notes\n\nPress Go.\n\n'
    _write_guide(served[1], f'# Guide\n\n{page.format("A")}{page.format("B")}')
    (refused,) = rendered(_save(tools, REPEATED))['citations_refused']
    assert refused['choices'] == [
        {'target_path': 'docs/guide.md', 'target_quote': '## A Press Go.'},
        {'target_path': 'docs/guide.md#notes', 'target_quote': 'Press Go.'},
        {'target_path': 'docs/guide.md', 'target_quote': '## B Press Go.'},
        {'target_path': 'docs/guide.md#notes-1', 'target_quote': 'Press Go.'},
    ]


def test_a_title_that_names_another_place_is_never_offered(tools, served):
    """`Usage` is also an anchor in the section before it, which holds the same words, and a title with `..` reads as the
    way to another file."""
    _write_guide(served[1], (
        '# Guide\n\n## Setup\n\nPress Go.\n\n<a name="Usage"></a>\n\n## Usage\n\nPress Go.\n\n'
        '## Reject foo/../other.md\n\nPress Go.\n'))
    _index(served[1], 'docs/other.md', '# Other\n\nPress Go.\n')
    (refused,) = rendered(_save(tools, REPEATED))['citations_refused']
    assert [choice['target_path'] for choice in refused['choices']] == [
        'docs/guide.md#Setup', 'docs/guide.md#usage', 'docs/guide.md#reject-fooothermd']
    for choice, heading in zip(refused['choices'], ['Setup', 'Usage', 'Reject foo/../other.md'], strict=True):
        saved = rendered(_save(tools, choice, content=f'Go starts {heading}.'))
        (entry,) = tools[1].get(stored(tools[1], saved['id'])).citations
        assert (entry['target_binding']['path'], entry['target_binding']['heading']['path'][-1]) == ('docs/guide.md', heading)


def test_a_heading_no_path_can_name_is_given_by_its_id(tools, served):
    """In a path, `#` ends the file's name, so a file whose own name holds one is found only whole."""
    _index(served[1], 'docs/c#.md', GUIDE)
    (refused,) = rendered(_save(tools, {**REPEATED, 'target_path': 'docs/c#.md'}))['citations_refused']
    assert [choice['target_id'] for choice in refused['choices']] == [
        shown(heading_id(WS, 'docs/c#.md', ('Guide', f'Step {step}'), 0)) for step in (1, 2)]
    assert 'citations_refused' not in rendered(_save(tools, refused['choices'][1], content='Go starts step 2.'))


def test_an_edit_is_offered_as_an_edit(tools):
    memory = _memory(tools)
    (made,) = tools[1].get(memory).citations
    body = rendered(_update(tools, memory, edit=[{'edge_id': made['edge_id'], **REPEATED}]))
    (refused,) = body['citations_refused']
    assert refused['choices'] == [{'edge_id': shown(made['edge_id']), **step} for step in STEPS]
    assert 'goes in `edit`' in body['error']['action']
    edited = rendered(_update(tools, memory, edit=refused['choices'][1:]))
    assert edited['outcome'] == 'updated', edited
    (entry,) = tools[1].get(memory).citations
    assert entry['target_binding']['heading']['path'] == ['Guide', 'Step 2']


def test_an_edit_that_drops_the_memorys_own_quote_is_offered_with_it_dropped(tools):
    """An edit keeps a quote it leaves out."""
    memory = stored(tools[1], rendered(_save(tools, {**GOOD, 'source_quote': 'Go'}))['id'])
    (made,) = tools[1].get(memory).citations
    change = {'edge_id': made['edge_id'], **REPEATED}
    (kept,) = rendered(_update(tools, memory, edit=[change]))['citations_refused']
    (bad,) = rendered(_update(tools, memory, edit=[{**change, 'source_quote': 'not in the text'}]))['citations_refused']
    (dropped,) = rendered(_update(tools, memory, edit=[{**change, 'source_quote': None}]))['citations_refused']
    assert (kept['choices'][0]['source_quote'], 'source_quote' in bad['choices'][0]) == ('Go', False)
    assert rendered(_update(tools, memory, edit=dropped['choices'][:1]))['outcome'] == 'updated'
    assert [(entry['source_quote'], entry['target_quote']) for entry in tools[1].get(memory).citations] == [(None, 'Press Go.')]


def test_a_heading_that_stands_in_several_places_is_named_by_what_tells_them_apart(tools):
    asked = {'target_path': 'docs/guide.md#Checks', 'target_quote': 'Look twice.'}
    (refused,) = rendered(_save(tools, asked))['citations_refused']
    first, second = 'docs/guide.md#checks', 'docs/guide.md#checks-1'
    assert f'{first} (under Guide > Step 1) or {second} (under Guide > Step 2)' in refused['message']
    assert 'citations_refused' not in rendered(_save(tools, {**asked, 'target_path': first}, content='Checks look twice.'))


def test_a_heading_the_file_does_not_have_is_named_as_the_argument_at_fault(tools):
    body = rendered(_add(tools, {**GOOD, 'target_path': 'docs/guide.md#Step 9'}))
    assert (body['error']['code'], body['error']['field']) == ('invalid_request', 'add[0].target_path')
    assert "docs/guide.md has no heading 'Step 9'" in body['error']['message']
    assert body['citations_refused'] == [{'citation': 'add[0]', 'code': 'invalid_request'}]


def test_an_unreadable_index_refuses_the_whole_save_and_is_asked_once(tools, monkeypatch):
    """No citation can be judged then, so none is at fault. Asking again for each would hold the writer lock."""
    asked = []

    def locked(*, allow_build):
        asked.append(allow_build)
        raise OSError('index is locked')

    monkeypatch.setattr(get_context(), 'searcher', locked)
    body = rendered(_save(tools, REPEATED, IN_CODE, MISSING))
    assert (body['error']['code'], body['error']['retryable'], len(asked)) == ('citation_lookup_failed', True, 1)
    assert 'citations_refused' not in body and tools[1].list_records() == []


def test_only_a_fault_the_agent_can_repair_lets_the_next_citation_be_judged():
    for code in CITATION_FAULTS:
        step = next_step(code)
        assert (step.by, step.retryable) == ('agent', False), code


@pytest.mark.parametrize(('name', 'value', 'shown_choices'), [
    ('CHOICES_SHOWN', 1, 1), ('CHOICES_BYTES', 100, 1), ('CHOICES_BYTES', 10, None), ('CHOICES_SECONDS', -1.0, None),
])
def test_choices_stay_within_the_reply_and_its_time(tools, monkeypatch, name, value, shown_choices):
    monkeypatch.setattr(refused_citations, name, value)
    body = rendered(_save(tools, REPEATED))
    (refused,) = body['citations_refused']
    assert (len(refused['choices']) if 'choices' in refused else None) == shown_choices
    assert ('evidence_policy' in body) is (shown_choices is not None)


def test_refused_citations_share_the_room_for_choices(tools, monkeypatch):
    room = len(json.dumps(STEPS[0])) + len(json.dumps(CLASSES[0]))
    monkeypatch.setattr(refused_citations, 'CHOICES_BYTES', 2 * room)
    alone, shared = rendered(_save(tools, IN_CODE)), rendered(_save(tools, IN_CODE, REPEATED, content='Both.'))
    assert [len(one['choices']) for one in alone['citations_refused']] == [2]
    assert [len(one['choices']) for one in shared['citations_refused']] == [1, 2]


def test_a_search_for_choices_that_fails_leaves_the_refusal_as_it_is(tools, monkeypatch):
    def broken(*_refused, **_until):
        raise RuntimeError('no choices today')

    monkeypatch.setattr(refused_citations, 'citation_choices', broken)
    body = rendered(_add(tools, REPEATED, MISSING))
    assert body['error']['code'] == 'ambiguous_quote'
    assert [item['code'] for item in body['citations_refused']] == ['ambiguous_quote', 'quote_not_found']
