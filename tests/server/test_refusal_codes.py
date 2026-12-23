"""One cause has one refusal code in every tool, and every refusal says what to do next.

Each tool that takes an id gets the same faulty reference and must answer with the same code, and every
refusal carries the next step and who takes it. A code no step was recorded for cannot be built at all.
"""
from __future__ import annotations

import inspect
import json
import os
import re
from contextlib import closing

import pytest

from daecore.server.lifecycle import get_context as serving_context
from daecore.server.reads import pagination
from daecore.server.refusals import failure_codes, next_step
from daecore.storage.index import chunk_projection, connections, model_policy
from daecore.time_utils import sortable_time
from tests._helpers.evidence_ids import MEMORIES_WITH_SHARED_PREFIX, corp_ref, corr_ref, mem_ref
from tests._helpers.memory_revisions import ABSENT_REVISION, correction_arguments
from tests._helpers.serving_index import generation_lease_when_free
from tests._server_test_helpers import _BASIC_TOML, configured_server, text_of

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'manual_memory_projection')


@pytest.fixture
def tools(monkeypatch):
    """Every registered tool over a real store and an empty serving index, so each reaches its id check."""
    from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
    from tests._helpers.execution_profile import stamp_embedding_execution

    server, _ = configured_server(_BASIC_TOML)
    serving_context().memory_store().list_events()
    base = serving_context().config().index_path
    with closing(connections.open_db(base)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        stamp_build_contract_meta(conn, character_geometry())
        stamp_embedding_execution(conn)
        conn.commit()
    monkeypatch.setattr(model_policy, 'infer_embed_dim', lambda _model: 3)
    with generation_lease_when_free(base):
        yield {tool.name: tool.fn for tool in server.mcp._tool_manager.list_tools()}


def _refusal(result) -> dict:
    body = json.loads(text_of(result))
    assert body['outcome'] == 'refused', body
    error = body['error']
    # Every refusal says what to do next and who does it.
    assert error['action'].strip() and error['action_by'] in {'agent', 'operator'}, error
    return body


def _id_calls(tools, reference):
    """Every registered tool that takes a memory id, called with ``reference`` and otherwise valid arguments."""
    return {
        'inspect': lambda: tools['inspect'](id=reference),
        'explore_link': lambda: tools['explore_link'](root=reference, workspaces='all'),
        'annotate_memory': lambda: tools['annotate_memory'](id=reference, model=None, content='A note.',
                                                            memory_revision=ABSENT_REVISION),
        'correct_memory': lambda: tools['correct_memory'](
            operation='retire', targets=[{'id': reference, 'memory_revision': ABSENT_REVISION}],
            correction_reason='No longer true.', model=None),
        'update_citations': lambda: tools['update_citations'](
            id=reference, model=None, memory_revision=ABSENT_REVISION,
            remove=['edge_' + '0' * 64]),
    }


@pytest.mark.parametrize(('ref', 'code', 'reason'), [
    ('imp_abcdef12', 'invalid_id', 'imp_abcdef12 is imported source-owned memory and cannot enter correct_memory; '
     'that operation accepts mem_ references. Imported memory changes through its source agent.'),
    ('mem_00000000', 'not_found', 'no Daecore-owned memory matches mem_00000000'),
    ('mem_da682d06', 'ambiguous_id', 'mem_da682d06 matches more than one Daecore-owned memory reference; '
     'name one exactly: {choices}'),
], ids=['wrong-kind', 'unknown', 'ambiguous'])
def test_agent_correction_keeps_the_reference_refusals_word_for_word(tools, ref, code, reason):
    if code == 'ambiguous_id':
        store = serving_context().memory_store()
        ids = sorted(store.remember(text).record.id for text in MEMORIES_WITH_SHARED_PREFIX)
        reason = reason.format(choices=', '.join(ids))
    error = _refusal(_id_calls(tools, ref)['correct_memory']())['error']
    assert (error['code'], error['message']) == (code, f'targets[0].id: {reason}')


@pytest.mark.parametrize(('tool', 'field'), [
    ('inspect', ''), ('explore_link', ''), ('annotate_memory', 'id: '), ('update_citations', 'id: '),
])
def test_agent_tools_keep_the_exact_choices_for_an_ambiguous_memory(tools, tool, field):
    store = serving_context().memory_store()
    ids = sorted(store.remember(text).record.id for text in MEMORIES_WITH_SHARED_PREFIX)
    ref = 'mem_da682d06'
    error = _refusal(_id_calls(tools, ref)[tool]())['error']
    assert error['code'] == 'ambiguous_id'
    assert error['message'] == (f'{field}{ref} matches more than one Daecore-owned memory reference; '
                                f'name one exactly: {", ".join(ids)}')


def test_agent_revert_keeps_the_source_agent_redirect(tools):
    error = _refusal(tools['revert_correction'](correction_id='imp_abcdef12', model=None))['error']
    assert (error['code'], error['message']) == (
        'invalid_id', 'correction_id: imp_abcdef12 is imported source-owned memory and cannot enter correction reversion; '
        'that operation accepts corr_ references. Imported memory changes through its source agent.')


@pytest.mark.parametrize(('reference', 'code'), [
    ('mem_not-an-id', 'invalid_id'),
    (mem_ref('never-saved'), 'not_found'),
])
def test_every_tool_names_one_cause_of_a_bad_memory_id_the_same_way(tools, reference, code):
    codes = {name: _refusal(call())['error']['code'] for name, call in _id_calls(tools, reference).items()}
    assert codes == dict.fromkeys(codes, code)


@pytest.mark.parametrize(('reference', 'code'), [
    ('corr_not-an-id', 'invalid_id'),
    (corr_ref('never-made'), 'not_found'),
])
def test_undo_names_a_bad_correction_id_as_every_tool_names_a_bad_id(tools, reference, code):
    assert _refusal(tools['revert_correction'](correction_id=reference, model=None))['error']['code'] == code


def test_every_write_refuses_a_retired_memory_as_retired_and_says_what_replaced_it(tools):
    store = serving_context().memory_store()
    old = store.remember('The proxy listens on port 8080.').record
    replaced = json.loads(text_of(tools['correct_memory'](
        operation='replace', correction_reason='It moved.', new_content='The proxy listens on port 9090.',
        model=None, **correction_arguments(old.id, 'The proxy listens on port 9090.'))))
    assert replaced['outcome'] == 'replaced', replaced
    revision = store.observe(old.id).memory_revision
    # A note may still be added to a retired memory, so only the writes that change it are refused.
    calls = {
        'correct_memory': lambda: tools['correct_memory'](
            operation='retire', targets=[{'id': old.id, 'memory_revision': revision}],
            correction_reason='No longer true.', model=None),
        'update_citations': lambda: tools['update_citations'](
            id=old.id, model=None, memory_revision=revision,
            remove=['edge_' + '0' * 64]),
        'remember': lambda: tools['remember'](content='The proxy moved in March.', model=None,
                                              citations=[{'target_id': old.id}]),
    }
    for name, call in calls.items():
        refused = _refusal(call())
        assert refused['error']['code'] == 'target_retired', (name, refused)
        # Both replies show ids in the same shortened form.
        assert refused.get('retirement', {}).get('current_id') == replaced['id'], (name, refused)


def test_a_retired_citation_says_to_change_the_citation_not_the_memory_being_written(tools):
    """The same code also refuses changing a retired memory, whose next step would send this caller to the wrong one."""
    store = serving_context().memory_store()
    old, held = (store.remember(text).record for text in ('The proxy listens on port 8080.', 'The proxy logs to disk.'))
    tools['correct_memory'](operation='replace', correction_reason='It moved.', model=None,
                            new_content='The proxy listens on port 9090.',
                            **correction_arguments(old.id, 'The proxy listens on port 9090.'))
    revision, cited = store.observe(held.id).memory_revision, [{'target_id': old.id}]
    calls = {
        'citations[0]': (
            lambda: tools['remember'](content='The proxy moved in March.', model=None, citations=cited),
            lambda: tools['correct_memory'](
                operation='replace', targets=[{'id': held.id, 'memory_revision': revision}], model=None,
                correction_reason='It logs elsewhere.', new_content='The proxy logs to syslog.', citations=cited)),
        'add[0]': (lambda: tools['update_citations'](id=held.id, model=None, memory_revision=revision, add=cited),),
    }
    for entry, sent in calls.items():
        for call in sent:
            error = _refusal(call())['error']
            assert error['code'] == 'target_retired' and error['message'].startswith(f'{entry}: '), error
            assert error['action'].startswith('Change the citation the error names'), error
    itself = _refusal(tools['update_citations'](id=old.id, model=None, memory_revision=store.observe(
        old.id).memory_revision, remove=['edge_' + '0' * 64]))['error']
    assert itself['action'] == next_step('target_retired').action


def test_every_tool_names_a_passage_id_the_index_does_not_hold_as_not_found(tools):
    # A reindex deletes the passages it replaces, so a gone passage's id is indistinguishable from a mistyped one.

    reference = corp_ref('never-indexed')
    store = serving_context().memory_store()
    memory = store.remember('The queue holds 64 jobs.').record
    revision = store.observe(memory.id).memory_revision
    calls = {
        'inspect': lambda: tools['inspect'](id=reference),
        'explore_link': lambda: tools['explore_link'](root=reference, workspaces='all'),
        'remember': lambda: tools['remember'](content='The queue holds at most 64 jobs.', model=None,
                                              citations=[{'target_id': reference}]),
        'update_citations': lambda: tools['update_citations'](
            id=memory.id, model=None, memory_revision=revision,
            add=[{'target_id': reference}]),
    }
    codes = {name: _refusal(call())['error']['code'] for name, call in calls.items()}
    assert codes == dict.fromkeys(codes, 'not_found')


def test_every_tool_leaves_an_unreadable_workspace_registry_to_the_operator(tools, monkeypatch):
    monkeypatch.setattr('daecore.server.scoping.load_registry_or_none', lambda: None)
    reference = corp_ref('any-passage')
    calls = {
        'inspect': lambda: tools['inspect'](id=reference),
        'explore_link': lambda: tools['explore_link'](root=reference, workspaces='all'),
        'remember': lambda: tools['remember'](content='The queue holds at most 64 jobs.', model=None,
                                              citations=[{'target_id': reference}]),
    }
    for name, call in calls.items():
        body = json.loads(text_of(call()))
        error = body['error']
        assert (body['outcome'], error['code'], error['action_by'], error['retryable']) == (
            'error', 'workspace_registry_unavailable', 'operator', False), (name, body)


def test_every_tool_refuses_a_cursor_from_before_a_restart_alike(tools, monkeypatch):
    """The same call can never succeed again, so no tool may say that a retry helps."""
    memory, now = mem_ref('any-memory'), sortable_time('2026-12-01T00:00:00Z')
    asked = {
        ('browse', 'browse'): {'workspaces': 'all'},
        ('fetch_stats', 'stats_groups'): {'workspaces': 'all', 'query': {'group': ['creator_model']}},
        ('recent_context', 'recent_context'): {'workspaces': 'all'},
        ('health', 'health_queue'): {'queue': 'citations'},
        ('explore_link', 'explore_link'): {'root': memory, 'workspaces': 'all'},
        ('inspect', 'inspection'): {'id': memory},
        ('inspect', 'inspect_links'): {'id': memory, 'links': True},
        ('recall', 'recall'): {'query': 'Which port does the proxy use?', 'workspaces': 'all'},
    }
    assert {tool for tool, _kind in asked} == {
        name for name, tool in tools.items() if 'cursor' in inspect.signature(tool).parameters}
    # What a cursor of each kind carries besides its position; most carry the time their first page was read.
    carried = {'recent_context': {'fixed_points': {'memory': now}}, 'health_queue': {}, 'inspection': {}}
    cursors = {kind: pagination.encode_cursor('request', 'state', ['1', '1'], kind=kind, **carried.get(kind, {'now': now}))
               for _tool, kind in asked}
    monkeypatch.setattr(pagination, '_KEY', os.urandom(32))
    answers = {}
    for (tool, kind), arguments in asked.items():
        error = _refusal(tools[tool](**arguments, cursor=cursors[kind]))['error']
        answers[tool, kind] = error['code'], error['retryable'], error['action']
    assert answers == dict.fromkeys(asked, ('cursor_stale', False, next_step('cursor_stale').action))


def test_a_step_asks_the_agent_to_retry_exactly_when_a_retry_can_work():
    """A reply that says one thing in words and another in `retryable` leaves the agent to guess."""
    steps = {code: step for code in failure_codes() if (step := next_step(code)).by == 'agent'}
    assert {code for code, step in steps.items() if re.search(r'\b(?:retry|repeat)\b', step.action, re.IGNORECASE)} == {
        code for code, step in steps.items() if step.retryable}


def test_every_tool_names_the_argument_a_malformed_request_gets_wrong(tools):
    store = serving_context().memory_store()
    memory = store.remember('The cache holds 256 entries.').record
    revision = store.observe(memory.id).memory_revision
    calls = {
        'query': lambda: tools['recall']('   '),
        'query.order': lambda: tools['browse'](query={'order': 'sideways'}),
        'query.measure': lambda: tools['fetch_stats'](query={'measure': 'most'}),
        'max_depth': lambda: tools['explore_link'](root=memory.id, max_depth=99),
        'workspaces[0]': lambda: tools['explore_link'](root=memory.id, workspaces=['no-such-workspace']),
        'targets': lambda: tools['correct_memory'](
            operation='merge', targets=[{'id': memory.id, 'memory_revision': revision}],
            correction_reason='Duplicates.', new_content='The cache holds 256 entries in total.', model=None),
        'targets[0].memory_revision': lambda: tools['correct_memory'](
            operation='retire', targets=[{'id': memory.id, 'memory_revision': 'not-a-token'}],
            correction_reason='No longer true.', model=None),
        'note_id': lambda: tools['annotate_memory'](id=memory.id, operation='edit', content='A note.', model=None,
                                                    memory_revision=revision),
        'readopt.retirement_revision': lambda: tools['remember'](
            content='The cache holds 512 entries.', model=None,
            readopt={'retirement_revision': 'not-a-token', 'correction_reason': 'It came back.'}),
        'correction_id': lambda: tools['revert_correction'](correction_id=' ', model=None),
    }
    # An optional pinned read names its token too, in both inspection modes.
    pinned = {'evidence': lambda: tools['inspect'](id=memory.id, memory_revision='not-a-token'),
              'links': lambda: tools['inspect'](id=memory.id, links=True, memory_revision='not-a-token')}
    named_pins = {mode: (error['code'], error.get('field'))
                  for mode, call in pinned.items() for error in [_refusal(call())['error']]}
    assert named_pins == dict.fromkeys(pinned, ('invalid_request', 'memory_revision'))
    named = {}
    for field, call in calls.items():
        error = _refusal(call())['error']
        named[field] = (error['code'], error.get('field'))
    assert named == {field: ('invalid_request', field) for field in calls}


def test_a_failure_whose_code_has_no_next_step_cannot_be_built():
    from daecore.server.packet_contracts import envelope

    with pytest.raises(ValueError, match='no recorded next step'):
        envelope('inspect', outcome='refused', ok=False, code='made_up_cause', duration_ms=0)
    with pytest.raises(ValueError, match='names the argument at fault'):
        envelope('inspect', outcome='refused', ok=False, code='invalid_request', duration_ms=0)
