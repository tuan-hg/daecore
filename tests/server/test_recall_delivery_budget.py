"""The actual single-text SDK result fits a code-mode host's JSON output bound."""
import copy
import json
import time
from types import SimpleNamespace

import pytest

from daecore.retrieval.context_composer import RESPONSE_BUDGET_BYTES, compose_context_bundle
from daecore.server.packets import PendingToolResult, recall_delivery_size, recall_packet
from tests._helpers.evidence_ids import corp_ref, shown
from tests._helpers.recall_packet import with_recording_date, with_recording_dates


@pytest.mark.parametrize('unit', [
    'host delivery proof: exact indexed evidence. ',
    '"line"\n\\structured\tvalue ',
    '\u5f15\u7528\u306e\u4f4d\u7f6e \u2014 gi\u1eef nguy\u00ean kho\u1ea3ng tr\u1eafng. ',
])
def test_twenty_selected_passages_fit_the_actual_escaped_sdk_envelope(unit):
    atoms = with_recording_dates([dict(chunk_id=corp_ref(str(i)), text=f'BEGIN_{i:02d} ' + unit * 300,
                  source_path=f'fixture/file {i:02d}.md', section_path='Evidence', selection_confident=True)
             for i in range(20)])
    atoms[0]['text'] = 'Short evidence stays complete.\n'
    originals = copy.deepcopy(atoms)
    bundle = compose_context_bundle('query', atoms, selection={'status': 'confident', 'depth': 20})
    before = copy.deepcopy(bundle)
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    result = PendingToolResult(packet)
    result.validate(recall_packet)
    sdk_result = result.serialize(time.perf_counter() - 12345.678)
    # The captured host calls text(await tool(...)): JSON.stringify of the MCP
    # result charges escaping of its text body again. Use the real SDK object,
    # not the production estimator, to establish this boundary independently.
    wire = json.dumps(sdk_result.model_dump(by_alias=True, exclude_none=True),
                      ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    assert 39_000 <= len(wire) <= RESPONSE_BUDGET_BYTES
    assert len(wire) == recall_delivery_size(packet)
    # The captured code-mode wrapper drops resultType; including the SDK's
    # complete form is conservative and does not assume that host omission.
    assert set(json.loads(wire)) == {'content', 'isError', 'resultType'}
    body = json.loads(sdk_result.content[0].text)
    assert body['returned'] == len(body['items']) == 20
    assert [row['id'] for row in body['items']] == [shown(row['chunk_id']) for row in atoms]
    assert [row['rank'] for row in body['items']] == list(range(1, 21))
    assert body['items'][0]['content'] == atoms[0]['text']
    assert not {'shortened', 'original_chars'} & body['items'][0].keys()
    for original, row in zip(atoms[1:], body['items'][1:], strict=True):
        assert row['content'] and original['text'].startswith(row['content'])
        assert row['shortened'] and row['original_chars'] == len(original['text'])
        assert row['source_path'] == original['source_path'] and row['section_path'] == 'Evidence'
    assert 'inspect(id)' in body['inspection_hint']
    assert atoms == originals and bundle == before


def test_whole_evidence_near_inner_limit_is_shortened_for_the_outer_envelope():
    # A body below the old ceiling can exceed the host limit after its quotes
    # and backslashes are escaped. No character/token multiplier is involved.
    text = '"qualified" \\exact\tline\n' * 1100
    atom = with_recording_date(dict(chunk_id=corp_ref('escaped'), text=text, selection_confident=True))
    bundle = compose_context_bundle('q', [atom], selection={'status': 'confident', 'depth': 1}, bounded=False)
    assert bundle['items'][0]['excerpt'] == text
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    result = PendingToolResult(packet).serialize(time.perf_counter())
    assert len(result.model_dump_json(by_alias=True, exclude_none=True).encode()) <= RESPONSE_BUDGET_BYTES
    row = json.loads(result.content[0].text)['items'][0]
    assert row['content'] and text.startswith(row['content']) and row['content'] != text
    assert row['shortened'] and row['original_chars'] == len(text)
    assert bundle['items'][0]['excerpt'] == text


def test_elapsed_time_does_not_change_returned_evidence():
    text = 'x' * 50_000
    atom = with_recording_date(dict(chunk_id=corp_ref('duration'), text=text, selection_confident=True))
    bundle = compose_context_bundle('q', [atom], selection={'status': 'confident', 'depth': 1}, bounded=False)
    before = copy.deepcopy(bundle)
    expected = None
    for duration in (0., 9.9, 10., 99.9, 100., 999.9, 1000., 29_999.9):
        packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle,
                               duration_ms=duration)
        assert packet['duration_ms'] == duration
        semantic = {key: value for key, value in packet.items() if key != 'duration_ms'}
        if expected is None:
            expected = semantic
        assert semantic == expected
        item = packet['items'][0]
        assert item['shortened'] and item['original_chars'] == len(text)
        assert item['content'] and text.startswith(item['content'])
        result = PendingToolResult(packet)
        result.validate(recall_packet)
        delivered = result.serialize(time.perf_counter() - 30)
        assert json.loads(delivered.content[0].text)['duration_ms'] >= 30_000
        assert len(delivered.model_dump_json(by_alias=True, exclude_none=True).encode()) <= RESPONSE_BUDGET_BYTES
    assert bundle == before


def test_a_maximal_next_line_comes_out_of_the_evidence_never_past_the_bound():
    from daecore.server.recall_handoff import recall_next

    atoms = with_recording_dates([dict(chunk_id=corp_ref(str(i)), text=f'BEGIN_{i:02d} ' + 'unconfirmed evidence words ' * 300,
                  source_path=f'fixture/file {i:02d}.md', section_path='Evidence', selection_confident=False)
             for i in range(20)])
    bundle = compose_context_bundle('query', atoms, selection={'status': 'low_confidence_best_available',
                                                               'depth': 20})
    line = recall_next(' '.join(f'setting_{i:02d}.limit_name' for i in range(40)),
                       workspaces=['alpha-docs', 'beta-notes'], id_prefix=['corp_'])
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0, next_step=line)
    result = PendingToolResult(packet)
    result.validate(recall_packet)
    sdk_result = result.serialize(time.perf_counter())

    assert len(sdk_result.model_dump_json(by_alias=True, exclude_none=True).encode()) <= RESPONSE_BUDGET_BYTES
    body = json.loads(sdk_result.content[0].text)
    assert body['next'] == line and len(line) > 300
    assert body['returned'] == len(body['items']) == 20, 'the line takes room from the excerpts, not the results'


@pytest.mark.parametrize('unit', ['plain_name_', '界', '\\"\n\t'])
def test_names_and_dates_survive_twenty_long_results_and_a_pending_memory(unit):
    from daecore.memory.name_state import NameHistory
    from daecore.memory.name_support import MissingName, MissingWorkspace, names_preview
    from tests._helpers.evidence_ids import mem_ref
    from tests._helpers.memory_revisions import ABSENT_REVISION

    missing = tuple(MissingName(unit * 1500 + str(number), frozenset({'code'}), tuple(
        MissingWorkspace(unit * 500 + str(workspace), NameHistory(
            f'ws-{workspace}', 'absent', 'a' * 64, 1., 2., 3., 90_000., 90_001., 'scan', 'boot',
            moved_to=unit * 500, first_seen_basis='scan', missing_basis='scan'))
        for workspace in range(6))) for number in range(9))
    atoms = with_recording_dates([{
        'memory_id': mem_ref(str(number)), 'text': 'installer ' + unit * 4000,
        'memory_revision': ABSENT_REVISION,
        'selection_confident': True,
        'support': {'status': 'unavailable', 'names': names_preview(missing, mem_ref(str(number)))},
    } for number in range(21)])
    bundle = compose_context_bundle('installer', atoms[:20], memory_context={'pending': atoms[20:]},
                                    selection={'status': 'confident', 'depth': 20})
    packet = recall_packet(response=SimpleNamespace(notices=[]), bundle=bundle, duration_ms=0)
    result = PendingToolResult(packet)
    result.validate(recall_packet)
    reply = result.serialize(time.perf_counter())
    assert len(json.dumps(reply.model_dump(by_alias=True, exclude_none=True), ensure_ascii=False,
                          separators=(',', ':')).encode()) <= RESPONSE_BUDGET_BYTES
    body = json.loads(reply.content[0].text)
    assert [item['id'] for item in body['items']] == [shown(atom['memory_id']) for atom in atoms[:20]]
    assert [item['rank'] for item in body['items']] == list(range(1, 21))
    assert len(body['pending']) == 1
    for item in body['items'] + body['pending']:
        assert item['recorded_at'] and item['time_basis']
        support = item['support']['names']
        assert support['status'] == 'gone' and support['total'] == 9
        assert 1 <= len(support['items']) <= 5
        assert all(name['workspaces'][0]['missing_since'] and name['workspaces_total'] == 6
                   for name in support['items'])
