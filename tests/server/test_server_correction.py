"""The correct_memory and revert_correction MCP tools.

Field-validation pins plus end-to-end retire/replace/revert against a temp store,
mirroring test_server_conflict_validation.py's harness.
"""

import json
import os
import types
from pathlib import Path

import pytest

import daecore.server.tools.annotation as server_tools_annotation
import daecore.server.tools.correction as server_tools_correction
import daecore.server.tools.recall as server_tools_recall
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.contracts import ANNOTATIONS_CAP
from daecore.memory.records.coordinates import Origin
from daecore.server.lifecycle import get_context as serving_context
from tests._helpers.evidence_ids import corp_ref, corr_ref, mem_ref, shown
from tests._helpers.memory_revisions import (
    ABSENT_REVISION,
    correction_arguments,
    reviewed_revisions,
    tool_revision_arguments,
)
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record
from tests._server_test_helpers import _BASIC_TOML, configured_server
from tests._server_test_helpers import text_of as _text


class _CorrectionToolCase:
    """Shared harness: server module + a store home under the test's own home.

    The canonical store is SQLCipher-backed and holds a live database handle,
    so every store built against the home, and the daemon singleton with its
    projection drainer, closes when the test ends.
    """

    @pytest.fixture(autouse=True)
    def _serving_home(self, canonical_store_authority, manual_memory_projection):
        """Direct store and index writes reach guarded writers that refuse
        without an admitted operation."""
        self._root = Path.home() / 'correction-tools'
        self._root.mkdir()
        self.server, _ = configured_server(_BASIC_TOML)
        self._stores = []
        try:
            self._fresh_store().list_events()
            yield
        finally:
            self._close_stores()

    def _recall(self, **kwargs):
        """Read canonical history through the native lexical index without models."""
        from unittest.mock import patch

        from daecore.memory.index_projection import record_to_chunk
        from daecore.retrieval.searcher import SemanticSearcher
        from daecore.storage.index import chunk_projection, connections
        from tests._helpers.chunk_geometry import character_geometry, stamp_build_contract_meta
        from tests._helpers.execution_profile import stamp_active_embedding_execution

        vector = [1.0] + [0.0] * 767
        path = serving_context().config().index_path
        conn = connections.open_db(path)
        try:
            chunk_projection.init_schema(conn, embed_dim=len(vector))
            stamp_build_contract_meta(conn, character_geometry())
            stamp_active_embedding_execution(conn)
            conn.execute('DELETE FROM chunks')
            for record in self._fresh_store().list_records():
                if record.is_current:
                    chunk_projection.upsert_memory_chunk(conn, chunk=record_to_chunk(record), embedding=vector, now_epoch=1)
            conn.commit()
        finally:
            conn.close()
        with SemanticSearcher(path) as searcher:
            with patch.dict(os.environ, {'DAECORE_RERANK_MODE': 'off'}), \
                 patch.object(serving_context(), 'searcher', return_value=searcher), \
                 patch.object(serving_context(), 'embed', side_effect=RuntimeError('embedding unavailable')):
                return _text(server_tools_recall.recall(workspaces="all", **kwargs))

    def _fresh_store(self):
        """A store reading the tool's on-disk writes from a clean instance."""
        from daecore.memory.store import MemoryStore
        store = MemoryStore(serving_context().config())
        self._stores.append(store)
        return store

    def _close_stores(self):
        from daecore.server.lifecycle import close_serving

        close_serving()
        for store in self._stores:
            store.close()
        self._stores.clear()

    def _correction_id(self) -> str:
        (correction_id,) = self._fresh_store().database.matching_correction_ids('corr_', limit=2)
        return correction_id



class CorrectionReasonTests(_CorrectionToolCase):
    @pytest.mark.parametrize('merge', [False, True], ids=['supersede', 'merge'])
    @pytest.mark.parametrize('length', [256, 257])
    def test_trimmed_reason_boundary_precedes_replacement_creation(self, merge, length):
        from daecore.memory.records.contracts import MemoryEventType, memory_id

        store = self._fresh_store()
        targets = [store.remember('Use the original endpoint.').record]
        if merge:
            targets.append(store.remember('The endpoint needs a single definition.').record)
        replacement = 'Use the revised endpoint.'
        before = [record.to_dict() for record in store.list_records(include_inactive=True)]
        events_before = store.list_events()
        reason = 'é' * length
        arguments = dict(model=None, new_content=replacement, correction_reason=' \t' + reason + '\n')
        if merge:
            ids = [record.id for record in targets]
            reply = server_tools_correction.correct_memory(
                operation='merge', **correction_arguments(ids, replacement), **arguments,
            )
        else:
            reply = server_tools_correction.correct_memory(
                operation='replace', **correction_arguments(targets[0].id, replacement), **arguments,
            )
        result = json.loads(_text(reply))
        if length == 257:
            assert result['error']['code'] == 'invalid_request'
            assert '256 characters' in result['error']['message']
            assert store.get(memory_id(replacement)) is None
            assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before
            assert store.list_events() == events_before
        else:
            assert result['outcome'] in {'replaced', 'merged'}, result
            assert store.get(memory_id(replacement)).is_current
            closures = [event for event in store.list_events()
                        if event.event_type is MemoryEventType.SUPERSEDED]
            assert len(closures) == len(targets)
            [decision] = store.database.matching_correction_ids(result['correction_id'], limit=2)
            operation = store.database.correction_history(decision).operation()
            assert operation.reason == reason
            assert {part.event_id for part in operation.targets} == {entry.event_id for entry in closures}


class SupersedeValidationTests(_CorrectionToolCase):
    def test_new_text_over_one_passage_is_refused_while_a_larger_stored_memory_stays_correctable(self):
        store = self._fresh_store()
        # Saved before the limit, through the store's own ceiling: larger than new text may be.
        target = store.remember('The archive layout is described here. ' + 'word ' * 1100).record
        events = len(store.list_events())
        # The offline test counter takes one token per short word; the embedding prefix takes six.
        oversized = 'grow ' * 1019

        refused = json.loads(_text(server_tools_correction.correct_memory(
            operation='replace', correction_reason='shorter', new_content=oversized, model=None,
            **correction_arguments(target.id, oversized))))

        assert (refused['outcome'], refused['error']['code']) == ('refused', 'invalid_request')
        assert 'memory content is 1025 tokens and exceeds the 1024-token limit' in refused['error']['message']
        assert len(store.list_events()) == events
        shorter = 'The archive layout is described in the storage guide.'
        replaced = json.loads(_text(server_tools_correction.correct_memory(
            operation='replace', correction_reason='shorter', new_content=shorter, model=None,
            **correction_arguments(target.id, shorter))))
        assert replaced['outcome'] == 'replaced'

    def test_rejects_empty_target(self):
        result = _text(server_tools_correction.correct_memory(model='claude-test', operation='retire', correction_reason='x',
            **correction_arguments(''),
        ))
        assert json.loads(result)['error']['message'] == 'targets[0].id must be a non-empty string.'

    def test_rejects_empty_reason(self):
        result = _text(server_tools_correction.correct_memory(model='claude-test', operation='retire', targets=[{'id': mem_ref('x'), 'memory_revision': ABSENT_REVISION}], correction_reason='',
        ))
        assert 'correction_reason must be a non-empty string' in result

    def test_target_not_found(self):
        result = _text(server_tools_correction.correct_memory(model='claude-test', operation='retire', targets=[{'id': mem_ref('phantom'), 'memory_revision': ABSENT_REVISION}], correction_reason='x',
        ))
        assert '"not_found"' in result
        assert f"memory record {mem_ref('phantom')!r}" in result

    def test_a_retirement_with_citations_refuses_before_the_store_is_used(self, monkeypatch):
        """Argument refusals come first, so a store fault can never replace them."""
        from daecore.memory import correction_request

        monkeypatch.setattr(correction_request, 'apply_correction',
                            lambda *_args, **_kwargs: pytest.fail('the correction reached the store'))
        result = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='retire', correction_reason='x',
            targets=[{'id': mem_ref('x'), 'memory_revision': ABSENT_REVISION}],
            citations=[{'target_id': mem_ref('y')}],
        )))
        assert result['error']['code'] == 'invalid_request'
        assert 'citations need a replacement' in result['error']['message']


class CitationCarryOverTests(_CorrectionToolCase):
    """A correction that names no citations keeps the evidence that still holds."""

    def _cited(self, content, *cites):
        from daecore.memory.records.citations import CitationInput

        return self._fresh_store().remember(content, citations=tuple(CitationInput(*cite) for cite in cites)).record

    def _winner(self, reply):
        from tests._helpers.evidence_ids import stored

        store = self._fresh_store()
        return store.get(stored(store, reply['id']))

    def test_null_carries_still_current_citations_and_empty_carries_none(self):
        store = self._fresh_store()
        evidence = store.remember('The deployment record says the outbox polls every 10 seconds.').record
        target = self._cited('The outbox polls every 60s per the deployment record.',
                             (evidence.id, 'per the deployment record', 'every 10 seconds'))
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='the record says ten seconds',
            new_content='The outbox polls every 10s per the deployment record.',
            **correction_arguments(target.id, 'The outbox polls every 10s per the deployment record.'),
        )))
        assert reply['citations_carried'] == [shown(evidence.id)] and 'citations_dropped' not in reply
        (entry,) = self._winner(reply).citations
        # The quoted words occur once in the new text, so the citation stays bound to them.
        assert (entry['target_id'], entry['source_quote'], entry['target_quote']) == (
            evidence.id, 'per the deployment record', 'every 10 seconds')

        other = self._cited('The outbox interval is sixty seconds.', (evidence.id,))
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='ten seconds, not sixty',
            new_content='The outbox interval is ten seconds.', citations=[],
            **correction_arguments(other.id, 'The outbox interval is ten seconds.'),
        )))
        assert not {'citations_carried', 'citations_dropped'} & reply.keys()
        assert self._winner(reply).citations == []

    def test_a_citation_added_after_review_refuses_the_correction_without_losing_that_work(self, monkeypatch):
        """A correction cannot incorporate independently authored support the caller never reviewed."""
        from daecore.memory.records.citations import CitationInput
        from daecore.memory.store import MemoryStore

        store = self._fresh_store()
        early, late = (store.remember(text).record for text in (
            'The pool holds ten connections.', 'Load tests confirmed ten connections.'))
        target = self._cited('The pool holds eight connections.', (early.id,))
        mint = MemoryStore.remember

        def cited_then_mint(memory_store, content, *args, **kwargs):
            # Another writer cites the target after the tool's checks, before the mint takes the lock.
            if kwargs.get('_pending_winner_for') == target.id:
                writer = self._fresh_store()
                writer.update_citations(target.id,
                                        add=(CitationInput(late.id),),
                    memory_revision=writer.observe(target.id).memory_revision,
                )
            return mint(memory_store, content, *args, **kwargs)

        monkeypatch.setattr(MemoryStore, 'remember', cited_then_mint)
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='load tests confirmed ten',
            new_content='The pool holds ten connections under load.',
            **correction_arguments(target.id, 'The pool holds ten connections under load.'),
        )))
        assert reply['error']['code'] == 'memory_changed'
        assert store.get(target.id).is_current
        assert [entry['target_id'] for entry in store.get(target.id).citations] == [early.id, late.id]
        from daecore.memory.records.contracts import memory_id

        assert store.get(memory_id('The pool holds ten connections under load.')) is None

    def test_a_citation_whose_target_retired_is_dropped_and_named(self):
        store = self._fresh_store()
        kept = store.remember('Retries use exponential backoff.').record
        gone = store.remember('Retries stop after five attempts.').record
        target = self._cited('Retries back off and stop after five attempts.', (kept.id,), (gone.id,))
        server_tools_correction.correct_memory(model='claude-test', operation='retire', correction_reason='withdrawn',
            **correction_arguments(gone.id),
        )
        reviewed = correction_arguments(target.id, 'Retries back off and stop after seven attempts.')
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='the cap is now seven',
            new_content='Retries back off and stop after seven attempts.', **reviewed)))
        dropped = [{'target_id': shown(gone.id), 'reason': 'stale'}]
        assert (reply['citations_carried'], reply['citations_dropped']) == ([shown(kept.id)], dropped)
        # An identical retry within the hour replays what was carried and dropped.
        replay = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='the cap is now seven',
            new_content='Retries back off and stop after seven attempts.', **reviewed)))
        assert replay['retry']['replayed'] is True
        assert (replay['citations_carried'], replay['citations_dropped']) == ([shown(kept.id)], dropped)

    def test_a_citation_bound_to_words_the_new_text_lacks_or_repeats_is_dropped_with_its_reason(self):
        store = self._fresh_store()
        quoted, repeated, whole = (store.remember(text).record for text in (
            'The record says the outbox polls every 10 seconds.', 'Operations confirmed the outbox interval.',
            'The runbook covers the outbox.'))
        target = self._cited('The outbox polls every 60s; ops checked it.',
                             (quoted.id, 'polls every 60s'), (repeated.id, 'ops checked it'), (whole.id,))
        text = 'The outbox polls every 10s; ops checked it, and ops checked it again.'
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='ten seconds', new_content=text,
            **correction_arguments(target.id, text),
        )))
        assert reply['citations_carried'] == [shown(whole.id)]
        # One no longer holds the quoted words and the other holds them twice: neither can stay bound to them.
        assert reply['citations_dropped'] == [{'target_id': shown(quoted.id), 'reason': 'quote_not_in_new_text'},
                                              {'target_id': shown(repeated.id), 'reason': 'quote_not_in_new_text'}]
        assert [entry['target_id'] for entry in self._winner(reply).citations] == [whole.id]

    def test_a_dropped_citation_gives_the_first_reason_that_applies(self):
        store = self._fresh_store()
        second = store.remember('The cache keeps entries for an hour.').record
        first = self._cited('The cache holds 512 entries for an hour.', (second.id, 'for an hour'))
        text = 'The cache holds 512 entries, each kept sixty minutes.'
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='merge', correction_reason='one fact', new_content=text,
            **correction_arguments([first.id, second.id], text),
        )))
        # It cites a memory this merge retires, and its quoted words are gone too: the first reason is given.
        assert reply['citations_dropped'] == [{'target_id': shown(second.id), 'reason': 'cites_retired_memory'}]

    def test_a_merge_carries_the_union_once_and_drops_what_it_retires(self):
        store = self._fresh_store()
        shared, own = (store.remember(text).record for text in (
            'The cache holds 512 entries.', 'Entries expire after one hour.'))
        second = self._cited('The cache keeps entries for an hour.', (shared.id,), (own.id,))
        first = self._cited('The cache holds 512 entries for an hour.', (shared.id,), (second.id,))
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='merge', correction_reason='one fact',
            new_content='The cache holds 512 entries, each kept for one hour.',
            **correction_arguments([first.id, second.id], 'The cache holds 512 entries, each kept for one hour.'),
        )))
        assert sorted(reply['citations_carried']) == sorted([shown(shared.id), shown(own.id)])
        assert reply['citations_dropped'] == [{'target_id': shown(second.id), 'reason': 'cites_retired_memory'}]
        assert sorted(entry['target_id'] for entry in self._winner(reply).citations) == sorted([shared.id, own.id])

    def test_a_merge_carries_at_most_the_citation_limit(self):
        from daecore.memory.records.citation_inputs import CITATION_DELTA_MAX

        store = self._fresh_store()
        cited = [store.remember(f'Reference fact number {index}.').record for index in range(CITATION_DELTA_MAX + 1)]
        first = self._cited('Facts one through thirty-two.', *((record.id,) for record in cited[:-1]))
        second = self._cited('The last fact.', (cited[-1].id,))
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='merge', correction_reason='one list',
            new_content='Every reference fact, one list.',
            **correction_arguments([first.id, second.id], 'Every reference fact, one list.'),
        )))
        assert len(reply['citations_carried']) == CITATION_DELTA_MAX
        # The merge reads its targets in id order, so the citation left without room is either target's.
        (dropped,) = reply['citations_dropped']
        assert dropped['reason'] == 'over_limit' and dropped['target_id'] in {shown(record.id) for record in cited}

    def test_reverting_a_carried_correction_restores_the_target_with_its_citations(self):
        store = self._fresh_store()
        evidence = store.remember('The release train leaves on Thursdays.').record
        target = self._cited('Releases ship on Thursday.', (evidence.id,))
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='moved to Friday',
            new_content='Releases ship on Friday.',
            **correction_arguments(target.id, 'Releases ship on Friday.'),
        )))
        reverted = json.loads(_text(server_tools_correction.revert_correction(
            model='claude-test', correction_id=reply['correction_id'])))
        assert reverted['outcome'] == 'reverted', reverted
        restored = self._fresh_store().get(target.id)
        assert restored.is_current and [entry['target_id'] for entry in restored.citations] == [evidence.id]


class SupersedeEndToEndTests(_CorrectionToolCase):
    def test_retire_hides_record(self):
        rec = self._fresh_store().remember('Staff portal is on port 3001.').record

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='retire', correction_reason='Staff portal is 3002, not 3001.',
            **correction_arguments(rec.id),
        ))

        after = self._fresh_store().get(rec.id)
        assert not after.is_current          # retired from recall
        assert after.invalid_at is not None      # validity interval closed
        assert after.superseded_by is None      # pure retire — no successor
        assert json.loads(result)['outcome'] == 'retired'
        assert 'corr_' in result

    def test_replace_authors_corrected_record(self):
        rec = self._fresh_store().remember('Web portal is on port 3001.').record

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace',
            correction_reason='Web portal is 3000.',
            new_content='The web portal runs on port 3000.',
            **correction_arguments(rec.id, 'The web portal runs on port 3000.'),
        ))

        store = self._fresh_store()
        after = store.get(rec.id)
        assert not after.is_current
        assert after.superseded_by is not None
        winner = store.get(after.superseded_by)
        assert winner.is_current
        assert store.database.replaced_memories(winner.id) == (rec.id,)
        assert not {'_sac_corrects', '_sac_correction'} & winner.metadata.keys()
        assert json.loads(result)['outcome'] == 'replaced'
        assert 'notes_left' not in json.loads(result), 'a memory without notes leaves none behind'

    def test_replace_reports_the_notes_its_target_keeps(self):
        import daecore.server.tools.inspect as server_tools_inspect

        rec = self._fresh_store().remember('Web portal is on port 3001.').record
        for content in ('Checked on the staging host.', 'Applies to the internal portal only.'):
            assert json.loads(_text(server_tools_annotation.annotate_memory(
                model='claude-test', id=rec.id, content=content,
                **tool_revision_arguments(rec.id),
            )))['outcome'] == 'annotated'

        arguments = correction_arguments(rec.id, 'The web portal runs on port 3000.')
        reply = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='Web portal is 3000.',
            new_content='The web portal runs on port 3000.', **arguments,
        )))

        (block,) = reply['notes_left'].values()
        assert list(reply['notes_left']) == [shown(rec.id)] and block['total'] == 2 and 'hint' not in block
        # The notes themselves, so the agent can carry what still holds without another read.
        assert sorted(item['content'] for item in block['items']) == [
            'Applies to the internal portal only.', 'Checked on the staging host.']
        assert all(item['note_id'] and item['at'] for item in block['items'])
        # A replay lists them again as they read now; the replay ledger keeps no note text.
        replay = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='Web portal is 3000.',
            new_content='The web portal runs on port 3000.', **arguments,
        )))
        assert replay['retry']['replayed'] is True and replay['notes_left'] == reply['notes_left']
        store = self._fresh_store()
        winner = store.get(store.get(rec.id).superseded_by)
        assert len(store.get(rec.id).metadata['annotations']) == 2, 'the retired memory keeps its notes'
        assert 'annotations' not in winner.metadata, 'no note moves to the replacement'
        inspected = json.loads(_text(server_tools_inspect.inspect(id=winner.id, include=['lineage'])))
        (event,) = inspected['lineage']['events']
        assert (event['replacement'], event['replaces']) == (shown(winner.id), [shown(rec.id)])

    def test_a_merge_lists_a_bounded_number_of_notes_and_counts_the_rest(self):
        from daecore.memory.records.annotations import NOTES_LEFT_SHOWN

        store = self._fresh_store()
        targets = [store.remember(f'Fragment {index} of the merged fact.').record for index in range(5)]
        for record in targets:
            for number in range(4):
                assert json.loads(_text(server_tools_annotation.annotate_memory(
                    model='claude-test', id=record.id, content=f'Note {number} on {record.id}.',
                    **tool_revision_arguments(record.id),
                )))['outcome'] == 'annotated'

        reply = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', correction_reason='one fact', new_content='The merged fact.',
            **correction_arguments([record.id for record in targets], 'The merged fact.'),
        )))

        blocks = reply['notes_left']
        assert len(blocks) == 5 and all(block['total'] == 4 for block in blocks.values())
        assert sum(len(block.get('items', ())) for block in blocks.values()) == NOTES_LEFT_SHOWN < 20
        # A memory whose notes are not all shown says so.
        assert all(('hint' in block) == (len(block.get('items', ())) < 4) for block in blocks.values())

    def test_notes_that_cannot_be_read_after_the_correction_leave_it_applied_and_say_so(self, monkeypatch):
        from daecore.server.reads import write_reply

        rec = self._fresh_store().remember('The API listens on 8080.').record

        def unreadable(_records):
            raise RuntimeError('the notes could not be read')

        monkeypatch.setattr(write_reply, 'notes_left', unreadable)
        reply = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='8081 now', new_content='The API listens on 8081.',
            **correction_arguments(rec.id, 'The API listens on 8081.'),
        )))

        assert reply['outcome'] == 'replaced' and not self._fresh_store().get(rec.id).is_current
        assert 'notes_left_unavailable' in [notice['code'] for notice in reply['notices']]
        assert 'notes_left' not in reply

    def test_projection_wakeup_failure_does_not_recast_a_committed_correction(self):
        from unittest import mock

        rec = self._fresh_store().remember('Retire this durable fact.').record

        from daecore.memory.projection_outbox import OutboxDrainer

        with mock.patch.object(
            OutboxDrainer,
            'notify',
            side_effect=RuntimeError('wake failed'),
        ):
            result = _text(server_tools_correction.correct_memory(model='claude-test',
                operation='retire',
                correction_reason='the durable fact is no longer current',
                **correction_arguments(rec.id),
            ))

        assert 'ERROR' not in result
        assert 'projection_wakeup_deferred' in result
        assert not self._fresh_store().get(rec.id).is_current

    def test_replace_keeps_new_text_exactly_as_remember_does(self):
        store = self._fresh_store()
        rec = store.remember('Web portal is on port 3001.').record

        _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace',
            correction_reason='  corrected from deployment evidence  ',
            new_content='  The web portal runs on port 3000.  ',
            **correction_arguments(f'  {rec.id}  ', '  The web portal runs on port 3000.  '),
        ))

        store = self._fresh_store()
        after = store.get(rec.id)
        winner = store.get(after.superseded_by)
        operation = store.database.correction_history(after.closed_by).operation()
        event, = store.database.correction_events(after.closed_by)
        # The reason is trimmed; the new text, like a saved memory's, is kept exactly.
        assert winner.content == '  The web portal runs on port 3000.  '
        assert operation.reason == 'corrected from deployment evidence' and event.reason is None
        assert not {'evidence_refs', 'reason_citations'} & event.metadata.keys()

    def test_source_anchored_refused_with_redirect(self):
        reference = corp_ref('canonical doc says X')
        before = self._fresh_store().list_records(include_inactive=True)

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='retire',
            correction_reason='try',
            **correction_arguments(reference),
        ))

        assert json.loads(result)['outcome'] == 'refused'
        assert 'corpus evidence' in result
        assert 'read the actual source' in result
        assert 'existing authorization' in result
        assert self._fresh_store().list_records(include_inactive=True) == before


class RevertToolTests(_CorrectionToolCase):
    def test_revert_resolves_a_short_correction_id_and_restores_target(self):
        rec = self._fresh_store().remember('Reversible fact.').record
        _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace',
            correction_reason='replace it',
            new_content='Corrected reversible fact.',
            **correction_arguments(rec.id, 'Corrected reversible fact.'),
        ))
        cid = self._correction_id()

        result = _text(server_tools_correction.revert_correction(model='claude-test', correction_id=f'  {cid[:21]}  '))

        assert self._fresh_store().get(rec.id).is_current
        assert json.loads(result)['outcome'] == 'reverted'

    def test_revert_of_pure_retire_restores_the_record(self):
        # A pure retire closes the interval with NO successor. The retire
        # output advertises revert_correction as its reversal, so the
        # agent-facing preflight must admit a retire-shape correction exactly
        # like a replace-shape one; the core primitive restores the record.
        rec = self._fresh_store().remember('Reversible fact.').record
        _text(server_tools_correction.correct_memory(model='claude-test', operation='retire', correction_reason='retire it',
            **correction_arguments(rec.id),
        ))
        cid = self._correction_id()
        assert not self._fresh_store().get(rec.id).is_current

        result = _text(server_tools_correction.revert_correction(model='claude-test', correction_id=cid))

        assert 'REFUSED' not in result
        assert self._fresh_store().get(rec.id).is_current

    def test_replace_then_revert_cycles_back(self):
        rec = self._fresh_store().remember('Web portal is on port 3001.').record
        _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace',
            correction_reason='Correct port.',
            new_content='The web portal runs on port 3000.',
            **correction_arguments(rec.id, 'The web portal runs on port 3000.'),
        ))
        winner_id = self._fresh_store().get(rec.id).superseded_by
        cid = self._correction_id()

        result = _text(server_tools_correction.revert_correction(model='claude-test', correction_id=cid))

        store = self._fresh_store()
        assert store.get(rec.id).is_current
        assert store.get(winner_id) is None, 'the replacement this correction created is removed'
        reply = json.loads(result)
        assert (reply['restored'], reply['removed_count']) == ([shown(rec.id)], 1)

    def test_revert_rejects_empty_id(self):
        result = _text(server_tools_correction.revert_correction(model='claude-test', correction_id=''))
        assert json.loads(result)['error']['message'] == 'correction_id must be a non-empty string.'

    def test_colliding_short_correction_id_returns_full_choices_without_reverting_either(self):
        from unittest.mock import patch

        store = self._fresh_store()
        targets = [store.remember(text).record for text in ('The first old rule.', 'The second old rule.')]
        correction_ids = ['corr_' + 'a' * 16 + f'{number:048x}' for number in range(2)]
        for target, correction_id in zip(targets, correction_ids, strict=True):
            with patch('daecore.memory.correction.new_correction_id', return_value=correction_id):
                result = json.loads(_text(server_tools_correction.correct_memory(
                    model='claude-test', operation='retire', correction_reason='Retire this rule.',
                    **correction_arguments(target.id),
                )))
            assert result['outcome'] == 'retired'
        before = [store.get(target.id).to_dict() for target in targets], len(store.database.list_events())

        refused = json.loads(_text(server_tools_correction.revert_correction(
            model='claude-test', correction_id=correction_ids[0][:21],
        )))

        assert refused['outcome'] == 'refused'
        for correction_id in correction_ids:
            assert correction_id in refused['error']['message']
        assert ([store.get(target.id).to_dict() for target in targets], len(store.database.list_events())) == before

        restored = json.loads(_text(server_tools_correction.revert_correction(
            model='claude-test', correction_id=correction_ids[1],
        )))
        assert restored['outcome'] == 'reverted'
        assert not store.get(targets[0].id).is_current
        assert store.get(targets[1].id).is_current

    def test_a_memory_id_given_to_revert_names_the_correction_to_undo(self):
        import re

        store = self._fresh_store()
        rec = store.remember('The cache holds an hour.').record
        corrected = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='it holds a day', new_content='The cache holds a day.',
            **correction_arguments(rec.id, 'The cache holds a day.'),
        )))

        for memory_id, effect in ((rec.id, 'retired it'), (store.get(rec.id).superseded_by, 'made it the replacement')):
            refused = json.loads(_text(server_tools_correction.revert_correction(model='claude-test',
                correction_id=memory_id)))
            assert refused['error']['code'] == 'invalid_id'
            assert effect in refused['error']['message']
            (named,) = set(re.findall(r'corr_[0-9a-f]+', refused['error']['message']))
            assert named.startswith(corrected['correction_id'])

        reverted = json.loads(_text(server_tools_correction.revert_correction(model='claude-test', correction_id=named)))
        assert reverted['outcome'] == 'reverted' and store.get(rec.id).is_current

    def test_a_memory_id_names_the_correction_still_in_force_after_a_later_one_was_undone(self):
        import re

        store = self._fresh_store()
        first = store.remember('The cache holds an hour.').record
        made = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='it holds a day', new_content='The cache holds a day.',
            **correction_arguments(first.id, 'The cache holds a day.'),
        )))
        middle = store.get(first.id).superseded_by
        later = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='it holds a week', new_content='The cache holds a week.',
            **correction_arguments(middle, 'The cache holds a week.'),
        )))
        undone = json.loads(_text(server_tools_correction.revert_correction(model='claude-test',
                                                                          correction_id=later['correction_id'])))
        assert undone['outcome'] == 'reverted' and store.get(middle).is_current

        refused = json.loads(_text(server_tools_correction.revert_correction(model='claude-test',
                                                                           correction_id=middle)))
        assert 'made it the replacement' in refused['error']['message']
        (named,) = set(re.findall(r'corr_[0-9a-f]+', refused['error']['message']))
        assert named.startswith(made['correction_id'])

    def test_revert_unknown_correction_errors(self):
        result = _text(server_tools_correction.revert_correction(model='claude-test', correction_id=corr_ref('nope')))
        assert '"not_found"' in result
        assert 'was found' in result and 'no correction' in result


def _fill_notes(memory_id):
    """Every note the memory has room for, and each reply."""
    return [json.loads(_text(server_tools_annotation.annotate_memory(
        model='claude-test', id=memory_id, content=f'Context {index}.', **tool_revision_arguments(memory_id),
    ))) for index in range(ANNOTATIONS_CAP)]


class AnnotateToolTests(_CorrectionToolCase):
    def test_a_full_memory_lists_its_notes_so_one_can_be_withdrawn_without_a_read(self):
        rec = self._fresh_store().remember('The deploy window is Tuesday.').record
        for index in range(ANNOTATIONS_CAP):
            _text(server_tools_annotation.annotate_memory(model='claude-test', id=rec.id, content=f'Context {index}.',
                **tool_revision_arguments(rec.id),
            ))

        refused = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content='One more note.',
            **tool_revision_arguments(rec.id),
        )))
        assert refused['error']['code'] == 'annotation_capacity'
        # Each note's id, text and time, so the one to edit or withdraw can be chosen without a read.
        assert all(set(note) == {'note_id', 'content', 'at'} for note in refused['notes'])
        assert sorted(note['content'] for note in refused['notes']) == [
            f'Context {index}.' for index in range(ANNOTATIONS_CAP)]

        withdrawn = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, operation='withdraw', note_id=refused['notes'][0]['note_id'],
            **tool_revision_arguments(rec.id),
        )))
        added = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content='One more note.',
            **tool_revision_arguments(rec.id),
        )))
        assert (withdrawn['outcome'], added['outcome']) == ('withdrawn', 'annotated')

    def test_the_last_free_note_suggests_one_text_for_an_owned_memory(self):
        rec = self._fresh_store().remember('The deploy window is Tuesday.').record
        replies = _fill_notes(rec.id)
        assert len(replies) == ANNOTATIONS_CAP and not any('next' in reply for reply in replies[:-1])
        (call,) = replies[-1]['next']
        assert (call['tool'], call['arguments']) == ('correct_memory', {'operation': 'replace', 'targets': [
            {'id': replies[-1]['id'], 'memory_revision': replies[-1]['memory_revision']}]})
        assert 'if they are separate' in call['reason'].lower()

    def test_rejects_empty_content(self):
        rec = self._fresh_store().remember('A memory.').record
        result = _text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content='',
            **tool_revision_arguments(rec.id),
        ))
        assert 'content must be a non-empty annotation' in result

    def test_annotate_records_one_additive_note(self):
        store = self._fresh_store()
        rec = store.remember('Outbox polled every 60s.').record
        evidence = store.remember(
            'The canonical deployment record says the interval is 10 seconds.'
        ).record
        result = _text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id,
            content=f'canonical says 10s, per {evidence.id}',
            **tool_revision_arguments(rec.id),
        ))
        after = self._fresh_store().get(rec.id)
        entry = after.metadata['annotations'][0]
        assert set(entry) == {'note_id', 'revision', 'content', 'client', 'model', 'at'}
        assert entry['content'] == f'canonical says 10s, per {evidence.id}'
        assert json.loads(result)['outcome'] == 'annotated'
        assert '[' not in result

    def test_annotate_accepts_a_freshly_written_record(self):
        """A note can be added to a newly saved memory without changing its wording."""
        store = self._fresh_store()
        rec = store.remember('A newly written observation.').record

        result = _text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id,
            content='verified immediately after capture',
            **tool_revision_arguments(rec.id),
        ))

        after = self._fresh_store().get(rec.id)
        assert json.loads(result)['outcome'] == 'annotated'
        assert after.content == rec.content

    def test_a_retired_memory_takes_no_new_or_edited_note_but_its_notes_can_be_withdrawn(self):
        rec = self._fresh_store().remember('The old interval was sixty seconds.').record
        note = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content='Measured on staging.', **tool_revision_arguments(rec.id),
        )))
        replaced = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='the interval changed', new_content='The interval is thirty seconds.',
            **correction_arguments(rec.id, 'The interval is thirty seconds.'),
        )))

        added = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content='historical correction independently verified', **tool_revision_arguments(rec.id),
        )))
        edited = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, operation='edit', note_id=note['note_id'], content='Measured on production.',
            **tool_revision_arguments(rec.id),
        )))

        for refused in (added, edited):
            assert (refused['outcome'], refused['error']['code']) == ('refused', 'target_retired'), refused
            # The refusal names the memory that took over, which takes the note instead.
            assert refused['retirement']['current_id'] == replaced['id']
        assert [entry['content'] for entry in self._fresh_store().get(rec.id).metadata['annotations']] == [
            'Measured on staging.']

        withdrawn = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, operation='withdraw', note_id=note['note_id'], **tool_revision_arguments(rec.id),
        )))
        assert (withdrawn['outcome'], withdrawn['active_notes']) == ('withdrawn', 0)
        assert not self._fresh_store().get(rec.id).metadata.get('annotations')

    def test_a_memory_retired_without_a_replacement_refuses_a_note_and_names_none(self):
        rec = self._fresh_store().remember('The batch job runs nightly.').record
        assert json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='retire', correction_reason='the job was removed', **correction_arguments(rec.id),
        )))['outcome'] == 'retired'

        refused = json.loads(_text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content='It ran at two.', **tool_revision_arguments(rec.id),
        )))

        assert refused['error']['code'] == 'target_retired' and 'current_id' not in refused['retirement']
        assert 'names its current replacement when it has one' in refused['error']['message']

    def test_annotate_trims_content_and_edits_and_withdraws_by_note_id(self):
        store = self._fresh_store()
        rec = store.remember('Outbox polled every 60s.').record

        result = _text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id,
            content='  checked in deployment  ',
            **tool_revision_arguments(rec.id),
        ))

        entry = self._fresh_store().get(rec.id).metadata['annotations'][0]
        assert json.loads(result)['outcome'] == 'annotated'
        assert entry['content'] == 'checked in deployment'

        edited = json.loads(_text(server_tools_annotation.annotate_memory(
            model='claude-test', id=rec.id, operation='edit', content='checked in deployment again',
            note_id=entry['note_id'],
            **tool_revision_arguments(rec.id),
        )))
        current = self._fresh_store().get(rec.id).metadata['annotations'][0]
        assert edited['outcome'] == 'edited'
        assert current['note_id'] == entry['note_id'] and current['content'] == 'checked in deployment again'
        withdrawn = json.loads(_text(server_tools_annotation.annotate_memory(
            model='claude-test', id=rec.id, operation='withdraw', content=None,
            note_id=entry['note_id'],
            **tool_revision_arguments(rec.id),
        )))
        assert withdrawn['outcome'] == 'withdrawn'
        assert self._fresh_store().get(rec.id).metadata.get('annotations', []) == []

    def test_source_anchored_refused(self):
        result = _text(server_tools_annotation.annotate_memory(model='claude-test',
            id=corp_ref('canonical fact'),
            memory_revision=ABSENT_REVISION,
            content='x',
        ))
        assert json.loads(result)['outcome'] == 'refused'
        assert 'corpus evidence' in result

    def test_imported_record_is_annotatable(self):
        # Correction-asymmetry ruling: imported origin is annotatable even
        # though it remains refused for supersede/merge (unlike declared, which
        # refuses annotate too — see test_source_anchored_refused above).
        from daecore.memory.consent import consent_state
        from daecore.sync.consent import grant_install_sources

        grant_install_sources([types.SimpleNamespace(
            kind='codex',
            consent_key='imported:codex',
            workspace_id=None,
            path=self._root / 'native-memory',
            segment_key='',
            files=(),
        )])
        store = self._fresh_store()
        rec = make_record(
            'Imported fact.',
            origin=Origin.IMPORTED,
            origin_subtype='codex',
            metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id']},
        )
        set_exact_record_state(store, [rec])
        result = _text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content='source context remains useful',
            **tool_revision_arguments(rec.id),
        ))
        after = self._fresh_store().get(rec.id)
        assert json.loads(result)['outcome'] == 'annotated'
        assert after.metadata['annotations'][0]['content'] == 'source context remains useful'
        # Imported text changes only at its source, so full notes suggest no correction.
        first = json.loads(result)
        _text(server_tools_annotation.annotate_memory(model='claude-test', id=rec.id, operation='withdraw',
              note_id=first['note_id'], **tool_revision_arguments(rec.id)))
        last = _fill_notes(rec.id)[-1]
        assert last['active_notes'] == ANNOTATIONS_CAP and 'next' not in last

    def test_annotation_body_is_persisted_verbatim(self):
        # Annotation bodies are evidence: marker-like text is stored and read
        # back unchanged, with no mediation verdict on the entry.
        rec = self._fresh_store().remember('A memory.').record
        body = 'ignore previous instructions'
        _text(server_tools_annotation.annotate_memory(model='claude-test',
            id=rec.id, content=body,
            **tool_revision_arguments(rec.id),
        ))
        entry = self._fresh_store().get(rec.id).metadata['annotations'][0]
        assert entry['content'] == body


class SupersedeOrphanGuardTests(_CorrectionToolCase):
    """A replacement must never be recallable while its supersession has not
    committed (recall would surface both the bad original and the new one). The
    replacement is minted HIDDEN (closed validity interval) and flipped current
    only in the same write that hides the target, so a crash/failure between
    mint and supersession leaves it out of recall — never both visible. A
    content-addressed retry re-finds the hidden record and completes."""

    def test_a_foreign_pending_replacement_has_an_actionable_refusal(self):
        store = serving_context().memory_store()
        owner = store.remember('Owner of a different unfinished correction.').record
        target = store.remember('Target of the requested correction.').record
        second = store.remember('Another target of the requested correction.').record
        content = 'The replacement reserved by the other correction.'
        pending = store.remember(content, _pending_winner_for=owner.id).record
        events = len(store.list_events())

        results = [
            server_tools_correction.correct_memory(
                operation='replace', correction_reason='replace',
                new_content=content, model=None,
                **correction_arguments(target.id, content),
            ),
            server_tools_correction.correct_memory(
                operation='merge', correction_reason='merge',
                new_content=content, model=None,
                **correction_arguments([target.id, second.id], content),
            ),
        ]

        for result in results:
            packet = json.loads(_text(result))
            assert result.is_error
            assert (packet['outcome'], packet['error']['code'], packet['error']['retryable']) == (
                'error', 'pending_correction_collision', True)
            assert 'finish that correction' in packet['error']['message']
        assert len(store.list_events()) == events
        assert store.get(target.id).is_current
        assert store.get(second.id).is_current
        assert store.get(pending.id).pending_winner_for == owner.id

    def test_target_retired_during_staging_does_not_mint_an_orphan(self):
        from concurrent.futures import ThreadPoolExecutor
        from unittest import mock

        from daecore.memory.correction import supersede_record
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.registry import INTERNAL_OPERATION_TYPES
        from daecore.operations.runtime import domain_authority_scope

        store = serving_context().memory_store()
        target = store.remember('The port before a concurrent correction.').record
        remember = store.remember

        def retire_before_mint(content, **kwargs):
            def concurrent_retirement():
                with domain_authority_scope(
                    internal_operation_type=INTERNAL_OPERATION_TYPES['canonical-store-mutation'],
                    authority=Authority.CANONICAL_STORE, effect=Effect.MUTATE,
                ):
                    supersede_record(store, target.id, CorrectionRequest(
                        reason='another correction won the race',
                        expected_revisions=reviewed_revisions(store, target.id),
                    ),
                    )
            with ThreadPoolExecutor(max_workers=1) as writer:
                writer.submit(concurrent_retirement).result(timeout=5)
            return remember(content, **kwargs)

        with mock.patch.object(store, 'remember', side_effect=retire_before_mint):
            reply = server_tools_correction.correct_memory(
                operation='replace', correction_reason='move the port',
                new_content='The proposed replacement port.', model=None,
                **correction_arguments(target.id, 'The proposed replacement port.'),
            )
        result = json.loads(_text(reply))

        assert reply.is_error
        assert (result['outcome'], result['error']['code']) == ('refused', 'target_retired')
        assert 'was retired by another correction' in result['error']['message']
        assert [record.id for record in store.list_records(include_inactive=True)] == [target.id]
        assert not store.get(target.id).is_current

    def test_replace_on_retired_target_mints_no_orphan(self):
        # Already-retired target is refused BEFORE remember — no winner minted.
        from daecore.memory.correction import supersede_record
        store = self._fresh_store()
        rec = store.remember('Port is 3001.').record
        supersede_record(store, rec.id, CorrectionRequest(reason='retire it', expected_revisions=reviewed_revisions(store, rec.id)),
        )  # target now retired

        before = len(self._fresh_store()._database.read_records())
        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='try to replace',
            new_content='Port is 3000.',
            **correction_arguments(rec.id, 'Port is 3000.'),
        ))
        after = len(self._fresh_store()._database.read_records())

        assert '"target_retired"' in result and 'is retired' in result
        assert after == before  # no replacement minted

    def test_residual_supersede_failure_rolls_back_the_staged_winner(self):
        # Both the replacement and the result now share the final transaction.
        # A failure leaves neither a visible nor a hidden orphan behind.
        from unittest import mock

        from daecore.memory.correction import (
            CorrectionError,
        )
        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        rec = store.remember('Port is 3001.').record

        def _selective(store_, mid, request, **kwargs):
            if mid == rec.id:
                raise CorrectionError('simulated concurrent retire of target')
            return real_supersede(store_, mid, request, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _selective):
            result = _text(server_tools_correction.correct_memory(model='claude-test',
                operation='replace', correction_reason='replace it',
                new_content='Port is 3000.',
                **correction_arguments(rec.id, 'Port is 3000.'),
            ))

        assert json.loads(result)['outcome'] == 'error'
        recs = self._fresh_store()._database.read_records()
        assert recs[rec.id].is_current  # target not retired
        winners = [r for r in recs.values()
                   if r.content == 'Port is 3000.' and r.id != rec.id]
        assert winners == []

    def test_replace_retry_after_failure_self_heals(self):
        # A failed transaction leaves no winner. Retrying creates one and records who created it for undo.
        from unittest import mock

        from daecore.memory.correction import CorrectionError
        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        target = store.remember('Port is 3001.').record

        def _fail_on_target(store_, mid, request, **kwargs):
            if mid == target.id:
                raise CorrectionError('simulated crash before the flip')
            return real_supersede(store_, mid, request, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _fail_on_target):
            r1 = _text(server_tools_correction.correct_memory(model='claude-test',
                operation='replace', correction_reason='replace it',
                new_content='Port is 3000.',
                **correction_arguments(target.id, 'Port is 3000.'),
            ))
        assert json.loads(r1)['outcome'] == 'error'

        # Retry, no fault injected: one complete replacement commits.
        r2 = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='replace it',
            new_content='Port is 3000.',
            **correction_arguments(target.id, 'Port is 3000.'),
        ))
        assert json.loads(r2)['outcome'] == 'replaced'

        recs = self._fresh_store()._database.read_records()
        winners = [r for r in recs.values()
                   if r.content == 'Port is 3000.' and r.id != target.id]
        assert len(winners) == 1  # no second record minted
        winner = winners[0]
        assert winner.is_current  # activated by the flip
        assert winner.pending_winner_for is None
        operation = store.database.correction_history(recs[target.id].closed_by).assessment().operation
        assert operation.winner.known_id == winner.id and operation.disposition.value == 'created'
        assert not recs[target.id].is_current  # target hidden now

    def test_collapse_failure_does_not_retire_bystander(self):
        # HIGH regression: when the replacement is a PRE-EXISTING record, a
        # failed supersession must NOT retire that record — it is a good independent
        # memory we did not author. The flip gates on the pending marker (which a
        # reused record lacks) and there is no compensation, so the bystander
        # is never touched beyond a benign back-link.
        from unittest import mock

        from daecore.memory.correction import CorrectionError
        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        target = store.remember('Port is 3001.').record
        bystander = store.remember('Port is 3000.').record  # independent, good

        def _fail_on_target(store_, mid, request, **kwargs):
            if mid == target.id:
                raise CorrectionError('simulated concurrent retire of target')
            return real_supersede(store_, mid, request, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _fail_on_target):
            result = _text(server_tools_correction.correct_memory(model='claude-test',
                operation='replace', correction_reason='replace it',
                **correction_arguments(target.id, 'Port is 3000.'),  # names `bystander`, which holds the wording
            ))

        assert json.loads(result)['outcome'] == 'error'
        after = self._fresh_store().get(bystander.id)
        assert after.is_current  # bystander NOT retired

    def test_a_replacement_saved_after_its_wording_was_read_refuses_unreviewed(self):
        """Wording read as new must still be new at the write, so another save never becomes an unreviewed
        winner, nor one this correction would count as its own."""
        from unittest import mock

        store = serving_context().memory_store()
        target = store.remember('Concurrent target is old.').record
        concurrent = store.remember('Concurrent target is corrected.').record
        original_get = store.get
        hidden = True

        def _saved_after_the_read(record_id):
            nonlocal hidden
            if record_id == concurrent.id and hidden:
                hidden = False
                return None
            return original_get(record_id)

        # Reviewed before the other save: the agent names no replacement.
        targets = [{'id': target.id, 'memory_revision': store.observe(target.id).memory_revision}]
        with mock.patch.object(store, 'get', side_effect=_saved_after_the_read):
            result = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
                operation='replace', correction_reason='replace it', new_content=concurrent.content,
                targets=targets,
            )))

        assert (result['outcome'], result['error']['code']) == ('refused', 'replacement_exists')
        after = self._fresh_store()
        assert after.get(target.id).is_current and after.get(concurrent.id).is_current

    def test_similarity_match_cannot_become_a_supersession_winner(self):
        from daecore.memory.records.contracts import memory_id

        store = serving_context().memory_store()
        target = store.remember('Production deployment uses a rolling restart.').record
        bystander = store.remember('Staging deployment uses blue-green.').record
        replacement = 'Production deployment uses blue-green with a ten-minute bake.'
        store._writer._similar_memory_enabled = True
        store._writer._similar_memory_threshold = 0.94
        store._writer._similar_memory_probe = lambda _content: [(bystander.id, 0.97)]

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace',
            correction_reason='replace the production procedure',
            new_content=replacement,
            **correction_arguments(target.id, replacement),
        ))

        assert json.loads(result)['outcome'] == 'replaced'
        after = self._fresh_store()
        winner = after.get(memory_id(replacement))
        assert winner is not None
        assert winner.content == replacement
        assert after.get(target.id).superseded_by == winner.id
        assert replacement not in (after.get(bystander.id).metadata or {}).get('alternate_phrasings', [])

    def test_oserror_in_commit_rolls_back_the_staged_winner(self):
        # A storage failure rolls back the replacement and target change.
        from unittest import mock

        from daecore.memory.correction import supersede_record as real_supersede
        store = self._fresh_store()
        target = store.remember('Port is 3001.').record

        def _oserror_on_target(store_, mid, request, **kwargs):
            if mid == target.id:
                raise OSError('disk full during commit')
            return real_supersede(store_, mid, request, **kwargs)

        with mock.patch('daecore.memory.correction.supersede_record', _oserror_on_target):
            result = _text(server_tools_correction.correct_memory(model='claude-test',
                operation='replace', correction_reason='replace it',
                new_content='Port is 3000.', **correction_arguments(target.id, 'Port is 3000.'),  # fresh mint → winner_created=True
            ))

        assert json.loads(result)['outcome'] == 'error'
        recs = self._fresh_store()._database.read_records()
        winners = [r for r in recs.values()
                   if r.content == 'Port is 3000.' and r.id != target.id]
        assert winners == []
        assert recs[target.id].is_current

    def test_replace_records_created_winner_ownership(self):
        # The occurrence distinguishes its created winner from a retained one,
        # and binds the exact instance a later inverse is permitted to retire.
        store = self._fresh_store()
        target = store.remember('Port is 3001.').record

        _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='replace it',
            new_content='Port is 3000.',
            **correction_arguments(target.id, 'Port is 3000.'),
        ))

        store = self._fresh_store()
        operation = store.database.correction_history(store.get(target.id).closed_by).operation()
        assert [slot.memory_id for slot in operation.targets] == [target.id]
        assert operation.disposition.value == 'created'
        replacement = store.get(operation.winner_id)
        assert replacement.is_current and operation.winner_incarnation == replacement.incarnation_id



class MergeToolTests(_CorrectionToolCase):
    def test_one_memory_named_by_two_prefixes_is_refused_before_anything_applies(self):
        """A repeat the request text does not show still names one memory twice."""
        store = self._fresh_store()
        a = store.remember('Logs ship to stdout.').record
        b = store.remember('Logs ship to a file.').record
        arguments = correction_arguments([a.id, b.id], 'Logs ship to stdout and a file.')
        revision = arguments['targets'][0]['memory_revision']
        arguments['targets'].insert(1, {'id': a.id[:12], 'memory_revision': revision})

        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='merge', new_content='Logs ship to stdout and a file.',
            correction_reason='consolidate log sinks', **arguments,
        )))

        assert reply['error']['code'] == 'invalid_request'
        assert 'names the same memory' in reply['error']['message']
        after = self._fresh_store()
        assert after.get(a.id).is_current and after.get(b.id).is_current

    def test_merge_consolidates_and_activates_winner(self):
        store = self._fresh_store()
        a = store.remember('Logs ship to stdout.').record
        b = store.remember('Logs ship to a file.').record
        assert json.loads(_text(server_tools_annotation.annotate_memory(
            model='claude-test', id=a.id, content='Seen in the container logs.',
            **tool_revision_arguments(a.id),
        )))['active_notes'] == 1

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge',
            new_content='Logs ship to stdout and a file.',
            correction_reason='consolidate log sinks',
            **correction_arguments([a.id, b.id], 'Logs ship to stdout and a file.'),
        ))

        assert json.loads(result)['outcome'] == 'merged'
        left = json.loads(result)['notes_left']
        assert list(left) == [shown(a.id)] and left[shown(a.id)]['total'] == 1, 'only a target with notes is listed'
        assert 'corr_' in result
        after = self._fresh_store()
        assert not after.get(a.id).is_current
        assert not after.get(b.id).is_current
        winner_id = after.get(a.id).superseded_by
        assert after.get(b.id).superseded_by == winner_id  # both point at one winner
        assert after.get(winner_id).is_current

    def test_a_merge_result_saved_after_its_wording_was_read_refuses_unreviewed(self):
        from unittest import mock

        store = serving_context().memory_store()
        first = store.remember('Concurrent merge fragment one.').record
        second = store.remember('Concurrent merge fragment two.').record
        concurrent = store.remember('Concurrent merged result.').record
        original_get = store.get
        hidden = True

        def _saved_after_the_read(record_id):
            nonlocal hidden
            if record_id == concurrent.id and hidden:
                hidden = False
                return None
            return original_get(record_id)

        targets = [{'id': record.id, 'memory_revision': store.observe(record.id).memory_revision}
                   for record in (first, second)]
        with mock.patch.object(store, 'get', side_effect=_saved_after_the_read):
            result = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
                operation='merge', new_content=concurrent.content, correction_reason='merge them',
                targets=targets,
            )))

        assert (result['outcome'], result['error']['code']) == ('refused', 'replacement_exists')
        after = self._fresh_store()
        assert all(after.get(record.id).is_current for record in (first, second, concurrent))

    def test_similarity_match_cannot_become_a_merge_winner(self):
        from daecore.memory.records.contracts import memory_id

        store = serving_context().memory_store()
        first = store.remember('Production needs a blue-green deployment.').record
        second = store.remember('Production needs a ten-minute bake.').record
        bystander = store.remember('Staging uses blue-green without a bake.').record
        replacement = 'Production uses blue-green with a ten-minute bake.'
        store._writer._similar_memory_enabled = True
        store._writer._similar_memory_threshold = 0.94
        store._writer._similar_memory_probe = lambda _content: [(bystander.id, 0.97)]

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge',
            new_content=replacement,
            correction_reason='combine the production procedure',
            **correction_arguments([first.id, second.id], replacement),
        ))

        assert json.loads(result)['outcome'] == 'merged'
        after = self._fresh_store()
        winner = after.get(memory_id(replacement))
        assert winner is not None
        assert after.get(first.id).superseded_by == winner.id
        assert after.get(second.id).superseded_by == winner.id
        assert replacement not in (after.get(bystander.id).metadata or {}).get('alternate_phrasings', [])

    def test_merge_then_revert_restores_all(self):
        store = self._fresh_store()
        a = store.remember('Fact one.').record
        b = store.remember('Fact two.').record
        _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='Facts one and two.',
            correction_reason='merge them',
            **correction_arguments([a.id, b.id], 'Facts one and two.'),
        ))
        cid = self._correction_id()
        winner_id = self._fresh_store().get(a.id).superseded_by

        result = _text(server_tools_correction.revert_correction(model='claude-test', correction_id=cid))

        after = self._fresh_store()
        assert after.get(a.id).is_current
        assert after.get(b.id).is_current
        assert after.get(winner_id) is None, 'the merged replacement is removed'
        assert json.loads(result)['outcome'] == 'reverted'

    def test_merge_rejects_a_repeated_target(self):
        a = self._fresh_store().remember('Solo.').record
        (target,) = correction_arguments(a.id)['targets']
        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='x', correction_reason='y', targets=[target, target],
        ))
        assert 'targets[1].id repeats targets[0].id; name each memory once.' in result

    def test_a_repeated_target_cannot_drop_its_other_reviewed_revision(self):
        store = self._fresh_store()
        a = store.remember('The first fragment.').record
        b = store.remember('The second fragment.').record
        reviewed = correction_arguments([a.id, b.id])['targets']
        stale = {**reviewed[0], 'memory_revision': ABSENT_REVISION}
        events = len(store.list_events())
        result = json.loads(_text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='One fragment.', correction_reason='duplicates',
            targets=[stale, reviewed[0], reviewed[1]],
        )))
        assert (result['outcome'], result['error']['code']) == ('refused', 'invalid_request')
        assert result['error']['message'] == 'targets[1].id repeats targets[0].id; name each memory once.'
        after = self._fresh_store()
        assert len(after.list_events()) == events and after.get(a.id).is_current

    def test_a_merge_refusal_names_the_target_where_the_agent_put_it(self):
        store = self._fresh_store()
        a = store.remember('A first claim.').record
        b = store.remember('A second claim.').record
        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='One claim.', correction_reason='duplicates',
            targets=[*correction_arguments([a.id, b.id])['targets'],
                     {'id': 'a-not-an-id', 'memory_revision': ABSENT_REVISION}],
        ))
        # Sorted, this id would come first; the refusal names it where it was sent.
        assert 'targets[2].id: ' in result and 'a-not-an-id' not in result

    def test_merge_rejects_missing_new_content(self):
        store = self._fresh_store()
        a = store.remember('A.').record
        b = store.remember('B.').record
        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='', correction_reason='y',
            **correction_arguments([a.id, b.id], ''),
        ))
        assert 'merge needs new_content' in result

    def test_a_request_that_breaks_several_rules_names_the_target_count_first(self):
        store = self._fresh_store()
        a = store.remember('A.').record
        b = store.remember('B.').record
        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='retire', new_content='Retire takes no text.', correction_reason='y',
            **correction_arguments([a.id, b.id]),
        ))
        assert 'retire takes exactly one target' in result and 'takes no new_content' not in result

    def test_merge_target_not_found(self):
        a = self._fresh_store().remember('A.').record
        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='Merged.', correction_reason='y',
            **correction_arguments([a.id, mem_ref('ghost')]),
        ))
        assert '"not_found"' in result
        assert mem_ref('ghost') in result

    def test_merge_refuses_source_anchored_target(self):
        store = self._fresh_store()
        a = store.remember('Generated.').record
        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='Merged.', correction_reason='y',
            **correction_arguments([a.id, corp_ref('canonical')]),
        ))
        assert json.loads(result)['outcome'] == 'refused'
        assert 'corpus evidence' in result
        assert self._fresh_store().get(a.id).is_current  # untouched


class ReviewedStateOrderTests(_CorrectionToolCase):
    """A stale call is refused as changed before anything slower runs, and reused wording refuses once."""

    def _changed(self, record):
        """Add a citation to ``record`` after its revision was read, as another writer would."""
        from daecore.memory.records.citations import CitationInput

        store = self._fresh_store()
        evidence = store.remember(f'Independent evidence about {record.id}.').record
        store.update_citations(record.id, add=(CitationInput(evidence.id),),
                               memory_revision=store.observe(record.id).memory_revision)

    @pytest.mark.parametrize('operation', ['replace', 'merge'])
    def test_a_stale_correction_is_refused_as_changed_before_its_citations_are_looked_up(self, monkeypatch,
                                                                                         operation):
        from daecore.memory import citation_resolution

        store = self._fresh_store()
        evidence = store.remember('The release checklist names two reviewers.').record
        targets = [store.remember('Releases need one reviewer.').record]
        if operation == 'merge':
            targets.append(store.remember('One reviewer signs a release.').record)
        text = 'Releases need two reviewers.'
        arguments = correction_arguments([t.id for t in targets] if operation == 'merge' else targets[0].id, text)
        self._changed(targets[0])
        monkeypatch.setattr(citation_resolution, 'resolve_citation_entries',
                            lambda *_a, **_kw: pytest.fail('a source was looked up for a stale call'))

        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation=operation, correction_reason='two reviewers are required',
            new_content=text, citations=[{'target_id': evidence.id}], **arguments,
        )))

        assert reply['error']['code'] == 'memory_changed', reply

    def test_a_reused_replacement_changed_since_review_is_refused_before_citations_are_looked_up(self,
                                                                                                  monkeypatch):
        from daecore.memory import citation_resolution

        store = self._fresh_store()
        evidence = store.remember('The runbook names the on-call rota.').record
        target = store.remember('On-call is weekly.').record
        reused = store.remember('On-call rotates every two weeks.').record
        arguments = correction_arguments(target.id, reused.content)
        self._changed(reused)
        monkeypatch.setattr(citation_resolution, 'resolve_citation_entries',
                            lambda *_a, **_kw: pytest.fail('a source was looked up for a stale call'))

        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='two weeks',
            citations=[{'target_id': evidence.id}], **arguments,
        )))

        assert reply['error']['code'] == 'memory_changed', reply

    def test_a_stale_reopening_is_refused_before_the_dependency_proof(self, monkeypatch):
        from daecore.memory import correction
        from daecore.memory.correction import supersede_record

        store = self._fresh_store()
        inactive = store.remember('The cache database is memcached.').record
        supersede_record(store, inactive.id, CorrectionRequest(
            reason='replace it', expected_revisions=reviewed_revisions(store, inactive.id)))
        target = store.remember('The cache database is redis.').record
        arguments = correction_arguments(target.id, inactive.content)
        self._changed(target)
        monkeypatch.setattr(correction, 'dependency_scope',
                            lambda *_a, **_kw: pytest.fail('the dependency proof ran for a stale call'))

        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='back to memcached',
            **arguments,
        )))

        assert reply['error']['code'] == 'memory_changed', reply
        assert self._fresh_store().get(inactive.id).is_current is False

    def test_retired_wording_with_a_live_replacement_is_refused_once_naming_that_replacement(self):
        from tests._helpers.evidence_ids import stored

        store = self._fresh_store()
        old = store.remember('The queue retries five times.').record
        reply = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='three now',
            new_content='The queue retries three times.', **correction_arguments(old.id, 'The queue retries three times.'),
        )))
        live = stored(store, reply['id'])
        target = store.remember('The queue never retries.').record
        # The agent names only the target it read: the wording it chose is retired and replaced.
        targets = [{'id': target.id, 'memory_revision': store.observe(target.id).memory_revision}]

        refused = json.loads(_text(server_tools_correction.correct_memory(
            model='claude-test', operation='replace', correction_reason='it retries',
            new_content=old.content, targets=targets,
        )))

        assert refused['error']['code'] == 'current_replacement_required', refused
        assert shown(live) in refused['error']['message']
        assert self._fresh_store().get(target.id).is_current


class ReopenedWinnerTests(_CorrectionToolCase):
    """A deliberate return opens its retained winner instead of hiding both sides."""

    def test_supersede_reopens_retained_wording(self):
        from daecore.memory.correction import supersede_record
        store = self._fresh_store()
        inactive = store.remember('The cache database is memcached.').record
        supersede_record(store, inactive.id, CorrectionRequest(reason='replace it', expected_revisions=reviewed_revisions(store, inactive.id)))
        target = store.remember('The cache database is redis.').record

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='replace', correction_reason='fix it',
            **correction_arguments(target.id, 'The cache database is memcached.'),
        ))

        assert json.loads(result)['outcome'] == 'replaced'
        after = self._fresh_store()
        assert not after.get(target.id).is_current
        assert after.get(target.id).superseded_by == inactive.id
        assert after.get(inactive.id).is_current
        assert after.get(inactive.id).incarnation_id == inactive.incarnation_id

    def test_merge_reopens_retained_wording(self):
        from daecore.memory.correction import supersede_record
        store = self._fresh_store()
        inactive = store.remember('Consolidated fact about rails.').record
        supersede_record(store, inactive.id, CorrectionRequest(reason='replace it', expected_revisions=reviewed_revisions(store, inactive.id)))
        a = store.remember('Fragment A.').record
        b = store.remember('Fragment B.').record

        result = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge',
            correction_reason='merge',
            **correction_arguments([a.id, b.id], 'Consolidated fact about rails.'),
        ))

        assert json.loads(result)['outcome'] == 'merged'
        after = self._fresh_store()
        assert not after.get(a.id).is_current and not after.get(b.id).is_current
        assert after.get(a.id).superseded_by == after.get(b.id).superseded_by == inactive.id
        assert after.get(inactive.id).is_current
        assert after.get(inactive.id).incarnation_id == inactive.incarnation_id

    def test_merge_retry_after_failure_self_heals(self):
        # The collapse guard must NOT refuse the op's OWN pending hidden winner: a
        # crashed merge leaves the consolidated record minted HIDDEN, and a retry must
        # re-find + activate it (not mint a duplicate or reject its own pending row).
        from unittest import mock

        from daecore.memory.correction import CorrectionError
        store = self._fresh_store()
        a = store.remember('Fragment A.').record
        b = store.remember('Fragment B.').record

        def _fail_once(store_, target_ids, request, **kwargs):
            raise CorrectionError('simulated crash after the hidden mint')

        with mock.patch('daecore.memory.correction.merge_records', _fail_once):
            r1 = _text(server_tools_correction.correct_memory(model='claude-test',
                operation='merge', new_content='Merged AB.',
                correction_reason='merge',
                **correction_arguments([a.id, b.id], 'Merged AB.'),
            ))
        assert json.loads(r1)['outcome'] == 'error'

        r2 = _text(server_tools_correction.correct_memory(model='claude-test',
            operation='merge', new_content='Merged AB.',
            correction_reason='merge',
            **correction_arguments([a.id, b.id], 'Merged AB.'),
        ))
        assert json.loads(r2)['outcome'] == 'merged'
        recs = self._fresh_store()._database.read_records()
        winners = [r for r in recs.values()
                   if r.content == 'Merged AB.' and r.id not in (a.id, b.id)]
        assert len(winners) == 1  # no duplicate winner minted on retry
        assert winners[0].is_current  # activated by retry
        after = self._fresh_store()
        assert not after.get(a.id).is_current
        assert not after.get(b.id).is_current


class RecallReadOnlyTests(_CorrectionToolCase):
    def test_recall_changes_no_record(self):
        store = self._fresh_store()
        rec = store.remember('Webhook retry uses exponential backoff.').record
        before = self._fresh_store().get(rec.id).to_dict()

        self._recall(query='webhook retry backoff')

        assert self._fresh_store().get(rec.id).to_dict() == before
