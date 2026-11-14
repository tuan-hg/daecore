"""Reviewed-state handles follow authored state, not delivery bookkeeping."""
from __future__ import annotations

import hashlib
import re
from contextlib import closing
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.annotation_writes import annotate_record, withdraw_annotation
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.records.revisions import (
    MemoryRevisionError,
    memory_revision,
    require_revision_token,
    semantic_state,
)
from daecore.memory.store import MemoryStore
from daecore.time_utils import format_time
from tests._helpers.memory_revisions import reviewed_revisions, revision_token

_AT = datetime(2026, 1, 2, tzinfo=UTC)


def _config(tmp_path):
    return SimpleNamespace(memory_root=tmp_path / 'home' / 'memory')


@pytest.fixture
def store(tmp_path):
    with closing(MemoryStore(_config(tmp_path))) as value:
        yield value


def test_public_observation_can_read_an_empty_lazy_store(store):
    from daecore.memory.records.contracts import memory_id

    assert store.observe(memory_id('Nothing has been saved yet.')) is None
    assert store.pending_projection_observations() == []
    assert store.observe_all() == []


def test_observation_pairs_the_exact_body_and_a_restart_stable_token(tmp_path):
    config = _config(tmp_path)
    with closing(MemoryStore(config)) as store:
        record = store.remember('State observed across a restart.').record
        before = store.observe(record.id)
        assert before.record.to_dict() == store.get(record.id).to_dict()
        assert require_revision_token(before.memory_revision) == before.memory_revision
        assert store.observe(record.id).memory_revision == before.memory_revision
    with closing(MemoryStore(config)) as reopened:
        assert reopened.observe(record.id).memory_revision == before.memory_revision


def test_completed_delivery_keeps_the_reviewed_state_token(store):
    record = store.remember('A fact delivered after it was reviewed.', now=_AT).record
    before = store.observe(record.id)
    delivered = _AT + timedelta(days=1)
    store.record_return(
        response_id='revision-delivery',
        occurrence={'schema_version': 1, 'occurrence_id': 'revision-delivery',
                    'created_at': format_time(delivered)},
        links=[{'memory_id': record.id, 'revision_identity': record.correction_revision_identity,
                'incarnation_id': record.incarnation_id, 'kind': 'owned_memory',
                'final_rank': 1, 'score_kind': 'hybrid_fused', 'lifecycle_credit': True}],
        now=delivered,
    )

    after = store.observe(record.id)
    assert after.record.dormancy_basis_event_at == delivered
    assert after.memory_revision == before.memory_revision


def test_a_deliberate_reaffirmation_advances_the_reviewed_state(store):
    record = store.remember('An intentionally reaffirmed claim.', now=_AT).record
    before = store.observe(record.id)
    store.remember(record.content, now=_AT + timedelta(days=1))
    after = store.observe(record.id)

    assert after.record.content == before.record.content
    assert after.memory_revision != before.memory_revision


@pytest.mark.usefixtures('canonical_store_authority')
def test_public_observations_never_issue_a_token_for_an_uncommitted_change(store):
    from daecore.memory.canonical.retry_outcomes import MutationInvocation

    saved = store.remember('Only committed context can be reviewed.')
    before = store.observe(saved.record.id)
    pending_before = store.pending_projection_observations()
    with MutationInvocation(store, 'annotate_memory', {'id': saved.record.id, 'content': 'Staged context.'}):
        changed = annotate_record(store, saved.record.id, content='Staged context.',
                                  expected_revisions={saved.record.id: before.memory_revision})
        assert changed['memory_revisions'][saved.record.id] != before.memory_revision
        observed = store.observe(saved.record.id)
        assert observed.memory_revision == before.memory_revision
        assert observed.record.to_dict() == before.record.to_dict()
        assert store.pending_projection_observations() == pending_before
        assert store.observe_all() == [before]
        # Leave without completing the invocation: its staged note rolls back.
    assert store.observe(saved.record.id) == before


@pytest.mark.usefixtures('canonical_store_authority')
def test_recreated_identical_content_cannot_accept_the_removed_instances_token(store):
    saved = store.remember('A later independent save of identical words.')
    with store._locked():
        store.database.commit_erasure({saved.record.id: saved.record.incarnation_id})
    later = store.remember(saved.record.content)
    assert later.record.id == saved.record.id
    assert later.record.incarnation_id != saved.record.incarnation_id
    before = store.read_identity_snapshot()
    with pytest.raises(MemoryRevisionError) as refused:
        annotate_record(store, saved.record.id, content='An edit based on the removed save.',
                        expected_revisions={saved.record.id: saved.memory_revision})
    assert refused.value.code == 'memory_changed'
    assert store.read_identity_snapshot() == before


@pytest.mark.usefixtures('canonical_store_authority')
def test_returning_to_the_same_authored_state_does_not_restore_an_old_token(store):
    record = store.remember('A record with independently edited notes.').record

    def note_cycle(content):
        added = annotate_record(store, record.id, content=content,
                                expected_revisions=reviewed_revisions(store, record.id))
        withdraw_annotation(store, record.id, note_id=added['note_id'], note_revision=added['note_revision'],
                            expected_revisions=reviewed_revisions(store, record.id))

    note_cycle('Establish the empty retained note set.')
    before = store.observe(record.id)
    note_cycle('A later note, now withdrawn.')
    after = store.observe(record.id)

    assert semantic_state(before.record.to_dict()) == semantic_state(after.record.to_dict())
    assert before.memory_revision != after.memory_revision


@pytest.mark.usefixtures('canonical_store_authority')
def test_correction_and_undo_each_retire_the_preceding_token(store):
    record = store.remember('A retirement that was accidental.').record
    before = store.observe(record.id)
    correction = supersede_record(store, record.id, CorrectionRequest(reason='Withdraw the claim.', expected_revisions=reviewed_revisions(store, record.id)))
    retired = store.observe(record.id)
    revert_correction(store, correction['correction_id'])
    restored = store.observe(record.id)

    assert not retired.record.is_current and restored.record.is_current
    assert len({before.memory_revision, retired.memory_revision, restored.memory_revision}) == 3


@pytest.mark.usefixtures('canonical_store_authority')
def test_new_publication_invalidates_handles_without_changing_record_payload(store):
    record = store.remember('A retained body in a newly published store.').record
    before = store.observe(record.id)
    store.database.rotate_publication_epoch()
    after = store.observe(record.id)

    assert after.record.to_dict() == before.record.to_dict()
    assert after.memory_revision != before.memory_revision


def test_semantic_comparison_preserves_json_types_and_unknown_metadata():
    first = {'content': 'A fact.', 'metadata': {'assertion': True}, 'updated_at': 'earlier'}
    changed = deepcopy(first)
    changed['metadata']['assertion'] = 1
    assert semantic_state(first) != semantic_state(changed)
    changed = deepcopy(first)
    changed['updated_at'] = 'later'
    assert semantic_state(first) == semantic_state(changed)


@pytest.mark.parametrize('token', [None, '', revision_token('A'), ' ' + revision_token('a')])
def test_invalid_revision_tokens_are_not_normalized_or_replaced(token):
    with pytest.raises(MemoryRevisionError, match='exact token') as raised:
        require_revision_token(token)
    assert raised.value.code == 'invalid_request'


def test_a_token_is_its_format_prefix_and_128_bits_in_hexadecimal():
    token = memory_revision(epoch='epoch', record_id='mem_x', incarnation_id='inc_x', state_revision=1)
    assert re.fullmatch(r'mrv2_[0-9a-f]{32}', token)
    assert require_revision_token(token) == token


def test_a_token_from_before_the_format_change_is_refused_and_says_to_read_again():
    # The earlier format, as a session that read before the update still holds it.
    earlier = 'mrv1_' + hashlib.sha256(b'a state read before the update').hexdigest()
    with pytest.raises(MemoryRevisionError, match='inspect the memory and copy that token') as raised:
        require_revision_token(earlier)
    assert raised.value.code == 'invalid_request'
