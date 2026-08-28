"""Only owned memory has a lifecycle; mirror liveness belongs to its source.

The regression this guards trapped 307 imported records in `dormant`: a
lifecycle rule that reads origin loosely will eventually mark a mirror stale
on Daecore's clock, when the record's truth lives in an external file that
Daecore does not own. Under the derived model there is no sweep to gate — the
boundary has to hold in the record's own construction, in what it derives, and
in what the write surfaces will accept.
"""
from __future__ import annotations

import types
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

import pytest

from daecore.memory import MemoryRecord, MemoryTier
from daecore.memory.coordinates import Governance, Origin, governance
from daecore.memory.lifecycle import TierMode, derive_lifecycle
from daecore.memory.policy import may_earn_lifecycle_events
from daecore.memory.schema import MemoryEvent, MemoryEventType
from daecore.memory.store import MemoryStore
from tests._helpers.evidence_ids import imp_ref, mem_ref
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record

NOW = datetime(2026, 7, 27, tzinfo=UTC)
ANCIENT = NOW - timedelta(days=400)

# Each origin's own subtype vocabulary; `declared` takes none by contract.
_SUBTYPE_FOR = {
    Origin.IMPORTED: 'native_import',
    Origin.DECLARED: None,
    Origin.DISCOVERED: 'cascade',
    Origin.AUTHORED: 'agent',
    Origin.DERIVED: 'coactivation',
}
_MIRRORED = (Origin.IMPORTED,)


@contextmanager
def _store(root, **kwargs):
    store = MemoryStore(types.SimpleNamespace(repo_root=root), **kwargs)
    try:
        yield store
    finally:
        store.close()


def _owned(store, content, *, now=ANCIENT):
    return store.remember(content, now=now)


def _mirrored(store, content, *, now=ANCIENT):
    record = make_record(
        content,
        origin=Origin.IMPORTED,
        origin_subtype='claude-code',
        created_at=now,
        updated_at=now,
    )
    set_exact_record_state(store, [record])
    return record


def _bare(origin: Origin) -> MemoryRecord:
    """A record built directly, so the test pins construction itself rather
    than whatever a store write happens to stamp."""
    return MemoryRecord(
        id=(imp_ref(origin.value) if origin is Origin.IMPORTED else mem_ref(origin.value)),
        content='mirror content',
        tier_mode=TierMode.AUTO,
        origin=origin,
        origin_subtype=_SUBTYPE_FOR[origin],
        created_at=ANCIENT,
    )


def test_lifecycle_eligibility_follows_governance_not_origin_spelling():
    for origin in (Origin.IMPORTED, Origin.AUTHORED, Origin.DERIVED):
        record = _bare(origin)
        expected = governance(origin) is not Governance.MIRRORED
        assert record.is_owned is expected, origin
        assert may_earn_lifecycle_events(record) is expected, origin


def test_a_mirrored_record_carries_no_lifecycle_state_at_all():
    """Not "a lifecycle that never advances" — no lifecycle fields exist.

    An explicit tier pin passed at construction is discarded, because a pin is
    a decision about a Daecore-owned record and this one is not.
    """
    for origin in _MIRRORED:
        record = _bare(origin)
        assert governance(record.origin) is Governance.MIRRORED
        assert record.tier_mode is None, origin
        assert record.dormant_at is None, origin
        assert record.auto_long_until is None, origin
        assert record.dormancy_basis_event_id is None, origin
        assert record.dormancy_basis_event_type is None, origin
        assert record.dormancy_basis_event_at is None, origin
        assert record.lifecycle_policy_id is None, origin


def test_a_mirrored_record_derives_neither_tier_nor_attention():
    """A 400-day-old mirror is not dormant; it has no attention axis to be on."""
    for origin in _MIRRORED:
        record = _bare(origin)
        assert record.effective_tier(NOW) is None, origin
        assert record.attention_state(NOW) is None, origin


def test_an_owned_record_does_derive_both_axes():
    for origin in (Origin.AUTHORED, Origin.DERIVED):
        record = _bare(origin)
        assert record.effective_tier(NOW) is MemoryTier.SHORT, origin
        assert record.attention_state(NOW) is not None, origin


def test_materialization_leaves_a_mirrored_record_untouched():
    """Even handed a qualifying event, a mirror gains no lifecycle state."""
    from daecore.memory.lifecycle import materialize_lifecycle

    record = _bare(Origin.IMPORTED)
    materialize_lifecycle(
        record,
        events=[MemoryEvent(
            record_id=record.id,
            event_type=MemoryEventType.CREATED,
            created_at=ANCIENT,
        )],
        now=NOW,
    )

    assert record.tier_mode is None
    assert record.dormant_at is None


def test_a_mirror_that_already_carries_a_tier_mode_is_still_left_untouched():
    """The exemption keys off governance alone, never off the fields' emptiness.

    Construction scrubs a mirror's lifecycle fields, so a mirror normally
    reaches materialization already blank — which means a guard that also
    tested for blankness would look correct in every ordinary test. The state
    that defeats such a guard is a mirror rehydrated with a lifecycle field
    still set: a row written before the cutover, or one a partially applied
    cutover left half-converted. Stamping that record would be the 307-record
    regression again, and the records CHECK constraint would reject the write
    as an opaque IntegrityError from a helper documented as a no-op here.
    """
    from daecore.memory.lifecycle import materialize_lifecycle

    record = _bare(Origin.IMPORTED)
    # Bypass construction the way a rehydrated legacy row does.
    record.tier_mode = TierMode.AUTO

    materialize_lifecycle(
        record,
        events=[MemoryEvent(
            record_id=record.id,
            event_type=MemoryEventType.CREATED,
            created_at=ANCIENT,
        )],
        now=NOW,
    )

    assert record.dormant_at is None
    assert record.auto_long_until is None
    assert record.dormancy_basis_event_id is None
    assert record.lifecycle_policy_id is None


def test_a_mirror_written_through_the_store_stays_off_the_lifecycle(tmp_path):
    """The regression that trapped 307 imported records in `dormant`."""
    with _store(tmp_path) as store:
        owned = _owned(store, 'Owned note nobody has recalled in a year.')
        mirror = _mirrored(store, 'Imported note nobody has recalled in a year.')

        stored_owned = store.get(owned.id)
        stored_mirror = store.get(mirror.id)

        # The owned record IS past its deadline — that is the derived model
        # working, and it needs no sweep to happen.
        assert stored_owned.attention_state(NOW).value == 'dormant'
        assert stored_mirror.attention_state(NOW) is None
        assert stored_mirror.tier_mode is None


def test_lifecycle_write_surfaces_refuse_a_mirror(tmp_path):
    with _store(tmp_path) as store:
        mirror = _mirrored(store, 'Imported note under an operator pin attempt.')

        with pytest.raises(ValueError, match='owned memory'):
            store.set_tier_mode(mirror.id, TierMode.PINNED_LONG)
        with pytest.raises(ValueError, match='owned memory'):
            store.revive(mirror.id)


def test_the_derivation_itself_is_never_asked_about_a_mirror():
    """`derive_lifecycle` has no mirrored branch — the caller must not reach it.

    Pinned here because the function would happily compute a deadline for one:
    the boundary lives in `materialize_lifecycle` and in `MemoryRecord`, and a
    future caller that derives straight from events must keep it.
    """
    state = derive_lifecycle(created_at=ANCIENT, events=[], now=NOW)
    assert state.dormant_at is not None
    assert _bare(Origin.IMPORTED).dormant_at is None
