from __future__ import annotations

import pytest


def test_new_records_cannot_emit_refuted_epistemic_class(tmp_path):
    """Enum-hygiene guard: MemoryStore.remember() rejects epistemic_class='refuted' loudly.

    This covers the new-record write path.  EpistemicClass has no REFUTED
    member, so the validation layer raises before any record is persisted.
    Together with test_legacy_backfill_reroutes_refuted_epistemic_class below,
    these two tests cover both emission surfaces (write-path + read/backfill-path).
    """
    from daecore.memory import MemoryStore
    from daecore.memory.validation import RecordValidationError

    store = MemoryStore(type("Cfg", (), {"memory_root": tmp_path / "memory", "repo_root": tmp_path})())

    with pytest.raises(RecordValidationError):
        store.remember("This should route to lifecycle_state instead.", epistemic_class="refuted")


def test_legacy_backfill_reroutes_refuted_epistemic_class():
    """Legacy-path guard: from_dict() with schema_version=1 + epistemic_class='refuted'
    must NOT produce a record whose epistemic_class is still 'refuted'.

    The legacy-schema backfill moved the 'refuted' concept from the epistemic
    axis to the lifecycle axis.  This test pins the rerouting rule so no future
    from_dict() change can silently re-introduce a live refuted epistemic class:

      Input:  epistemic_class='refuted', schema_version=1  (legacy JSONL row)
      Output: epistemic_class='imported'  (fallback per schema.py:410)
              lifecycle_state='refuted'   (lifecycle axis carries the concept)

    Note: schema.py's from_dict() path does not emit Python logging, so caplog
    would be vacuously empty here.  The meaningful assertion is on the record
    fields themselves.
    """
    from daecore.memory.schema import MemoryRecord

    legacy_row = {
        "id": "test-legacy-refuted-001",
        "content": "This record was historically marked refuted.",
        "tier": "long",
        "schema_version": 1,          # triggers legacy_schema=True in from_dict
        "epistemic_class": "refuted",  # the field under test
    }

    record = MemoryRecord.from_dict(legacy_row)

    # The rerouted record must NOT carry 'refuted' on the epistemic axis.
    assert record.epistemic_class != "refuted", (
        "from_dict() silently emitted epistemic_class='refuted' on a legacy v1 record; "
        "the legacy-schema backfill rerouting rule has been broken"
    )

    # The rerouted record must carry the fallback epistemic class (imported).
    assert record.epistemic_class == "imported", (
        f"expected epistemic_class='imported' after legacy reroute, got {record.epistemic_class!r}"
    )

    # The lifecycle axis must carry the refuted concept instead.
    assert record.lifecycle_state == "refuted", (
        f"expected lifecycle_state='refuted' after legacy reroute, got {record.lifecycle_state!r}"
    )
