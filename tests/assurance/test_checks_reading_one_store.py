"""Doctor runs checks at the same time, so two of them can read one encrypted store at once."""
from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.records.contracts import memory_id

_MASTER = b"m" * 32


@pytest.fixture
def store_home(tmp_path):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.records.contracts import MemoryEventType
    from daecore.memory.records.schema import MemoryEvent, MemoryRecord
    from daecore.security.key_material import derive_memory_key

    writer = CanonicalDatabase(tmp_path / "projects" / "default", derive_memory_key(_MASTER))
    start = datetime(2026, 11, 17, tzinfo=UTC)
    try:
        for index in range(300):
            text = f"Memory {index} keeps a decision and the reason behind it."
            now = start + timedelta(seconds=index)
            record = MemoryRecord(id=memory_id(text), content=text, created_at=now, updated_at=now)
            writer.commit_remember(record, MemoryEvent(record_id=record.id, event_type=MemoryEventType.CREATED,
                                                       created_at=now))
    finally:
        writer.close()
    return tmp_path


@pytest.mark.usefixtures("canonical_store_authority")
def test_the_memory_scan_and_the_page_check_read_one_store_at_once_as_they_do_alone(store_home) -> None:
    from daecore.memory.assurance_provider import inspect_memory_lifecycle_full
    from daecore.storage.integrity import inspect_page_integrity

    def page_check():
        return inspect_page_integrity(store_home, master_supplier=lambda: SimpleNamespace(key=_MASTER, strong=True))

    def memory_scan():
        return inspect_memory_lifecycle_full(store_home, _MASTER)

    alone = (page_check(), memory_scan())
    assert (alone[0].verified_count, alone[0].transient_count) == (1, 0)
    assert (alone[1].record_count, alone[1].consistency_faults) == (300, 0)

    def run(start, seen, slot, read):
        start.wait()
        try:
            seen[slot] = read()
        except Exception as exc:  # noqa: BLE001 - a failed read is the evidence
            seen[slot] = exc

    for _ in range(10):
        # Both reads start together, so they overlap inside one store.
        start = threading.Barrier(2, timeout=10)
        seen: dict[int, object] = {}
        threads = [threading.Thread(target=run, args=(start, seen, slot, read))
                   for slot, read in enumerate((page_check, memory_scan))]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(30)

        assert (seen[0], seen[1]) == alone


@pytest.mark.usefixtures("canonical_store_authority")
def test_the_frequent_memory_check_leaves_proving_every_row_to_the_hourly_one(store_home, monkeypatch) -> None:
    """The proof reads the whole file, so only the hourly storage check and Doctor's full scan make it."""
    from daecore import sqlite_identity
    from daecore.memory.assurance_provider import (
        inspect_memory_lifecycle,
        inspect_memory_lifecycle_full,
    )
    from daecore.storage.integrity import inspect_page_integrity

    proofs = []
    prove = sqlite_identity.require_database_integrity
    monkeypatch.setattr(sqlite_identity, "require_database_integrity", lambda conn: proofs.append(conn) or prove(conn))

    assert inspect_memory_lifecycle(store_home, _MASTER).record_count == 300
    assert not proofs
    assert inspect_memory_lifecycle_full(store_home, _MASTER).record_count == 300
    assert len(proofs) == 1
    report = inspect_page_integrity(store_home, master_supplier=lambda: SimpleNamespace(key=_MASTER, strong=True))
    assert report.verified_count == 1 and len(proofs) == 2
