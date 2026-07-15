"""Delta 2 — fresh writes surface in recall before drainer flushes; scope filter applies."""
from __future__ import annotations


def _make_memtable_entry(record_id: str, content: str, workspace_id: str | None = None) -> dict:
    entry = {
        "chunk_id": record_id,
        "text": content,
        "content": content,
        "source": "memory",
        "source_path": None,
        "section_path": None,
        "date": None,
        "type": "observation",
        "title": None,
        "score": 0.70,
    }
    if workspace_id is not None:
        entry["workspace_id"] = workspace_id
    return entry


def test_fresh_write_surfaces_before_drainer(tmp_path):
    """_union_memtable merges MemTable scan hits into results list."""
    from daecore.store.write_queue import WriteQueue

    wal = tmp_path / "wal.jsonl"
    wq = WriteQueue(wal_path=wal, memory_store=None, _start_drainer=False)

    import uuid
    rid = f"mem_{uuid.uuid4().hex[:12]}"
    wq.write({
        "id": rid,
        "content": "unique phrase about deployment pipeline",
        "types": ["observation"],
        "workspace_id": None,
        "tags": None,
        "confidence": 0.70,
        "tier": None,
        "_stamped_source": None,
    })

    # Simulate union: empty SQLite results + MemTable hit.
    memtable_hits = wq.scan("deployment pipeline", limit=10)
    assert any(rid == e.get("chunk_id") for e in memtable_hits), (
        "fresh write should surface in MemTable scan before drainer flushes"
    )


def test_union_memtable_combines_vector_and_memtable(tmp_path, monkeypatch):
    """_union_memtable merges vector results with MemTable; deduplicates by chunk_id."""
    import uuid

    import daecore.server as _server
    from daecore.store.write_queue import WriteQueue

    wal = tmp_path / "wal.jsonl"
    wq = WriteQueue(wal_path=wal, memory_store=None, _start_drainer=False)

    # Write two MemTable entries — one overlapping with a vector result, one new.
    shared_id = f"mem_{uuid.uuid4().hex[:12]}"
    fresh_id = f"mem_{uuid.uuid4().hex[:12]}"
    wq.write({"id": shared_id, "content": "deployment pipeline shared",
              "types": ["observation"], "workspace_id": None, "tags": None,
              "confidence": 0.70, "tier": None, "_stamped_source": None})
    wq.write({"id": fresh_id, "content": "deployment pipeline extra",
              "types": ["observation"], "workspace_id": None, "tags": None,
              "confidence": 0.70, "tier": None, "_stamped_source": None})

    # Simulate vector results already containing shared_id (as chunk_id).
    vector_results = [{"chunk_id": shared_id, "text": "deployment pipeline shared",
                       "score": 0.9}]

    # Stub _get_write_queue and _get_config so _union_memtable doesn't need
    # a live index or config file.
    class _FakeScope:
        mode = "relaxed"

    class _FakeConfig:
        scope = _FakeScope()
        repo_root = str(tmp_path)

    monkeypatch.setattr(_server, "_get_write_queue", lambda: wq)
    monkeypatch.setattr(_server, "_get_config", lambda: _FakeConfig())
    # _resolve_active_workspace reads the active-workspace pointer; redirect to
    # a no-op (no active workspace) for this test.
    monkeypatch.setattr(_server, "_resolve_active_workspace", lambda: None)

    from daecore.server import _union_memtable
    combined = _union_memtable(vector_results, "deployment pipeline", top_k=10)

    ids = [r.get("chunk_id") or r.get("id") for r in combined]
    assert shared_id in ids, "vector result should be present"
    assert fresh_id in ids, "fresh MemTable entry should be merged in"
    # No duplicates: shared_id appears exactly once.
    assert ids.count(shared_id) == 1, "dedup by chunk_id must eliminate duplicate"


def test_scope_filter_applies_to_memtable_entries():
    """strict mode hides user-wide MemTable entries (workspace_id=None) from scan union."""
    from daecore.server import _workspace_filter_memtable_entries

    entries = [
        _make_memtable_entry("a", "important lesson", workspace_id="ws-repo-a"),
        _make_memtable_entry("b", "user-wide note", workspace_id=None),
        _make_memtable_entry("c", "other project note", workspace_id="ws-repo-b"),
    ]

    filtered = _workspace_filter_memtable_entries(
        entries,
        scope_mode="strict",
        active_workspace_id="ws-repo-a",
    )

    ids = [e["chunk_id"] for e in filtered]
    assert "a" in ids, "current-project entry should pass strict filter"
    assert "b" not in ids, "user-wide (no scope) entry should be hidden in strict mode"
    assert "c" not in ids, "foreign-project entry should be hidden in strict mode"
