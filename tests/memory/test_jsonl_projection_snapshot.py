from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from daecore.memory.jsonl_backend import JsonlBackend
from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier, memory_id


def _record(content: str) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier=MemoryTier.SHORT,
        state=MemoryState.ACTIVE,
        types=["observation"],
    )


@pytest.mark.skipif(os.name != "nt", reason="Windows replace-sharing contract")
def test_record_batch_iterator_does_not_hold_live_jsonl_open_between_batches(
    tmp_path,
) -> None:
    backend = JsonlBackend(
        SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    )
    backend._ensure_dir()
    original = [_record("first"), _record("second")]
    backend.records_path.write_text(
        "".join(json.dumps(record.to_dict(), sort_keys=True) + "\n" for record in original),
        encoding="utf-8",
    )
    batches = backend.iter_record_batches(batch_size=1)
    assert [record.content for record in next(batches)] == ["first"]

    replacement = backend.records_path.with_suffix(".replacement")
    replacement.write_text(
        json.dumps(_record("replacement").to_dict(), sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(replacement, backend.records_path)

    assert [record.content for record in next(batches)] == ["second"]
    with pytest.raises(StopIteration):
        next(batches)
