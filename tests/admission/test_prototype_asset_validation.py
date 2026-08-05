from __future__ import annotations

import json

import pytest

from daecore.admission import prototypes


def _load_bytes(monkeypatch, rows):
    payload = b"".join(
        (json.dumps(row, sort_keys=True) + "\n").encode("utf-8")
        for row in rows
    )
    monkeypatch.setattr(prototypes, "_prototypes_raw_bytes", lambda: payload)
    prototypes._load_prototypes_cached.cache_clear()
    try:
        return prototypes.load_prototypes()
    finally:
        prototypes._load_prototypes_cached.cache_clear()


def _row(identifier: str, label: str = "knowledge") -> dict[str, str]:
    return {
        "id": identifier,
        "archetype": "test-archetype",
        "label": label,
        "source": "synthetic",
        "content": "Bounded synthetic exemplar text.",
    }


def test_packaged_prototype_ids_must_be_unique(monkeypatch):
    with pytest.raises(ValueError, match="invalid metadata"):
        _load_bytes(monkeypatch, [_row("duplicate"), _row("duplicate", "junk")])


def test_packaged_prototype_labels_must_be_known(monkeypatch):
    with pytest.raises(ValueError, match="invalid metadata"):
        _load_bytes(monkeypatch, [_row("unknown", "maybe")])
