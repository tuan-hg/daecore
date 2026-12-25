"""Which index file is served: the pointer, its control files and what a reader compares to notice a new one."""
from __future__ import annotations

import json
import os

import pytest

from daecore.storage.index import chunk_projection, connections
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations import candidates, publication, retention
from daecore.storage.index.pointer import (
    generation_path,
    generation_token,
    pointer_path,
    read_pointer,
)
from tests._helpers.index_files import touch_generations, valid_db, write_activation_marker

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_served_generation_state_is_one_tolerant_pointer_observation(tmp_path):
    base = tmp_path / 'index.db'
    generation = candidates.begin_generation(base)
    conn = connections.open_db(generation)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        conn.commit()
    finally:
        conn.close()
    publication.commit_generation(base, generation)
    pointer = _pointer.read_pointer(base)

    assert _pointer.served_generation_state(base) == (
        pointer.generation,
        pointer.created_at,
    )
    assert _pointer.served_generation_state(tmp_path / 'missing.db') == (None, None)


def test_unknown_pointer_schema_refuses_recovery_without_deleting_generations(
    tmp_path,
):
    base = tmp_path / 'index.db'
    first = generation_path(base, 1)
    second = generation_path(base, 2)
    first.write_bytes(b'first')
    second.write_bytes(b'second')
    write_activation_marker(base)
    pointer_path(base).write_text(
        json.dumps({
            'schema': 2,
            'generation': 1,
            'filename': first.name,
            'created_at': 0.0,
        }),
        encoding='utf-8',
    )

    with pytest.raises(_pointer.GenerationSchemaError, match='unsupported schema'):
        read_pointer(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='unsupported schema'):
        candidates.begin_generation(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='unsupported schema'):
        retention.prune_generations(base)

    assert first.read_bytes() == b'first'
    assert second.read_bytes() == b'second'


def test_unknown_activation_marker_schema_preserves_current_pointer_and_generation(
    tmp_path,
):
    base = tmp_path / 'index.db'
    target = generation_path(base, 1)
    target.write_bytes(b'index')
    write_activation_marker(base, schema=2)
    pointer_path(base).write_text(
        json.dumps({
            'schema': _pointer._POINTER_SCHEMA,
            'generation': 1,
            'filename': target.name,
            'created_at': 0.0,
        }),
        encoding='utf-8',
    )

    with pytest.raises(_pointer.GenerationSchemaError, match='activation marker'):
        read_pointer(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='activation marker'):
        candidates.begin_generation(base)
    with pytest.raises(_pointer.GenerationSchemaError, match='activation marker'):
        retention.prune_generations(base)

    assert target.read_bytes() == b'index'


def test_generation_token_changes_across_flip_despite_colliding_stat(tmp_path):
    base = tmp_path / 'index.db'
    touch_generations(base, [1, 2])  # read_pointer requires the gen file to exist
    pp = pointer_path(base)
    fixed_mtime = 1_000_000_000.0

    def _write_pointer(generation: int) -> None:
        # gen-0001 vs gen-0002 are same-length; identical created_at → identical
        # byte length → identical (mtime, size) once we pin mtime below.
        pp.write_text(json.dumps({
            'schema': 1,
            'generation': generation,
            'filename': generation_path(base, generation).name,
            'created_at': 111.0,
        }), encoding='utf-8')
        os.utime(pp, (fixed_mtime, fixed_mtime))

    _write_pointer(1)
    tok1 = generation_token(base)
    _write_pointer(2)
    tok2 = generation_token(base)

    assert tok1 != tok2, (
        'reopen token must distinguish generations even when the pointer file '
        '(mtime, size) collide — else a flip is missed and the served '
        'generation is pruned out from under the daemon'
    )


def test_capture_generation_snapshot_retries_until_identity_is_stable(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    generation = valid_db(generation_path(base, 1))
    pointer = _pointer.Pointer(generation=1, path=generation, created_at=1.0)
    tokens = iter([
        (1, 1.0, 10),
        (2, 2.0, 10),
        (1, 3.0, 10),
        (1, 3.0, 10),
    ])
    monkeypatch.setattr(_pointer, 'generation_token', lambda _base: next(tokens))
    monkeypatch.setattr(_pointer, 'read_pointer', lambda _base: pointer)

    snapshot = _pointer.capture_generation_snapshot(base)

    assert snapshot.base == base
    assert snapshot.path == generation
    assert snapshot.generation == 1
    assert snapshot.token == (1, 3.0, 10)


def test_capture_generation_snapshot_fails_after_bounded_contention(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    generation = valid_db(generation_path(base, 1))
    pointer = _pointer.Pointer(generation=1, path=generation, created_at=1.0)
    counter = iter(range(20))
    monkeypatch.setattr(
        _pointer,
        'generation_token',
        lambda _base: (next(counter), 0.0, 0),
    )
    monkeypatch.setattr(_pointer, 'read_pointer', lambda _base: pointer)

    with pytest.raises(_pointer.GenerationSnapshotChangedError):
        _pointer.capture_generation_snapshot(base, max_attempts=3)
