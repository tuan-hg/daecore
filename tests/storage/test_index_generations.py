"""Generation-pointer index scheme — prune safety, reopen token, install atomicity.

Pins the invariants of `daecore.storage.index_generations`, the corruption-fix
core (side-by-side generation files installed by one atomic pointer flip).
These are the most destructive helpers in the index layer — they delete
generation files and decide which one the daemon serves — and were previously
unpinned by any test.

Fault models covered:
  - prune_generations must never evict the pointer's live generation, keeps
    exactly `keep` newest, and is a no-op before a pointer is born.
  - Once a pointer exists, the legacy bare ``index.db`` is retired. This is the
    load-bearing fact behind the daemon serving-path fixes: after the first
    generational build the bare path is gone, so any raw ``index.db`` access
    that skips the pointer silently reads nothing.
  - generation_token must change across a flip even when the pointer file's
    (mtime, size) collide, else the daemon serves — then prunes out from under
    itself — a stale generation.
  - commit_generation must survive a transient Windows sharing violation on the
    pointer replace (a serving daemon holds the pointer open for read).
"""
from __future__ import annotations

import json
import os
import sqlite3

from daecore.storage import index_generations as ig
from daecore.storage.index_generations import (
    commit_generation,
    generation_path,
    generation_token,
    pointer_path,
    prune_generations,
    read_pointer,
    resolve_index_path,
)


def _valid_db(path):
    """Create a minimal valid SQLite database (passes PRAGMA quick_check)."""
    sqlite3.connect(str(path)).close()
    return path


def _touch_generations(base, numbers):
    """Create empty generation files so read_pointer/prune see them on disk."""
    for n in numbers:
        generation_path(base, n).write_bytes(b'')


def _surviving_generations(base):
    prefix = base.name + '.gen-'
    out = set()
    for p in base.parent.glob(base.name + '.gen-*'):
        tail = p.name[len(prefix):]
        if tail.isdigit():
            out.add(int(tail))
    return out


# --- prune_generations: never evict the live generation --------------------

def test_prune_keeps_pointer_generation_even_when_numerically_old(tmp_path):
    base = tmp_path / 'index.db'
    _touch_generations(base, [1, 2, 3, 4, 5])
    # Point at gen 2 — numerically old (a rollback / crashed-later-build state).
    _valid_db(generation_path(base, 2))
    commit_generation(base, generation_path(base, 2))

    prune_generations(base, keep=2)

    survivors = _surviving_generations(base)
    assert 2 in survivors, 'the pointed-to generation must never be pruned'
    assert {4, 5} <= survivors, 'the `keep` newest generations survive'
    assert 1 not in survivors and 3 not in survivors, 'older non-pointer gens go'
    assert resolve_index_path(base) == generation_path(base, 2)


def test_prune_retires_legacy_bare_index_once_a_pointer_exists(tmp_path):
    base = tmp_path / 'index.db'
    _valid_db(base)  # legacy bare index
    _valid_db(generation_path(base, 1))
    commit_generation(base, generation_path(base, 1))
    assert base.exists(), 'bare index present before prune'

    prune_generations(base, keep=2)

    assert not base.exists(), 'legacy bare index.db must be retired once a pointer exists'
    assert resolve_index_path(base) == generation_path(base, 1)


def test_prune_is_a_noop_before_a_pointer_is_born(tmp_path):
    base = tmp_path / 'index.db'
    _valid_db(base)
    _touch_generations(base, [1, 2])

    removed = prune_generations(base, keep=1)

    assert removed == 0, 'no pointer → legacy layout is untouched'
    assert base.exists()
    assert _surviving_generations(base) == {1, 2}


# --- generation_token: distinguish generations under a stat collision -------

def test_generation_token_changes_across_flip_despite_colliding_stat(tmp_path):
    base = tmp_path / 'index.db'
    _touch_generations(base, [1, 2])  # read_pointer requires the gen file to exist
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


# --- commit_generation: survive a transient Windows sharing violation -------

def test_commit_generation_retries_pointer_replace_on_transient_permission_error(
    tmp_path, monkeypatch,
):
    base = tmp_path / 'index.db'
    g = _valid_db(generation_path(base, 1))
    real_replace = os.replace
    calls = {'n': 0}

    def _flaky_replace(src, dst):
        calls['n'] += 1
        if calls['n'] == 1:
            raise PermissionError(13, 'The process cannot access the file')
        return real_replace(src, dst)

    monkeypatch.setattr(ig.os, 'replace', _flaky_replace)

    ptr = commit_generation(base, g)

    assert calls['n'] >= 2, 'pointer replace must retry after a transient PermissionError'
    assert ptr.generation == 1
    assert read_pointer(base).generation == 1
