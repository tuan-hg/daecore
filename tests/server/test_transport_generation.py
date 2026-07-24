"""/health ``generation`` and ``last_flip`` — served-generation observability.

``_build_health_snapshot`` exposes which index generation the daemon is
serving and when the pointer that published it was installed. Together they
answer "did the flip I just triggered actually take?" without shelling into the
index directory.

Fault models pinned here:
  - the fields computed by reading the INDEX (a profile read, a quick_check)
    rather than the pointer file. /health is polled on a ~1s budget by the
    status and refresh-notice surfaces, and the index open is the expensive,
    lock-taking, potentially-blocking operation this route must never perform;
  - the values memoized like the accelerator block. The accelerator is static
    per process; the generation changes on every flip, so a cached value would
    make the one field that exists to observe flips report a stale one;
  - the index location resolved through ``_get_config()``, which acquires
    ``_state._singleton_lock`` — held across multi-second model construction,
    so a /health GET taking it stalls through a cold load (the same hazard the
    ``model_residency`` block is written to avoid);
  - the fail-closed pointer state (generations activated, pointer unusable)
    propagating out of the snapshot builder and making /health non-serializable
    or 500 — precisely when an operator most needs the route to answer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import (  # noqa: E402 — package holds the daemon start anchors
    server,
    storage,
)
from daecore.server import transport as server_daemon  # noqa: E402
from daecore.storage.index_generations import (  # noqa: E402
    commit_generation,
    generation_path,
    pointer_path,
)

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _reset(monkeypatch, tmp_path):
    """Isolate the home and clear per-process memoized/singleton state."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.delenv('DAECORE_INDEX', raising=False)
    monkeypatch.setattr(server, '_daemon_started_mono', None)
    monkeypatch.setattr(server, '_daemon_started_wall', None)
    monkeypatch.setattr(server_daemon, '_ACCEL_INFO_DONE', False, raising=False)
    monkeypatch.setattr(server_daemon, '_ACCEL_INFO_CACHE', None, raising=False)
    # No daemon config published: the snapshot falls back to the installation
    # default index location under the isolated home.
    from daecore.server import _state
    monkeypatch.setattr(_state, '_config', None, raising=False)


def _publish(base: Path, generation: int) -> Path:
    target = generation_path(base, generation)
    conn = storage.open_db(target)
    try:
        conn.execute('CREATE TABLE chunks (id TEXT PRIMARY KEY)')
        conn.commit()
    finally:
        conn.close()
    commit_generation(base, target)
    return target


def _recorded_flip(base: Path) -> float:
    return json.loads(pointer_path(base).read_text(encoding='utf-8'))['created_at']


def test_health_reports_the_served_generation_and_its_flip_time(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    base = tmp_path / 'index.db'
    _publish(base, 1)

    snap = server_daemon._build_health_snapshot()

    assert snap['generation'] == 1
    assert snap['last_flip'] == _recorded_flip(base)


def test_health_generation_fields_never_open_the_index(monkeypatch, tmp_path):
    """The hot-path trap: both index openers are armed to raise.

    Killing mutation: computing the fields via ``read_index_profile`` or any
    other path that opens the database. The pointer is a few dozen bytes of
    JSON; the index is the expensive open this route must not perform.
    """
    _reset(monkeypatch, tmp_path)
    base = tmp_path / 'index.db'
    _publish(base, 1)

    from daecore import storage

    def _boom(*_args, **_kwargs):
        raise AssertionError('/health must not open the index')

    monkeypatch.setattr(storage, 'open_db', _boom)
    monkeypatch.setattr(storage, 'open_db_readonly', _boom)

    snap = server_daemon._build_health_snapshot()

    assert snap['generation'] == 1
    assert snap['last_flip'] == _recorded_flip(base)


def test_health_generation_is_not_memoized_across_a_flip(monkeypatch, tmp_path):
    """A cached generation defeats the entire point of the field."""
    _reset(monkeypatch, tmp_path)
    base = tmp_path / 'index.db'
    _publish(base, 1)
    first = server_daemon._build_health_snapshot()
    assert first['generation'] == 1

    _publish(base, 2)
    second = server_daemon._build_health_snapshot()

    assert second['generation'] == 2
    assert second['last_flip'] != first['last_flip']


def test_health_generation_is_none_before_anything_is_published(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)

    snap = server_daemon._build_health_snapshot()

    assert snap['generation'] is None
    assert snap['last_flip'] is None


def test_health_stays_serializable_in_the_fail_closed_pointer_state(monkeypatch, tmp_path):
    """Generations activated, pointer unusable — reads fail closed.

    ``read_pointer`` RAISES here. /health must degrade to no generation rather
    than propagate, or the route dies exactly when an operator is trying to
    diagnose why recall stopped answering.
    """
    _reset(monkeypatch, tmp_path)
    base = tmp_path / 'index.db'
    _publish(base, 1)
    pointer_path(base).unlink()

    snap = server_daemon._build_health_snapshot()

    assert snap['generation'] is None
    assert snap['last_flip'] is None
    json.dumps(snap)  # the route serializes this payload


def test_health_generation_resolves_a_published_config_without_the_singleton_lock(
    monkeypatch, tmp_path,
):
    """An override index location is honoured, and read lock-free.

    ``_get_config()`` acquires ``_state._singleton_lock``, which server
    lifecycle holds across multi-second model construction. Oracle: a lock
    whose ``__enter__`` raises the instant it is acquired. The generation must
    still resolve from the published config.
    """
    _reset(monkeypatch, tmp_path)
    relocated = tmp_path / 'elsewhere'
    relocated.mkdir()
    base = relocated / 'index.db'
    _publish(base, 1)

    class _Config:
        index_path = base

    class _BoomLock:
        def __enter__(self):
            raise AssertionError('/health must not acquire the singleton lock')

        def __exit__(self, *exc):
            return False

    from daecore.server import _state
    monkeypatch.setattr(_state, '_config', _Config(), raising=False)
    monkeypatch.setattr(_state, '_singleton_lock', _BoomLock(), raising=False)

    snap = server_daemon._build_health_snapshot()

    assert snap['generation'] == 1
    assert snap['last_flip'] == _recorded_flip(base)
