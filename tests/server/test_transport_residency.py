"""/health ``model_residency`` per-model warmth booleans.

``_build_health_snapshot`` exposes ``model_residency`` — three independent
booleans ``{embedder, searcher, write_classifier}`` — each sourced from its own
live flag: embedder/searcher from the daemon singleton state via lock-free
atomic reads, write_classifier from the memory-engine module load flag. They are
explanatory-only visibility and never feed a resource budget. The pre-existing
single ``models_warm`` bool stays untouched (compatibility).

Fault models pinned here:
  - a boolean wired to the wrong source, or all three collapsed onto
    ``models_warm`` (the 8-row truth table + the ``models_warm``-independence
    assertion kill this);
  - the write-classifier flag cross-wired to the singleton state (the
    classifier-only-warm row kills this);
  - the residency booleans acquiring ``_state._singleton_lock`` — held across
    multi-second model/store construction, so a /health GET that took it would
    stall through a cold load (the lock-free-read test kills this).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import server  # noqa: E402 — package holds the daemon start anchors
from daecore.server import transport as server_daemon  # noqa: E402


def _reset(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(server, '_daemon_started_mono', None)
    monkeypatch.setattr(server, '_daemon_started_wall', None)
    # Accelerator probe is memoized per process; reset so the snapshot never
    # re-spawns a GPU probe on the event loop (mirrors test_server_health).
    monkeypatch.setattr(server_daemon, '_ACCEL_INFO_DONE', False, raising=False)
    monkeypatch.setattr(server_daemon, '_ACCEL_INFO_CACHE', None, raising=False)


def _set_state(monkeypatch, *, embedder: bool, searcher: bool, write_classifier: bool):
    """Independently pin the three live flags model_residency reads."""
    from daecore.memory import engine
    from daecore.server import _state
    monkeypatch.setattr(_state, '_model', object() if embedder else None, raising=False)
    monkeypatch.setattr(_state, '_searcher', object() if searcher else None, raising=False)
    monkeypatch.setattr(engine, '_write_classifier_loaded', bool(write_classifier), raising=False)


def test_model_residency_present_with_three_bool_keys(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    _set_state(monkeypatch, embedder=False, searcher=False, write_classifier=False)
    snap = server_daemon._build_health_snapshot()
    assert 'model_residency' in snap
    mr = snap['model_residency']
    assert set(mr.keys()) == {'embedder', 'searcher', 'write_classifier'}
    assert all(isinstance(v, bool) for v in mr.values())


# Full 8-row truth table: each independently-set flag must appear verbatim on
# its own key. Killing mutation: wiring any key to the wrong source, ANDing the
# three together, or copying models_warm into all three.
@pytest.mark.parametrize('embedder', [False, True])
@pytest.mark.parametrize('searcher', [False, True])
@pytest.mark.parametrize('write_classifier', [False, True])
def test_model_residency_truth_table(monkeypatch, tmp_path, embedder, searcher, write_classifier):
    _reset(monkeypatch, tmp_path)
    _set_state(monkeypatch, embedder=embedder, searcher=searcher, write_classifier=write_classifier)
    snap = server_daemon._build_health_snapshot()
    assert snap['model_residency'] == {
        'embedder': embedder,
        'searcher': searcher,
        'write_classifier': write_classifier,
    }
    # Independence from models_warm: models_warm is the AND of embedder+searcher
    # (recall-path warmth), while model_residency is per-model — so a single-model
    # warm state distinguishes them and proves nothing was copied wholesale.
    assert snap['models_warm'] == (embedder and searcher)


def test_write_classifier_is_independent_of_singleton_state(monkeypatch, tmp_path):
    # Classifier warm while both singletons are cold — kills cross-wiring the
    # write_classifier key to the embedder/searcher read.
    _reset(monkeypatch, tmp_path)
    _set_state(monkeypatch, embedder=False, searcher=False, write_classifier=True)
    snap = server_daemon._build_health_snapshot()
    assert snap['model_residency'] == {
        'embedder': False,
        'searcher': False,
        'write_classifier': True,
    }


def test_embedder_warm_searcher_cold_distinguishes_from_models_warm(monkeypatch, tmp_path):
    _reset(monkeypatch, tmp_path)
    _set_state(monkeypatch, embedder=True, searcher=False, write_classifier=False)
    snap = server_daemon._build_health_snapshot()
    assert snap['model_residency']['embedder'] is True
    assert snap['model_residency']['searcher'] is False
    assert snap['models_warm'] is False  # recall path needs BOTH


def test_model_residency_reads_are_lock_free(monkeypatch, tmp_path):
    # The residency booleans must be read WITHOUT taking _state._singleton_lock:
    # server/lifecycle holds that lock across multi-second model/store
    # construction, so a /health GET that acquired it would stall through a cold
    # load. Oracle: with a lock whose __enter__ would raise the instant it is
    # acquired, the embedder/searcher booleans still report the true resident
    # state. Killing mutation: reintroducing `with _state._singleton_lock:` — the
    # boom lock's __enter__ fires, the guarded reads degrade to False, and these
    # asserts fail.
    _reset(monkeypatch, tmp_path)
    _set_state(monkeypatch, embedder=True, searcher=True, write_classifier=True)

    class _BoomLock:
        def __enter__(self):
            raise RuntimeError('/health must not acquire the singleton lock')

        def __exit__(self, *exc):
            return False

    from daecore.server import _state
    monkeypatch.setattr(_state, '_singleton_lock', _BoomLock(), raising=False)

    snap = server_daemon._build_health_snapshot()  # must not raise
    mr = snap['model_residency']
    assert mr['embedder'] is True
    assert mr['searcher'] is True
    assert mr['write_classifier'] is True


def test_models_warm_field_is_preserved(monkeypatch, tmp_path):
    # Compatibility: the single models_warm bool must remain in the snapshot.
    _reset(monkeypatch, tmp_path)
    _set_state(monkeypatch, embedder=True, searcher=True, write_classifier=False)
    snap = server_daemon._build_health_snapshot()
    assert isinstance(snap['models_warm'], bool)
    assert snap['models_warm'] is True
