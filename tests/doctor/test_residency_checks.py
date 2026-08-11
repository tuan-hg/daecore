"""Merged ``build-residency`` arms plus ingest-perf mode attribution.

``residency-skip`` reads the daemon's durable skip marker (an automatic rebuild
the daemon deferred because the host could not fit the models): absent → OK
quiet, present → WARN carrying the record's neutral note. ``residency-decision``
reads the ``residency_decision`` meta recorded on the SERVED index, mirroring
``_check_ingest_perf``'s open/read/SKIP tolerance: no meta → SKIP; a mid-build
memory-pressure annotation or an ``offline-required`` mode on a served index →
WARN; a healthy mode → OK; any read problem → SKIP without raising.

Fault models pinned here:
  - absent-vs-present branch inversion for residency-skip;
  - unregistered remediation drift (both checks must resolve a real entry);
  - each residency-decision branch (absent/healthy/pressure/offline-served/
    unreadable) as a distinct mutation, including the sequential+no-pressure ->
    OK case that a presence-only mid_build test would wrongly flip to WARN;
  - tolerance: a raising open/read must degrade to SKIP, never escape.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest


def _index_with_metas(tmp_path, metas: dict[str, str]):
    """Create tmp_path/index.db and seed the given daecore_meta rows."""
    from daecore import storage

    db = tmp_path / 'index.db'
    conn = storage.open_db(str(db))
    try:
        for key, value in metas.items():
            storage.set_meta(conn, key, value)
        conn.commit()
    finally:
        conn.close()
    return db


def _cfg(db):
    return SimpleNamespace(index_path=str(db))


# --------------------------------------------------------------------------
# residency-skip
# --------------------------------------------------------------------------
def test_residency_skip_absent_is_ok_and_quiet(monkeypatch, tmp_path):
    from daecore.doctor.checks import index as checks

    monkeypatch.setattr(
        'daecore.operations.resource_posture.read_daemon_residency_skip',
        lambda config: None,
    )
    f = checks._residency_skip_finding(_cfg(tmp_path / 'index.db'))
    assert f.status == 'OK'
    assert f.name == 'build-residency'


def test_residency_skip_present_warns_with_note(monkeypatch, tmp_path):
    from daecore.doctor.checks import index as checks

    note = (
        'automatic index build deferred: this rebuild requires the exclusive '
        'offline maintenance path; run `daecore refresh` to perform it'
    )
    record = {
        'mode': 'offline-required',
        'recorded_at': datetime.now(UTC).isoformat(timespec='seconds'),
        'note': note,
    }
    monkeypatch.setattr(
        'daecore.operations.resource_posture.read_daemon_residency_skip',
        lambda config: record,
    )
    f = checks._residency_skip_finding(_cfg(tmp_path / 'index.db'))
    assert f.status == 'WARN'
    assert note in f.message


def test_residency_skip_reads_real_marker_under_home(monkeypatch, tmp_path):
    # End-to-end through the real tolerant reader: a marker written under
    # DAECORE_HOME/state is surfaced as WARN. Kills stubbing the reader wrong or
    # pointing the check at the wrong home-relative path.
    from daecore.doctor.checks import index as checks
    from daecore.operations.resource_posture import RESIDENCY_SKIP_FILENAME

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    state_dir = tmp_path / 'home' / 'state'
    state_dir.mkdir(parents=True)
    note = 'an automatic index rebuild was deferred to an operator refresh'
    (state_dir / RESIDENCY_SKIP_FILENAME).write_text(
        json.dumps({
            'note': note,
            'recorded_at': datetime.now(UTC).isoformat(timespec='seconds'),
            'mode': 'offline-required',
        }),
        encoding='utf-8',
    )
    f = checks._residency_skip_finding(_cfg(tmp_path / 'index.db'))
    assert f.status == 'WARN'
    assert note in f.message


# --------------------------------------------------------------------------
# residency-decision
# --------------------------------------------------------------------------
def test_residency_decision_no_index_skips(tmp_path):
    from daecore.doctor.checks import index as checks

    f = checks._residency_decision_finding(_cfg(tmp_path / 'missing.db'))
    assert f.status == 'SKIP'
    assert 'no index' in f.message


def test_residency_decision_no_meta_skips(tmp_path):
    from daecore.doctor.checks import index as checks

    db = _index_with_metas(tmp_path, {'indexed_at': '1'})  # index exists, no decision
    f = checks._residency_decision_finding(_cfg(db))
    assert f.status == 'SKIP'


def test_residency_decision_corrupt_meta_skips(tmp_path):
    from daecore.doctor.checks import index as checks

    db = _index_with_metas(tmp_path, {'residency_decision': '{nope'})
    f = checks._residency_decision_finding(_cfg(db))
    assert f.status == 'SKIP'


@pytest.mark.parametrize('mode', ['coresident', 'sequential', 'sequential-cpu-classifier'])
def test_residency_decision_healthy_mode_ok(tmp_path, mode):
    from daecore.doctor.checks import index as checks

    db = _index_with_metas(
        tmp_path, {'residency_decision': json.dumps({'mode': mode, 'rule': 'r'})}
    )
    f = checks._residency_decision_finding(_cfg(db))
    assert f.status == 'OK'
    assert mode in f.message


def test_residency_decision_sequential_without_pressure_is_ok(tmp_path):
    # mid_build is written on EVERY sequential build; a clean reprobe
    # (pressure: false) is a healthy sequential build, NOT a warning. Kills a
    # presence-only mid_build check that would WARN here.
    from daecore.doctor.checks import index as checks

    payload = json.dumps({
        'mode': 'sequential',
        'mid_build': {'pressure': False, 'embedder_fits': True, 'reprobe_vram_free_mb': 4096.0},
    })
    f = checks._residency_decision_finding(_cfg(_index_with_metas(tmp_path, {'residency_decision': payload})))
    assert f.status == 'OK'


def test_residency_decision_mid_build_pressure_warns(tmp_path):
    from daecore.doctor.checks import index as checks

    payload = json.dumps({
        'mode': 'sequential',
        'mid_build': {'pressure': True, 'embedder_fits': False, 'reprobe_vram_free_mb': 128.0},
    })
    f = checks._residency_decision_finding(_cfg(_index_with_metas(tmp_path, {'residency_decision': payload})))
    assert f.status == 'WARN'
    assert 'mid-build' in f.message.lower()


def test_residency_decision_embedder_fits_false_warns_even_without_pressure_flag(tmp_path):
    # Defensive: embedder_fits==False is a pressure signal on its own.
    from daecore.doctor.checks import index as checks

    payload = json.dumps({
        'mode': 'sequential',
        'mid_build': {'embedder_fits': False},
    })
    f = checks._residency_decision_finding(_cfg(_index_with_metas(tmp_path, {'residency_decision': payload})))
    assert f.status == 'WARN'


def test_residency_decision_offline_required_on_served_index_warns(tmp_path):
    # A served build should have run sequentially or under the offline fence —
    # offline-required recorded on a SERVED index is surprising, worth a look.
    from daecore.doctor.checks import index as checks

    payload = json.dumps({'mode': 'offline-required', 'rule': 'offline-vram-exhausted'})
    f = checks._residency_decision_finding(_cfg(_index_with_metas(tmp_path, {'residency_decision': payload})))
    assert f.status == 'WARN'
    assert 'offline-required' in f.message


def test_residency_decision_unreadable_index_skips_without_raising(monkeypatch, tmp_path):
    # Tolerance mutation: if the DB open raises and the exception is allowed to
    # escape, this test fails instead of degrading to SKIP.
    from daecore import storage
    from daecore.doctor.checks import index as checks

    db = _index_with_metas(tmp_path, {'residency_decision': json.dumps({'mode': 'coresident'})})

    def _boom(*_a, **_k):
        raise sqlite_boom()

    def sqlite_boom():
        return RuntimeError('index file is corrupt')

    monkeypatch.setattr(storage, 'open_db', _boom)
    f = checks._residency_decision_finding(_cfg(db))  # must not raise
    assert f.status == 'SKIP'


# --------------------------------------------------------------------------
# ingest-perf residency-mode attribution (optional enrichment)
# --------------------------------------------------------------------------
def test_ingest_perf_warn_names_recorded_residency_mode(tmp_path):
    from daecore.doctor.checks import index as checks

    metas = {
        'ingest_perf': json.dumps({
            'sig': 'gte|seq1024|dml|clf@x',
            'last': {'embed_ms': 514.0},
            'best': {'embed_ms': 64.0},
        }),
        'residency_decision': json.dumps({'mode': 'sequential', 'rule': 'sequential-fit'}),
    }
    f = checks._check_ingest_perf(_cfg(_index_with_metas(tmp_path, metas)))
    assert f.status == 'WARN'
    assert 'residency mode' in f.message
    assert 'sequential' in f.message


def test_ingest_perf_warn_unaffected_when_no_residency_meta(tmp_path):
    # Backward compatibility: an index without a residency_decision meta yields
    # the original WARN text with no attribution clause.
    from daecore.doctor.checks import index as checks

    metas = {
        'ingest_perf': json.dumps({
            'sig': 's',
            'last': {'embed_ms': 514.0},
            'best': {'embed_ms': 64.0},
        }),
    }
    f = checks._check_ingest_perf(_cfg(_index_with_metas(tmp_path, metas)))
    assert f.status == 'WARN'
    assert 'residency mode' not in f.message


# --------------------------------------------------------------------------
# merged build-residency row: registry + remediation wiring
# --------------------------------------------------------------------------
def test_merged_check_registered_and_resolves():
    from daecore.doctor import checks

    names = [n for n, _fn, _arg in checks.CHECK_REGISTRY]
    assert 'build-residency' in names
    assert 'residency-skip' not in names
    assert 'residency-decision' not in names
    assert checks.find_check('build-residency') is checks._check_build_residency


def test_merged_check_has_unfixable_remediation():
    from daecore.doctor import remediation

    entry = remediation.REMEDIATION_REGISTRY['build-residency']
    assert entry.tier is remediation.SafetyTier.UNFIXABLE
    assert entry.description
    assert entry.description != 'no remediation registered'
    # classify() must resolve the registered entry, not the UNFIXABLE default.
    assert remediation.classify('build-residency').description == entry.description
