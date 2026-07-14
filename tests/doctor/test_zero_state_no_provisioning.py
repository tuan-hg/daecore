"""Doctor must diagnose, not provision: zero-state homes stay untouched.

Constructing ``MemoryStore`` on a home with no store lazily creates the
encrypted store and seals key material (``.keystore/``), and the scope check
used to persist ``scope_state.json`` unconditionally — so a plain
``daecore doctor`` against a fresh home left it populated. These tests pin
the guard: with no store on disk, the stats read and the scope latch write
nothing; once a store exists, both behave as before.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

from daecore.doctor.checks._common import _store_on_disk
from daecore.doctor.checks.memory_store import (
    _check_memory_store_from_stats,
    _memory_stats,
)
from daecore.doctor.checks.scope import _check_scope_default, _scope_state_path
from daecore.paths import home


def _config(**kw):
    base = {'scope': SimpleNamespace(mode='relaxed', _auto_detected=False)}
    base.update(kw)
    return SimpleNamespace(**base)


def _home_entries() -> list[str]:
    root = home()
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir())


class TestZeroStateStaysEmpty:
    def test_store_probe_is_pure_and_false_on_empty_home(self):
        before = _home_entries()
        assert _store_on_disk(_config()) is False
        assert _home_entries() == before  # probing wrote nothing

    def test_memory_stats_do_not_provision_a_store(self):
        before = _home_entries()
        stats = _memory_stats(_config())
        assert stats['exists'] is False
        assert stats['status'] == 'OK'
        assert stats['records'] == 0
        assert _home_entries() == before  # no store.enc / .keystore created

    def test_zero_state_finding_is_ok_with_first_memory_hint(self):
        finding = _check_memory_store_from_stats(_memory_stats(_config()))
        assert finding.status == 'OK'
        assert 'no store yet' in finding.message
        assert 'daecore remember' in finding.message

    def test_scope_check_skips_and_writes_nothing_without_a_store(self):
        finding = _check_scope_default(_config())
        assert finding.status == 'SKIP'
        assert not _scope_state_path().exists()

    def test_keystore_probe_skips_and_mints_no_key_without_encrypted_store(self):
        # Resolving the keystore chain on first use CREATES and seals a
        # master key (.keystore/) — the check must skip before touching it.
        from daecore.doctor.checks.encryption import (
            _check_keychain_unreachable_at_startup,
        )
        finding = _check_keychain_unreachable_at_startup()
        assert finding.status == 'SKIP'
        assert not (home() / '.keystore').exists()


class TestProbeErrorIsNotAbsence:
    """A permissions/filesystem failure while probing a REAL store must reach
    the operator as a diagnosable state — never masquerade as a healthy
    zero-state home that silently skips every store-gated check."""

    def test_store_presence_reports_error_not_absent(self, monkeypatch):
        from daecore import paths

        def _boom(root):
            raise PermissionError('ACL denied')

        monkeypatch.setattr(paths, 'memory_store_present', _boom)
        state, detail = paths.store_presence(None)
        assert state == 'error'
        assert 'PermissionError' in detail
        # Planners stay conservative: never act on a store they cannot read.
        assert paths.store_on_disk(None) is False

    def test_memory_stats_fail_on_probe_error(self, monkeypatch):
        import daecore.doctor.checks.memory_store as ms
        monkeypatch.setattr(
            ms, '_store_presence', lambda c: ('error', 'PermissionError: denied'),
        )
        stats = _memory_stats(_config())
        assert stats['status'] == 'FAIL'
        assert any('could not be determined' in issue for issue in stats['issues'])

    def test_scope_check_skips_naming_the_probe_error(self, monkeypatch):
        import daecore.doctor.checks.scope as scope_mod
        monkeypatch.setattr(
            scope_mod, '_store_presence',
            lambda c: ('error', 'PermissionError: denied'),
        )
        finding = _check_scope_default(_config())
        assert finding.status == 'SKIP'
        assert 'could not be determined' in finding.message
        assert 'memory-store' in finding.message  # points at the owning FAIL
        assert not _scope_state_path().exists()   # still writes nothing

    def test_rekey_checks_skip_naming_the_probe_error(self, monkeypatch):
        import daecore.doctor.checks.encryption as enc
        monkeypatch.setattr(
            enc, '_store_presence',
            lambda c: ('error', 'PermissionError: denied'),
        )
        pending = enc._check_content_rekey_pending(_config())
        integrity = enc._check_content_rekey_integrity(_config())
        assert pending.status == 'SKIP'
        assert integrity.status == 'SKIP'
        assert 'could not be determined' in pending.message
        assert 'could not be determined' in integrity.message


class TestLatchingStartsWithTheStore:
    def _create_store_marker(self):
        # The shared truth-set (paths.memory_store_dirs) recognizes
        # projects/<id>/store.enc by pure path probing — content irrelevant.
        store_dir = home() / 'projects' / 'default'
        store_dir.mkdir(parents=True)
        (store_dir / 'store.enc').write_bytes(b'')

    def test_scope_latch_persists_once_a_store_exists(self):
        self._create_store_marker()
        finding = _check_scope_default(_config())
        assert finding.status == 'OK'
        assert _scope_state_path().exists()  # baseline recorded from now on

    def test_scope_latch_does_not_rewrite_an_unchanged_baseline(self):
        self._create_store_marker()
        _check_scope_default(_config())
        path = _scope_state_path()
        old_ns = 1_600_000_000_000_000_000
        os.utime(path, ns=(old_ns, old_ns))

        finding = _check_scope_default(_config())

        assert finding.status == 'OK'
        assert path.stat().st_mtime_ns == old_ns

    def test_transition_info_still_fires_after_baseline(self):
        self._create_store_marker()
        _check_scope_default(_config())  # records the relaxed baseline
        strict = _config(
            scope=SimpleNamespace(mode='strict', _auto_detected=True))
        finding = _check_scope_default(strict)
        assert finding.status == 'INFO'
        assert 'strict' in finding.message


class TestDriftDetectionProvisionsNothing:
    """Boot-time drift detection diagnoses, never provisions. On a fresh /
    uninstalled home there is nothing installed to have drifted, so a
    detection pass must create no store, no key material, and not even the
    snapshot file — the same zero-entries invariant doctor holds."""

    def _fresh_config(self, tmp_path):
        return SimpleNamespace(
            index_path=tmp_path / 'index.db',
            memory_root=None,
            scope=SimpleNamespace(mode='relaxed', _auto_detected=False),
        )

    def test_cli_preamble_capture_writes_nothing_on_fresh_home(self, tmp_path, monkeypatch):
        from daecore.daemon import drift_state
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        result = drift_state.capture_cli_preamble(self._fresh_config(tmp_path), environ={})
        assert result is None
        assert list(tmp_path.iterdir()) == []

    def test_daemon_full_capture_writes_nothing_on_fresh_home(self, tmp_path, monkeypatch):
        from daecore.daemon import drift_state
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        result = drift_state.capture(
            self._fresh_config(tmp_path), source='daemon', include_store_axis=True, environ={},
        )
        assert result is None
        assert list(tmp_path.iterdir()) == []
