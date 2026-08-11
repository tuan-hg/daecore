"""Doctor scanner-surface tests — pins the three-state contract for
_doctor_check_scanner_flagged() and the _count_unavailable_records() helper.

States under test:
  OK   — scanner imports, zero flagged + zero unavailable on disk
  WARN — scanner imports but counts > 0 (combined breakdown in message)
  WARN — scanner ImportError at check time (not SKIP)
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

# ---------------------------------------------------------------------------
# State C: ImportError at check time → WARN, not SKIP
# ---------------------------------------------------------------------------

class DoctorScannerImportErrorTests:
    """_doctor_check_scanner_flagged returns WARN (not SKIP) when scanner module absent."""

    def test_doctor_scanner_unavailable_returns_warn_not_skip(self, monkeypatch):
        """When scanner cannot be imported, status is WARN and message mentions unavailable."""
        # Block the scanner module so the import inside the check raises ImportError.
        monkeypatch.setitem(sys.modules, 'daecore.security.scanner', None)
        # Also block the sub-imports the scanner module itself does (belt+suspenders).
        monkeypatch.setitem(sys.modules, 'daecore.security', None)

        # Re-import the check function fresh so it sees the patched sys.modules.
        import importlib

        import daecore.doctor.checks as checks_mod
        importlib.reload(checks_mod)

        _finding_1 = checks_mod._check_scanner_flagged()
        name, status, msg = _finding_1.name, _finding_1.status, _finding_1.message
        assert name == 'scanner-flagged'
        assert status == 'WARN', f'Expected WARN, got {status!r}'
        assert 'unavailable' in msg.lower() or 'unscanned' in msg.lower(), (
            f'Message should mention unavailable/unscanned; got: {msg!r}'
        )

    def test_doctor_scanner_unavailable_does_not_return_skip(self, monkeypatch):
        """SKIP is the old behaviour — verify it is no longer returned."""
        monkeypatch.setitem(sys.modules, 'daecore.security.scanner', None)
        monkeypatch.setitem(sys.modules, 'daecore.security', None)

        import importlib

        import daecore.doctor.checks as checks_mod
        importlib.reload(checks_mod)

        _finding_2 = checks_mod._check_scanner_flagged()
        _, status, _ = _finding_2.name, _finding_2.status, _finding_2.message
        assert status != 'SKIP', 'SKIP is no longer valid for scanner ImportError'


# ---------------------------------------------------------------------------
# Record safety counts — read from the encrypted canonical store
# ---------------------------------------------------------------------------


def _seed_encrypted_scan_store(tmp_path, monkeypatch, *, flagged=0, unavailable=0):
    """Provision an isolated encrypted store carrying scanner-marked records."""
    from daecore.memory.store import MemoryStore
    from daecore.security.sqlcipher_keystore import KeystoreBackend, KeystoreVerdict

    home = tmp_path / 'home'
    home.mkdir(exist_ok=True)
    config = SimpleNamespace(
        repo_root=tmp_path / 'repo',
        memory_root=home / 'memory',
    )
    monkeypatch.delenv('DAECORE_MEMORY_HOME', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    monkeypatch.setattr(
        'daecore.security.sqlcipher_keystore.resolve_key',
        lambda **_kwargs: KeystoreVerdict(
            backend=KeystoreBackend.OS_KEYCHAIN,
            key=b's' * 32,
        ),
    )
    store = MemoryStore(config)
    try:
        store.remember('one clean memory to anchor the store')
        for n in range(flagged):
            store.remember(f'flagged encrypted memory {n}', scanner_flagged=True)
        for n in range(unavailable):
            store.remember(f'unscanned encrypted memory {n}', scanner_unavailable=True)
    finally:
        store.backend.close()
    return config


def test_scanner_counts_read_the_encrypted_canonical_store(tmp_path, monkeypatch):
    _seed_encrypted_scan_store(tmp_path, monkeypatch, flagged=1, unavailable=1)

    from daecore.setup.install import _count_flagged_records, _count_unavailable_records

    assert _count_flagged_records() == 1
    assert _count_unavailable_records() == 1


def test_scanner_counts_ignore_unmarked_and_false_markers(tmp_path, monkeypatch):
    _seed_encrypted_scan_store(tmp_path, monkeypatch)

    from daecore.setup.install import _count_flagged_records, _count_unavailable_records

    assert _count_flagged_records() == 0
    assert _count_unavailable_records() == 0


def test_scanner_counts_zero_when_no_store_exists(tmp_path, monkeypatch):
    monkeypatch.delenv('DAECORE_MEMORY_HOME', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    from daecore.setup.install import _count_unavailable_records
    assert _count_unavailable_records() == 0


# ---------------------------------------------------------------------------
# State A: OK — scanner present, zero counts
# ---------------------------------------------------------------------------

class DoctorScannerOkTests:
    """_doctor_check_scanner_flagged returns OK when scanner is present and all counts zero."""

    def test_doctor_ok_when_scanner_present_and_clean(self, tmp_path, monkeypatch):
        """OK is returned when scanner imports and no flagged/unavailable records exist."""
        # A clean encrypted store; the fresh home has no quarantine either,
        # so the tombstone count is also 0.
        _seed_encrypted_scan_store(tmp_path, monkeypatch)

        from daecore.doctor.checks import _check_scanner_flagged as _doctor_check_scanner_flagged
        _finding_3 = _doctor_check_scanner_flagged()
        name, status, msg = _finding_3.name, _finding_3.status, _finding_3.message
        assert name == 'scanner-flagged'
        assert status == 'OK', f'Expected OK when clean, got {status!r}: {msg}'
        assert 'flagged' in msg.lower() or 'unscanned' in msg.lower() or 'tombstone' in msg.lower()


# ---------------------------------------------------------------------------
# State B: WARN — scanner present, combined counts > 0
# ---------------------------------------------------------------------------

class DoctorScannerWarnCombinedTests:
    """_doctor_check_scanner_flagged returns WARN with both counts when any > 0."""

    def test_doctor_warn_with_flagged_count(self, tmp_path, monkeypatch):
        """WARN is returned with flagged count when records carry the flagged marker."""
        _seed_encrypted_scan_store(tmp_path, monkeypatch, flagged=1)

        from daecore.doctor.checks import _check_scanner_flagged as _doctor_check_scanner_flagged
        _finding_4 = _doctor_check_scanner_flagged()
        name, status, msg = _finding_4.name, _finding_4.status, _finding_4.message
        assert name == 'scanner-flagged'
        assert status == 'WARN'
        assert '1' in msg

    def test_doctor_warn_with_unavailable_count(self, tmp_path, monkeypatch):
        """WARN is returned with unavailable count when records carry the unavailable marker."""
        _seed_encrypted_scan_store(tmp_path, monkeypatch, unavailable=1)

        from daecore.doctor.checks import _check_scanner_flagged as _doctor_check_scanner_flagged
        _finding_5 = _doctor_check_scanner_flagged()
        name, status, msg = _finding_5.name, _finding_5.status, _finding_5.message
        assert name == 'scanner-flagged'
        assert status == 'WARN'
        assert '1' in msg

    def test_doctor_warn_with_combined_counts(self, tmp_path, monkeypatch):
        """WARN message contains both flagged and unavailable counts when both > 0."""
        _seed_encrypted_scan_store(tmp_path, monkeypatch, flagged=1, unavailable=1)

        from daecore.doctor.checks import _check_scanner_flagged as _doctor_check_scanner_flagged
        _finding_6 = _doctor_check_scanner_flagged()
        name, status, msg = _finding_6.name, _finding_6.status, _finding_6.message
        assert name == 'scanner-flagged'
        assert status == 'WARN'
        # Both counts must appear in the message.
        assert 'flagged remembered record' in msg
        assert 'unscanned record' in msg
        # Both are count=1 in this fixture.
        assert msg.count('1 ') >= 2 or ('1 flagged' in msg and '1 unscanned' in msg)
