"""Doctor scanner-surface tests — pins the three-state contract for
_doctor_check_scanner_flagged() and the _count_unavailable_records() helper.

States under test:
  OK   — scanner imports, zero flagged + zero unavailable on disk
  WARN — scanner imports but counts > 0 (combined breakdown in message)
  WARN — scanner ImportError at check time (not SKIP)
"""
from __future__ import annotations

import json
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
# _count_unavailable_records — top-level marker
# ---------------------------------------------------------------------------

class CountUnavailableTopLevelTests:
    """_count_unavailable_records() reads the top-level _daecore_scanner_unavailable flag."""

    def test_counts_unscanned_records_top_level_marker(self, tmp_path, monkeypatch):
        """A record with top-level _daecore_scanner_unavailable=True is counted."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', 'content': 'clean'}) + '\n'
            + json.dumps({'id': 'b', 'content': 'unscanned',
                          '_daecore_scanner_unavailable': True}) + '\n',
            encoding='utf-8',
        )

        from daecore.setup.install import _count_unavailable_records
        assert _count_unavailable_records() == 1

    def test_clean_records_not_counted(self, tmp_path, monkeypatch):
        """Records without the unavailable marker are not counted."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', 'content': 'clean'}) + '\n'
            + json.dumps({'id': 'b', 'content': 'also clean',
                          '_daecore_scanner_flagged': True}) + '\n',
            encoding='utf-8',
        )

        from daecore.setup.install import _count_unavailable_records
        assert _count_unavailable_records() == 0

    def test_missing_records_file_returns_zero(self, tmp_path, monkeypatch):
        """When records.jsonl does not exist, returns 0."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        from daecore.setup.install import _count_unavailable_records
        assert _count_unavailable_records() == 0


# ---------------------------------------------------------------------------
# _count_unavailable_records — metadata marker (durable form after drain)
# ---------------------------------------------------------------------------

class CountUnavailableMetadataTests:
    """_count_unavailable_records() reads the metadata.scanner_unavailable durable form."""

    def test_counts_unscanned_records_metadata_marker(self, tmp_path, monkeypatch):
        """A record with metadata.scanner_unavailable=True is counted."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', 'content': 'clean'}) + '\n'
            + json.dumps({'id': 'b', 'content': 'drained-unscanned',
                          'metadata': {'scanner_unavailable': True}}) + '\n',
            encoding='utf-8',
        )

        from daecore.setup.install import _count_unavailable_records
        assert _count_unavailable_records() == 1

    def test_both_markers_in_same_file_counted(self, tmp_path, monkeypatch):
        """Top-level and metadata markers are counted separately without double-counting."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            # top-level marker
            json.dumps({'id': 'a', '_daecore_scanner_unavailable': True}) + '\n'
            # metadata marker
            + json.dumps({'id': 'b', 'metadata': {'scanner_unavailable': True}}) + '\n'
            # clean
            + json.dumps({'id': 'c', 'content': 'clean'}) + '\n',
            encoding='utf-8',
        )

        from daecore.setup.install import _count_unavailable_records
        assert _count_unavailable_records() == 2

    def test_false_value_not_counted(self, tmp_path, monkeypatch):
        """metadata.scanner_unavailable=False is not counted."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', 'metadata': {'scanner_unavailable': False}}) + '\n',
            encoding='utf-8',
        )

        from daecore.setup.install import _count_unavailable_records
        assert _count_unavailable_records() == 0


def test_scanner_counts_read_the_encrypted_canonical_store(tmp_path, monkeypatch):
    from daecore.memory import MemoryStore
    from daecore.security.sqlcipher_keystore import KeystoreBackend, KeystoreVerdict

    home = tmp_path / 'home'
    home.mkdir()
    (home / '.daecore_ecs_enabled').touch()
    config = SimpleNamespace(
        repo_root=tmp_path / 'repo',
        memory_root=home / 'memory',
        security=SimpleNamespace(encrypt_at_rest=True),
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
    store.remember('flagged encrypted memory', scanner_flagged=True)
    store.remember('unscanned encrypted memory', scanner_unavailable=True)

    from daecore.setup.install import _count_flagged_records, _count_unavailable_records

    assert _count_flagged_records() == 1
    assert _count_unavailable_records() == 1


# ---------------------------------------------------------------------------
# State A: OK — scanner present, zero counts
# ---------------------------------------------------------------------------

class DoctorScannerOkTests:
    """_doctor_check_scanner_flagged returns OK when scanner is present and all counts zero."""

    def test_doctor_ok_when_scanner_present_and_clean(self, tmp_path, monkeypatch):
        """OK is returned when scanner imports and no flagged/unavailable records exist."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        # Write a clean records.jsonl with no markers.
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', 'content': 'normal memory'}) + '\n',
            encoding='utf-8',
        )
        # Use a fresh home with no quarantine so tombstone count is also 0.
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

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
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', '_daecore_scanner_flagged': True}) + '\n',
            encoding='utf-8',
        )

        from daecore.doctor.checks import _check_scanner_flagged as _doctor_check_scanner_flagged
        _finding_4 = _doctor_check_scanner_flagged()
        name, status, msg = _finding_4.name, _finding_4.status, _finding_4.message
        assert name == 'scanner-flagged'
        assert status == 'WARN'
        assert '1' in msg

    def test_doctor_warn_with_unavailable_count(self, tmp_path, monkeypatch):
        """WARN is returned with unavailable count when records carry the unavailable marker."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'b', '_daecore_scanner_unavailable': True}) + '\n',
            encoding='utf-8',
        )

        from daecore.doctor.checks import _check_scanner_flagged as _doctor_check_scanner_flagged
        _finding_5 = _doctor_check_scanner_flagged()
        name, status, msg = _finding_5.name, _finding_5.status, _finding_5.message
        assert name == 'scanner-flagged'
        assert status == 'WARN'
        assert '1' in msg

    def test_doctor_warn_with_combined_counts(self, tmp_path, monkeypatch):
        """WARN message contains both flagged and unavailable counts when both > 0."""
        monkeypatch.setenv('DAECORE_MEMORY_HOME', str(tmp_path))
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        records = tmp_path / 'records.jsonl'
        records.write_text(
            json.dumps({'id': 'a', '_daecore_scanner_flagged': True}) + '\n'
            + json.dumps({'id': 'b', '_daecore_scanner_unavailable': True}) + '\n',
            encoding='utf-8',
        )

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
