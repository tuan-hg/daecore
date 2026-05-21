"""SRV-007 — flag_conflict + resolve_conflict field-validation (A1.7).

Pins the exact error strings returned for each invalid-input case so
regressions are caught immediately at the boundary, not buried inside
broader integration tests.
"""
import os
import sys
import types
import tempfile
import unittest
from pathlib import Path

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


def _temp_cfg(td: str):
    return types.SimpleNamespace(repo_root=Path(td))


# ---------------------------------------------------------------------------
# ConflictToolValidationTests
# ---------------------------------------------------------------------------

class ConflictToolValidationTests(unittest.TestCase):
    """Granular field-validation pins for flag_conflict and resolve_conflict.

    Each test targets a single rejection path and asserts the exact error
    string returned by the production function so regressions are
    immediately visible (not masked by a broad 'ERROR in body' check).
    """

    # ------------------------------------------------------------------
    # flag_conflict — empty / missing field rejections
    # ------------------------------------------------------------------

    def test_flag_conflict_rejects_empty_memory_record_id(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.flag_conflict(
            memory_record_id='',
            canonical_chunk_id='canonical.md::chunk-1',
            note='Some valid note.',
        )
        self.assertIn('ERROR', result)
        self.assertIn('memory_record_id', result)
        self.assertIn('non-empty string', result)

    def test_flag_conflict_empty_memory_record_id_exact_message(self):
        """Pin the exact error string; catches silent message renames."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.flag_conflict(
            memory_record_id='',
            canonical_chunk_id='c',
            note='n',
        )
        self.assertEqual(result, 'ERROR: memory_record_id must be a non-empty string.')

    def test_flag_conflict_rejects_empty_canonical_chunk_id(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.flag_conflict(
            memory_record_id='mem_abc123',
            canonical_chunk_id='',
            note='Some valid note.',
        )
        self.assertIn('ERROR', result)
        self.assertIn('canonical_chunk_id', result)
        self.assertIn('non-empty string', result)

    def test_flag_conflict_empty_canonical_chunk_id_exact_message(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.flag_conflict(
            memory_record_id='m',
            canonical_chunk_id='',
            note='n',
        )
        self.assertEqual(result, 'ERROR: canonical_chunk_id must be a non-empty string.')

    def test_flag_conflict_rejects_empty_note(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.flag_conflict(
            memory_record_id='mem_abc123',
            canonical_chunk_id='canonical.md::chunk-1',
            note='',
        )
        self.assertIn('ERROR', result)
        self.assertIn('note', result)
        self.assertIn('non-empty string', result)

    def test_flag_conflict_empty_note_exact_message(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.flag_conflict(
            memory_record_id='m',
            canonical_chunk_id='c',
            note='',
        )
        self.assertEqual(
            result,
            'ERROR: note must be a non-empty string explaining the conflict.',
        )

    def test_flag_conflict_validation_is_ordered_memory_record_id_first(self):
        """When all three fields are empty, memory_record_id is caught first."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        result = server.flag_conflict(
            memory_record_id='',
            canonical_chunk_id='',
            note='',
        )
        self.assertIn('memory_record_id', result)

    # ------------------------------------------------------------------
    # resolve_conflict — invalid resolution value
    # ------------------------------------------------------------------

    def test_resolve_conflict_rejects_unrecognised_resolution(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.resolve_conflict(
                memory_record_id='mem_any',
                resolution='made_up_resolution',
                note='some note',
            )
        self.assertIn('ERROR', result)
        self.assertIn('made_up_resolution', result)

    def test_resolve_conflict_invalid_resolution_exact_format(self):
        """Error must name the offending value and list the valid options."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.resolve_conflict(
                memory_record_id='m',
                resolution='bogus',
                note='n',
            )
        # Exact substrings from production error template:
        # f"ERROR: resolution must be one of {list(_VALID_RESOLUTIONS)}, got {resolution!r}."
        self.assertIn('ERROR', result)
        self.assertIn('resolution must be one of', result)
        self.assertIn("'bogus'", result)

    def test_resolve_conflict_each_valid_resolution_does_not_error_on_validation(self):
        """canonical_stale / memory_outdated / both_valid must pass validation gate.

        They will still return ERROR if the record is not found — that is
        expected and tested separately. This test asserts the error is the
        'not found' error, NOT the 'invalid resolution' error.
        """
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            for valid_res in ('canonical_stale', 'memory_outdated', 'both_valid'):
                with self.subTest(resolution=valid_res):
                    result = server.resolve_conflict(
                        memory_record_id='mem_nonexistent',
                        resolution=valid_res,
                        note='some note',
                    )
                    # Must NOT hit the 'invalid resolution' branch.
                    self.assertNotIn('resolution must be one of', result)
                    # It should hit the 'not found' branch instead.
                    self.assertIn('not found', result)

    def test_resolve_conflict_empty_resolution_returns_error(self):
        """Empty string is also an invalid resolution (caught before the set-check)."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.resolve_conflict(
                memory_record_id='m',
                resolution='',
                note='n',
            )
        self.assertIn('ERROR', result)
        self.assertIn('resolution', result)

    # ------------------------------------------------------------------
    # resolve_conflict — record not found
    # ------------------------------------------------------------------

    def test_resolve_conflict_rejects_nonexistent_memory_record_id(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.resolve_conflict(
                memory_record_id='mem_does_not_exist',
                resolution='canonical_stale',
                note='some note',
            )
        self.assertIn('ERROR', result)
        self.assertIn('not found', result)
        self.assertIn('mem_does_not_exist', result)

    def test_resolve_conflict_not_found_exact_format(self):
        """Pin the exact not-found message format."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.resolve_conflict(
                memory_record_id='mem_phantom',
                resolution='both_valid',
                note='n',
            )
        # Production: f"ERROR: memory record {memory_record_id!r} not found."
        self.assertEqual(result, "ERROR: memory record 'mem_phantom' not found.")

    def test_resolve_conflict_validation_fires_before_store_lookup(self):
        """Invalid resolution must be rejected before the store is consulted.

        With a nonexistent store path the invalid-resolution error must still
        surface (not a storage / IO error).
        """
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = _temp_cfg(td)
            result = server.resolve_conflict(
                memory_record_id='mem_anything',
                resolution='totally_wrong',
                note='n',
            )
        self.assertIn('resolution must be one of', result)
        self.assertNotIn('not found', result)


if __name__ == '__main__':
    unittest.main()
