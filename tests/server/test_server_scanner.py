"""Tests for scanner provenance markers set by server.remember().

Covers IDR-001 semantics:
  - ImportError  -> _daecore_scanner_unavailable=True  (record admitted UNSCANNED)
  - scan match   -> _daecore_scanner_flagged=True
  - scan clean   -> neither marker set
  - other Exception -> _daecore_scanner_flagged=True (fail-closed)

The canonical store is intercepted at the ``_get_memory_store`` boundary so
tests can inspect the exact scanner verdict committed by the synchronous write
path without touching the operator's store.
"""
from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


# ---------------------------------------------------------------------------
# Sentinel for "key was absent from sys.modules"
# ---------------------------------------------------------------------------

_MISSING = object()


# ---------------------------------------------------------------------------
# Shared fake canonical store
# ---------------------------------------------------------------------------

class _CapturingStore:
    """Minimal stand-in for MemoryStore; capture remember keyword arguments."""

    def __init__(self):
        self.calls: list[dict] = []
        self.backend_kind = 'sqlcipher'

    def remember(self, content: str, **kwargs):
        from daecore.memory.engine import RememberDisposition, RememberWriteResult

        self.calls.append({'content': content, **kwargs})
        metadata = {}
        if kwargs.get('scanner_flagged'):
            metadata['scanner_flagged'] = True
        if kwargs.get('scanner_unavailable'):
            metadata['scanner_unavailable'] = True
        record = types.SimpleNamespace(
            id='mem_scanner_test',
            attention=types.SimpleNamespace(value='candidate'),
            content_types=['observation'],
            facet_posteriors=None,
            classifier_version=None,
            tau_version=None,
            metadata=metadata,
        )
        if kwargs.get('_return_result'):
            return RememberWriteResult(
                record=record,
                disposition=RememberDisposition.CREATED,
            )
        return record


def _install_fake_store(server):
    """Replace server._get_memory_store with one returning a capturing stub.

    Returns (fake_store, original_fn). Caller must call ``_restore_store`` in
    a finally block to avoid leaking the patch across tests.
    """
    fake_store = _CapturingStore()
    server._state._memory_store = None

    original_get = server._get_memory_store

    def _fake_get():
        return fake_store

    server._get_memory_store = _fake_get
    return fake_store, original_get


def _restore_store(server, original):
    server._get_memory_store = original
    server._state._memory_store = None


# ---------------------------------------------------------------------------
# Helper: block / unblock the scanner module via sys.modules
# ---------------------------------------------------------------------------

def _block_scanner_import():
    """Setting sys.modules[key]=None makes 'from ... import ...' raise ImportError."""
    key = "daecore.security.scanner"
    prev = sys.modules.get(key, _MISSING)
    sys.modules[key] = None  # type: ignore[assignment]
    return key, prev


def _unblock_scanner_import(key, prev):
    if prev is _MISSING:
        sys.modules.pop(key, None)
    else:
        sys.modules[key] = prev


# ---------------------------------------------------------------------------
# Test class
# ---------------------------------------------------------------------------

class ScannerProvenanceMarkerTests(unittest.TestCase):
    """IDR-001: remember() must stamp provenance markers on scanner outcomes."""

    def setUp(self):
        self.server, _ = _load_server_with_config(_BASIC_TOML)

    # ------------------------------------------------------------------
    # 1. ImportError -> _daecore_scanner_unavailable=True, NOT flagged
    # ------------------------------------------------------------------

    def test_remember_marks_unavailable_when_scanner_missing(self):
        """ImportError on scanner import sets _daecore_scanner_unavailable=True.

        This was the bug: previously ImportError silently passed, leaving the
        canonical record with no marker. Operators could not distinguish unscanned
        records from scanned-clean records after the fact.
        """
        key, prev = _block_scanner_import()
        fake_store, orig = _install_fake_store(self.server)
        try:
            result = self.server.remember(
                content="observation that bypasses scanner",
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_store(self.server, orig)

        self.assertIn("Stored `mem_", result, "remember() must return success")
        self.assertEqual(len(fake_store.calls), 1)
        record = fake_store.calls[0]

        self.assertTrue(
            record.get("scanner_unavailable"),
            "scanner_unavailable must be True when scanner ImportError",
        )
        self.assertFalse(record["scanner_flagged"])

    # ------------------------------------------------------------------
    # 2. Scanner present, content clean -> neither marker set
    # ------------------------------------------------------------------

    def test_remember_clean_content_no_markers(self):
        """Scanned-clean record carries neither marker.

        Pins that a successful scan with no pattern match does not pollute
        records with spurious flags.
        """
        key = "daecore.security.scanner"
        prev = sys.modules.get(key, _MISSING)

        clean_result = types.SimpleNamespace(flagged=False)
        stub_mod = types.ModuleType(key)
        stub_mod.scan_content = lambda _content: clean_result
        sys.modules[key] = stub_mod

        fake_store, orig = _install_fake_store(self.server)
        try:
            result = self.server.remember(
                content="safe benign observation",
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_store(self.server, orig)

        self.assertIn("Stored `mem_", result)
        self.assertEqual(len(fake_store.calls), 1)
        record = fake_store.calls[0]

        self.assertFalse(record["scanner_flagged"])
        self.assertFalse(record["scanner_unavailable"])

    # ------------------------------------------------------------------
    # 3. Scanner present, content flagged -> _daecore_scanner_flagged=True
    # ------------------------------------------------------------------

    def test_remember_flagged_content_sets_scanner_flagged(self):
        """Scanner match sets _daecore_scanner_flagged=True, not unavailable."""
        key = "daecore.security.scanner"
        prev = sys.modules.get(key, _MISSING)

        flagged_result = types.SimpleNamespace(flagged=True)
        stub_mod = types.ModuleType(key)
        stub_mod.scan_content = lambda _content: flagged_result
        sys.modules[key] = stub_mod

        fake_store, orig = _install_fake_store(self.server)
        try:
            result = self.server.remember(
                content="suspicious content with a pattern hit",
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_store(self.server, orig)

        self.assertIn("Stored `mem_", result)
        self.assertEqual(len(fake_store.calls), 1)
        record = fake_store.calls[0]

        self.assertTrue(
            record.get("scanner_flagged"),
            "scanner_flagged must be True when scanner matched",
        )
        self.assertFalse(record["scanner_unavailable"])

    # ------------------------------------------------------------------
    # 4. Unexpected Exception -> _daecore_scanner_flagged=True (fail-closed)
    # ------------------------------------------------------------------

    def test_remember_unexpected_scan_exception_sets_flagged(self):
        """Non-ImportError exception from scan_content sets _daecore_scanner_flagged.

        Ensures the fail-closed branch still works: any unexpected runtime
        error in the scanner is treated conservatively so the record is
        flagged for review rather than silently admitted.
        """
        key = "daecore.security.scanner"
        prev = sys.modules.get(key, _MISSING)

        def _raise(_content):
            raise RuntimeError("unexpected scanner crash")

        stub_mod = types.ModuleType(key)
        stub_mod.scan_content = _raise
        sys.modules[key] = stub_mod

        fake_store, orig = _install_fake_store(self.server)
        try:
            result = self.server.remember(
                content="content where scanner crashes",
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_store(self.server, orig)

        self.assertIn("Stored `mem_", result)
        self.assertEqual(len(fake_store.calls), 1)
        record = fake_store.calls[0]

        self.assertTrue(
            record.get("scanner_flagged"),
            "scanner_flagged must be True on unexpected scan exception",
        )
        self.assertFalse(record["scanner_unavailable"])

    # ------------------------------------------------------------------
    # 5. Markers are mutually exclusive across all outcomes
    # ------------------------------------------------------------------

    def test_flagged_and_unavailable_are_never_both_set(self):
        """The two markers are mutually exclusive across all scan outcomes."""
        key = "daecore.security.scanner"

        clean_stub = types.ModuleType(key)
        clean_stub.scan_content = lambda _: types.SimpleNamespace(flagged=False)

        flagged_stub = types.ModuleType(key)
        flagged_stub.scan_content = lambda _: types.SimpleNamespace(flagged=True)

        scenarios = [
            ("ImportError", None),     # None in sys.modules -> ImportError
            ("clean", clean_stub),
            ("flagged", flagged_stub),
        ]

        for desc, stub in scenarios:
            with self.subTest(scenario=desc):
                prev = sys.modules.get(key, _MISSING)
                sys.modules[key] = stub  # type: ignore[assignment]

                fake_store, orig = _install_fake_store(self.server)
                try:
                    self.server.remember(
                        content=f"content for {desc} scenario",
                        ctx=None,
                    )
                finally:
                    _unblock_scanner_import(key, prev)
                    _restore_store(self.server, orig)

                self.assertEqual(len(fake_store.calls), 1)
                record = fake_store.calls[0]
                both = (
                    bool(record.get("scanner_flagged"))
                    and bool(record.get("scanner_unavailable"))
                )
                self.assertFalse(
                    both,
                    f"Both markers set simultaneously in scenario={desc!r}: {record}",
                )


if __name__ == "__main__":
    unittest.main()
