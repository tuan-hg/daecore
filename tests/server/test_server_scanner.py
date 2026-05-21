"""Tests for scanner provenance markers set by server.remember().

Covers IDR-001 semantics:
  - ImportError  -> _daecore_scanner_unavailable=True  (record admitted UNSCANNED)
  - scan match   -> _daecore_scanner_flagged=True
  - scan clean   -> neither marker set
  - other Exception -> _daecore_scanner_flagged=True (fail-closed)

The write-queue is intercepted at the _get_write_queue boundary so tests
never touch disk and do not need a live drainer thread.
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
    _stub_deps,
    _load_server_with_config,
    _BASIC_TOML,
)

_stub_deps()


# ---------------------------------------------------------------------------
# Sentinel for "key was absent from sys.modules"
# ---------------------------------------------------------------------------

_MISSING = object()


# ---------------------------------------------------------------------------
# Shared fake write-queue
# ---------------------------------------------------------------------------

class _CapturingWriteQueue:
    """Minimal stand-in for WriteQueue; captures the dict passed to write()."""

    def __init__(self):
        self.written: list[dict] = []

    def write(self, record: dict) -> None:
        self.written.append(dict(record))


def _install_fake_wq(server):
    """Replace server._get_write_queue with one returning a capturing stub.

    Returns (fake_wq, original_fn). Caller must call _restore_get_wq() in
    a finally block to avoid leaking the patch across tests.
    """
    fake_wq = _CapturingWriteQueue()
    server._state._write_queue = None

    original_get = server._get_write_queue

    def _fake_get():
        return fake_wq

    server._get_write_queue = _fake_get
    return fake_wq, original_get


def _restore_get_wq(server, original):
    server._get_write_queue = original
    server._state._write_queue = None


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
        WAL record with no marker.  Operators could not distinguish unscanned
        records from scanned-clean records after the fact.
        """
        key, prev = _block_scanner_import()
        fake_wq, orig = _install_fake_wq(self.server)
        try:
            result = self.server.remember(
                content="observation that bypasses scanner",
                types=["observation"],
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_get_wq(self.server, orig)

        self.assertIn("Stored memory", result, "remember() must return success")
        self.assertEqual(len(fake_wq.written), 1)
        record = fake_wq.written[0]

        self.assertTrue(
            record.get("_daecore_scanner_unavailable"),
            "_daecore_scanner_unavailable must be True when scanner ImportError",
        )
        self.assertNotIn(
            "_daecore_scanner_flagged",
            record,
            "_daecore_scanner_flagged must NOT be set on ImportError "
            "(distinct semantics: flagged=scanner ran+matched; "
            "unavailable=scanner did not run)",
        )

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

        fake_wq, orig = _install_fake_wq(self.server)
        try:
            result = self.server.remember(
                content="safe benign observation",
                types=["observation"],
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_get_wq(self.server, orig)

        self.assertIn("Stored memory", result)
        self.assertEqual(len(fake_wq.written), 1)
        record = fake_wq.written[0]

        self.assertNotIn(
            "_daecore_scanner_flagged",
            record,
            "Clean scan must NOT set _daecore_scanner_flagged",
        )
        self.assertNotIn(
            "_daecore_scanner_unavailable",
            record,
            "Clean scan must NOT set _daecore_scanner_unavailable",
        )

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

        fake_wq, orig = _install_fake_wq(self.server)
        try:
            result = self.server.remember(
                content="suspicious content with a pattern hit",
                types=["observation"],
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_get_wq(self.server, orig)

        self.assertIn("Stored memory", result)
        self.assertEqual(len(fake_wq.written), 1)
        record = fake_wq.written[0]

        self.assertTrue(
            record.get("_daecore_scanner_flagged"),
            "_daecore_scanner_flagged must be True when scanner matched",
        )
        self.assertNotIn(
            "_daecore_scanner_unavailable",
            record,
            "_daecore_scanner_unavailable must NOT be set when scanner ran",
        )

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

        fake_wq, orig = _install_fake_wq(self.server)
        try:
            result = self.server.remember(
                content="content where scanner crashes",
                types=["observation"],
                ctx=None,
            )
        finally:
            _unblock_scanner_import(key, prev)
            _restore_get_wq(self.server, orig)

        self.assertIn("Stored memory", result)
        self.assertEqual(len(fake_wq.written), 1)
        record = fake_wq.written[0]

        self.assertTrue(
            record.get("_daecore_scanner_flagged"),
            "_daecore_scanner_flagged must be True on unexpected scan exception",
        )
        self.assertNotIn(
            "_daecore_scanner_unavailable",
            record,
            "_daecore_scanner_unavailable must NOT be set for non-ImportError",
        )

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

                fake_wq, orig = _install_fake_wq(self.server)
                try:
                    self.server.remember(
                        content=f"content for {desc} scenario",
                        types=["observation"],
                        ctx=None,
                    )
                finally:
                    _unblock_scanner_import(key, prev)
                    _restore_get_wq(self.server, orig)

                self.assertEqual(len(fake_wq.written), 1)
                record = fake_wq.written[0]
                both = (
                    bool(record.get("_daecore_scanner_flagged"))
                    and bool(record.get("_daecore_scanner_unavailable"))
                )
                self.assertFalse(
                    both,
                    f"Both markers set simultaneously in scenario={desc!r}: {record}",
                )


if __name__ == "__main__":
    unittest.main()