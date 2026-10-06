"""Hypothesis property tests for sentinel invariants.

Properties pinned here:

  * Hash determinism — same content always hashes identically; newline
    normalisation is idempotent.
  * Ownership / marker / owned-block round-trip — render then parse is the
    identity for any valid key + version + content.
  * Lifecycle idempotency — disable∘disable is a no-op; disable then
    enable returns to the clean state for arbitrary scopes + reasons.
"""
from __future__ import annotations

import shutil
import string
import sys
import tempfile
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

pytestmark = pytest.mark.usefixtures("control_plane_authority")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PROFILE = settings(max_examples=40, deadline=2000)

# Production keys/versions are ASCII-only by regex contract
# (``[A-Za-z0-9_./-]+`` / ``[A-Za-z0-9_.-]+``); generate within that set so
# the round-trip exercises accepted input rather than rediscovering the
# documented rejection of non-ASCII.
#
# Key segments exclude '/' and '.' so a generated slash-form key never
# collides with the dotted-form split.
_SEGMENT = st.text(alphabet=string.ascii_letters + string.digits + '_-', min_size=1, max_size=12)
_VERSION = st.text(alphabet=string.ascii_letters + string.digits + '_.-', min_size=1, max_size=8)
_HEX = st.text(alphabet='0123456789abcdef', min_size=1, max_size=8)
# Content with no '#' and no newlines so it cannot inject a second
# ownership/marker line into the rendered block.
_CONTENT = st.text(alphabet=string.ascii_letters + string.digits + ' _-', max_size=48)


@pytest.mark.property
class HashDeterminismTests(unittest.TestCase):
    @_PROFILE
    @given(content=st.text(max_size=128))
    def test_hash_is_deterministic(self, content: str) -> None:
        from daecore.sentinel.hashing import compute_content_hash
        self.assertEqual(compute_content_hash(content), compute_content_hash(content))

    @_PROFILE
    @given(text=st.text(max_size=128))
    def test_normalise_is_idempotent(self, text: str) -> None:
        from daecore.sentinel.hashing import normalise_newlines
        once = normalise_newlines(text)
        self.assertEqual(once, normalise_newlines(once))


@pytest.mark.property
class RoundTripTests(unittest.TestCase):
    @_PROFILE
    @given(ns=_SEGMENT, name=_SEGMENT, version=_VERSION)
    def test_ownership_line_round_trips(self, ns: str, name: str, version: str) -> None:
        from daecore.sentinel.ownership import parse_ownership_line, render_ownership_line
        from daecore.sentinel.types import SentinelKey

        key = SentinelKey(namespace=ns, name=name)
        line = render_ownership_line(key, version, comment_prefix='#')
        self.assertEqual(parse_ownership_line(line, comment_prefix='#'), (key, version))

    @_PROFILE
    @given(version=_VERSION, template_hash=_HEX, installed_hash=_HEX)
    def test_marker_round_trips(
        self, version: str, template_hash: str, installed_hash: str
    ) -> None:
        from daecore.sentinel.marker import parse_marker, render_marker

        marker = parse_marker(render_marker(version, template_hash, installed_hash))
        assert marker is not None
        self.assertEqual(marker.version, version)
        self.assertEqual(marker.template_hash, template_hash)
        self.assertEqual(marker.installed_hash, installed_hash)

    @_PROFILE
    @given(ns=_SEGMENT, name=_SEGMENT, version=_VERSION, content=_CONTENT)
    def test_owned_block_renders_then_verifies_clean(
        self, ns: str, name: str, version: str, content: str
    ) -> None:
        from daecore.sentinel.registry import SentinelRegistry
        from daecore.sentinel.types import SentinelKey
        from daecore.sentinel.verify import verify_owned_text

        key = SentinelKey(namespace=ns, name=name)
        registry = SentinelRegistry({str(key): version})
        from daecore.sentinel.verify import render_owned_block

        text = render_owned_block(key, version, content, comment_prefix='#')
        # A freshly-rendered block at the registered version must verify clean.
        self.assertIsNone(verify_owned_text(text, comment_prefix='#', registry=registry))


@pytest.mark.property
class LifecycleIdempotencyTests(unittest.TestCase):
    """Disable/enable are idempotent for arbitrary reasons (project scope)."""

    @_PROFILE
    @given(reason=st.one_of(st.none(), st.text(max_size=40)))
    def test_disable_twice_is_noop(self, reason: str | None) -> None:
        from daecore import enablement as lifecycle

        root = Path(tempfile.mkdtemp(prefix='daecore-prop-life-'))
        try:
            [first] = lifecycle.disable(scope='project', project_root=root, reason=reason)
            self.assertEqual(first.status, 'created')
            [second] = lifecycle.disable(scope='project', project_root=root, reason=reason)
            self.assertEqual(second.status, 'noop')
            self.assertTrue(lifecycle.is_disabled(scope='project', project_root=root))
        finally:
            shutil.rmtree(root, ignore_errors=True)

    @_PROFILE
    @given(reason=st.one_of(st.none(), st.text(max_size=40)))
    def test_disable_then_enable_is_identity(self, reason: str | None) -> None:
        from daecore import enablement as lifecycle

        root = Path(tempfile.mkdtemp(prefix='daecore-prop-life-'))
        try:
            lifecycle.disable(scope='project', project_root=root, reason=reason)
            lifecycle.enable(scope='project', project_root=root)
            self.assertFalse(lifecycle.is_disabled(scope='project', project_root=root))
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
