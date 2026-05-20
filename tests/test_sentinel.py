"""Tests for :mod:`daecore.sentinel` — the top-level ownership primitive.

Pins the hash truncation length, the marker round-trip, the
newline-normalisation invariant, and the deprecation-alias surface
``hash_content`` (kept for setup/merge engines mid-migration).
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.sentinel import (  # noqa: E402
    HASH_PREFIX_LEN,
    VersionMarker,
    compute_content_hash,
    normalise_newlines,
    parse_marker,
    render_marker,
)


class HashingTests(unittest.TestCase):
    def test_hash_length_matches_constant(self):
        h = compute_content_hash('hello world')
        self.assertEqual(len(h), HASH_PREFIX_LEN)
        self.assertEqual(HASH_PREFIX_LEN, 8)

    def test_hash_is_lowercase_hex(self):
        h = compute_content_hash('abc')
        self.assertTrue(all(c in '0123456789abcdef' for c in h))

    def test_hash_is_deterministic_for_same_input(self):
        self.assertEqual(
            compute_content_hash('foo bar'),
            compute_content_hash('foo bar'),
        )

    def test_hash_differs_for_different_input(self):
        self.assertNotEqual(
            compute_content_hash('foo'),
            compute_content_hash('foo '),
        )

    def test_normalise_newlines_converts_crlf_and_cr(self):
        self.assertEqual(normalise_newlines('a\r\nb\rc\n'), 'a\nb\nc\n')

    def test_normalise_makes_hash_cross_platform_stable(self):
        crlf = normalise_newlines('line1\r\nline2\r\n')
        lf = normalise_newlines('line1\nline2\n')
        self.assertEqual(compute_content_hash(crlf), compute_content_hash(lf))


class MarkerRoundTripTests(unittest.TestCase):
    def test_roundtrip_with_installed_hash(self):
        rendered = render_marker('1.2.3', 'aabbccdd', 'deadbeef')
        parsed = parse_marker(rendered)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.version, '1.2.3')
        self.assertEqual(parsed.template_hash, 'aabbccdd')
        self.assertEqual(parsed.installed_hash, 'deadbeef')

    def test_roundtrip_without_installed_hash(self):
        rendered = render_marker('0.1.0', 'cafebabe')
        parsed = parse_marker(rendered)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.template_hash, 'cafebabe')
        self.assertIsNone(parsed.installed_hash)

    def test_parse_returns_none_when_absent(self):
        self.assertIsNone(parse_marker('no marker in here'))

    def test_parse_tolerates_comment_wrappers(self):
        wrapped = '<!-- v0.1.0 sha:11111111 content_hash:22222222 -->'
        parsed = parse_marker(wrapped)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.template_hash, '11111111')

    def test_matches_template_pins_template_hash_equality(self):
        marker = VersionMarker(version='1', template_hash='abc', installed_hash='zzz')
        self.assertTrue(marker.matches_template('abc'))
        self.assertFalse(marker.matches_template('xyz'))


class CompatShimTests(unittest.TestCase):
    def test_setup_merge_version_marker_reexports_canonical(self):
        from daecore.setup.merge import version_marker as shim

        self.assertEqual(shim.hash_content('x'), compute_content_hash('x'))
        self.assertEqual(shim.HASH_PREFIX_LEN, HASH_PREFIX_LEN)
        self.assertTrue(callable(shim.parse_marker))
        self.assertTrue(callable(shim.render_marker))


if __name__ == '__main__':
    unittest.main()
