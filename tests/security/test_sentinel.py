"""Tests for :mod:`daecore.sentinel` — the top-level ownership primitive.

Pins the hash truncation length, the marker round-trip, and the
newline-normalisation invariant.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.sentinel import (  # noqa: E402
    HASH_PREFIX_LEN,
    BreachKind,
    BreachReport,
    OwnedBlock,
    SentinelError,
    SentinelKey,
    SentinelRegistry,
    VersionMarker,
    compute_content_hash,
    known_keys,
    normalise_newlines,
    parse_marker,
    parse_owned_block,
    parse_ownership_line,
    render_marker,
    render_owned_block,
    render_ownership_line,
    verify_owned_block,
    verify_owned_text,
)


class HashingTests(unittest.TestCase):
    def test_hash_length_matches_constant(self):
        h = compute_content_hash('hello world')
        self.assertEqual(len(h), HASH_PREFIX_LEN)
        self.assertEqual(HASH_PREFIX_LEN, 8)

    def test_hash_is_lowercase_hex(self):
        h = compute_content_hash('abc')
        self.assertTrue(all(c in '0123456789abcdef' for c in h))

    def test_hash_known_value_locks_sha256_prefix(self):
        self.assertEqual(compute_content_hash('foo'), '2c26b46b')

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


class SentinelTypeTests(unittest.TestCase):
    def test_sentinel_key_parse_slash_form(self):
        key = SentinelKey.parse('claude-code/stop-write-nudge')
        self.assertIsNotNone(key)
        self.assertEqual(key.namespace, 'claude-code')
        self.assertEqual(key.name, 'stop-write-nudge')
        self.assertEqual(str(key), 'claude-code/stop-write-nudge')

    def test_sentinel_key_parse_dotted_existing_form(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        self.assertEqual(key.namespace, 'claude.hooks')
        self.assertEqual(key.name, 'stop-write-nudge')
        self.assertEqual(str(key), 'claude.hooks.stop-write-nudge')

    def test_sentinel_key_parse_rejects_malformed(self):
        self.assertIsNone(SentinelKey.parse('invalid'))
        self.assertIsNone(SentinelKey.parse('claude-code/'))
        self.assertIsNone(SentinelKey.parse('/stop-write-nudge'))
        self.assertIsNone(SentinelKey.parse('claude-code/stop/extra'))
        self.assertIsNone(SentinelKey.parse('claude.hooks.bad@1'))

    def test_breach_kind_is_exhaustive(self):
        self.assertEqual(
            set(BreachKind),
            {
                BreachKind.OWNERSHIP_WITHOUT_MARKER,
                BreachKind.MARKER_WITHOUT_OWNERSHIP,
                BreachKind.UNKNOWN_KEY,
                BreachKind.VERSION_DRIFT,
                BreachKind.VERSION_FROM_FUTURE,
                BreachKind.CONTENT_HASH_MISMATCH,
                BreachKind.MARKER_PARSE_FAILED,
            },
        )


class SentinelRegistryTests(unittest.TestCase):
    def test_known_keys_are_non_empty(self):
        self.assertGreater(len(known_keys()), 0)

    def test_registry_excludes_retired_keys_from_current_versions(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        registry = SentinelRegistry()
        self.assertIsNone(registry.version_for(key))
        self.assertIn(key, registry.retired_keys())

    def test_registry_matches_setup_template_sentinels(self):
        sentinel_re = re.compile(
            r'(?P<key>[A-Za-z0-9_./-]+)@(?P<version>[A-Za-z0-9_.-]+)'
        )
        template_root = ROOT / 'src' / 'daecore' / 'setup' / 'templates'
        expected: set[tuple[str, str]] = set()
        for path in template_root.rglob('*'):
            if not path.is_file():
                continue
            text = path.read_text(encoding='utf-8')
            for match in sentinel_re.finditer(text):
                key = SentinelKey.parse(match.group('key'))
                if key is not None:
                    expected.add((str(key), match.group('version')))

        # Templates may reference an ACTIVE sentinel (upsert/own) OR a RETIRED
        # one (a remove-by-sentinel cleanup patch that drops a renamed hook on
        # update). Both must be accounted for in the registry — an unknown
        # sentinel in any template still fails this sync contract.
        registry = SentinelRegistry()
        registered = {
            (str(key), version) for key, version in registry.all_items().items()
        }
        self.assertEqual(expected - registered, set())

        # Every ACTIVE key must actually be shipped by a template: an owned
        # surface nothing writes is a surface Daecore claims and never installs.
        active = {
            (str(key), version) for key, version in registry.all_items().items()
            if key in registry.known_keys()
        }
        self.assertEqual(active - expected, set())

        # A retired key may be absent from every template. Some retirements
        # need a removal op (a RENAMED hook leaves its old sentinel behind);
        # others do not, because the TOML engine prunes owned blocks in its own
        # namespace that the template stopped shipping. Either way the key
        # stays registered so drift tooling reads a leftover as Daecore's own
        # retired sentinel rather than a foreign one — but it must never be
        # active, which the assertion above already enforces.
        self.assertTrue(
            registry.retired_keys().isdisjoint(registry.known_keys())
        )


class OwnershipLineTests(unittest.TestCase):
    def test_parse_render_roundtrip_for_comment_styles(self):
        key = SentinelKey.parse('claude-code/stop-write-nudge')
        self.assertIsNotNone(key)
        for prefix in ('//', '#', ';', '--'):
            with self.subTest(prefix=prefix):
                line = render_ownership_line(key, '1', comment_prefix=prefix)
                self.assertEqual(
                    parse_ownership_line(f'header\n{line}\nbody', comment_prefix=prefix),
                    (key, '1'),
                )

    def test_parse_render_roundtrip_for_existing_dotted_key(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        line = render_ownership_line(key, '1', comment_prefix='//')
        self.assertEqual(line, '// _daecore_owned: claude.hooks.stop-write-nudge@1')
        self.assertEqual(parse_ownership_line(line, comment_prefix='//'), (key, '1'))

    def test_parse_ownership_line_returns_none_for_malformed_input(self):
        malformed = (
            '// _daecore_owned: claude.hooks.stop-write-nudge',
            '// _daecore_owned: @1',
            '// _daecore_owned: claude hooks stop@1',
            '// _daecore_owned: bad@key@1',
            '// _daecore_owned: claude.hooks.stop-write-nudge@',
        )
        for line in malformed:
            with self.subTest(line=line):
                self.assertIsNone(parse_ownership_line(line, comment_prefix='//'))

    def test_render_ownership_line_rejects_key_that_would_not_roundtrip(self):
        bad_key = SentinelKey(namespace='claude@hooks', name='stop-write-nudge')
        with self.assertRaises(SentinelError):
            render_ownership_line(bad_key, '1', comment_prefix='//')


class OwnedBlockVerifyTests(unittest.TestCase):
    def test_render_parse_verify_roundtrip(self):
        key = SentinelKey.parse('claude.hooks.session-start-banner')
        self.assertIsNotNone(key)
        text = render_owned_block(
            key,
            '1',
            "'use strict';\n",
            comment_prefix='//',
            template_hash='aa11bb22',
        )
        block = parse_owned_block(text, comment_prefix='//')
        self.assertIsNotNone(block)
        self.assertIsNone(verify_owned_block(block, registry=SentinelRegistry()))

    def test_verify_owned_text_returns_none_when_no_sentinel(self):
        self.assertIsNone(
            verify_owned_text('plain file\n', comment_prefix='//', registry=SentinelRegistry())
        )

    def test_ownership_without_marker_breach(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        report = verify_owned_text(
            render_ownership_line(key, '1', comment_prefix='//') + '\nbody\n',
            comment_prefix='//',
            registry=SentinelRegistry(),
        )
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.OWNERSHIP_WITHOUT_MARKER)

    def test_marker_without_ownership_breach(self):
        report = verify_owned_text(
            '// daecore-setup-template: v1 sha:aa11bb22 content_hash:deadbeef\nbody\n',
            comment_prefix='//',
            registry=SentinelRegistry(),
        )
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.MARKER_WITHOUT_OWNERSHIP)

    def test_marker_parse_failed_breach(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        report = verify_owned_text(
            '// daecore-setup-template: not-a-marker\n'
            + render_ownership_line(key, '1', comment_prefix='//')
            + '\nbody\n',
            comment_prefix='//',
            registry=SentinelRegistry(),
        )
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.MARKER_PARSE_FAILED)

    def test_unknown_key_breach(self):
        key = SentinelKey.parse('unknown.owner')
        self.assertIsNotNone(key)
        block = OwnedBlock(key=key, version='1', content='body', content_hash='bodyhash')
        report = verify_owned_block(block, registry=SentinelRegistry())
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.UNKNOWN_KEY)

    def test_version_drift_breach(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        block = OwnedBlock(key=key, version='1', content='body', content_hash='bodyhash')
        report = verify_owned_block(
            block,
            registry=SentinelRegistry({'claude.hooks.stop-write-nudge': '2'}),
        )
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.VERSION_DRIFT)

    def test_version_from_future_breach(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        block = OwnedBlock(key=key, version='2', content='body', content_hash='bodyhash')
        report = verify_owned_block(
            block,
            registry=SentinelRegistry({'claude.hooks.stop-write-nudge': '1'}),
        )
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.VERSION_FROM_FUTURE)

    def test_content_hash_mismatch_breach(self):
        key = SentinelKey.parse('claude.hooks.session-start-banner')
        self.assertIsNotNone(key)
        block = OwnedBlock(key=key, version='1', content='body', content_hash='badcafe0')
        report = verify_owned_block(block, registry=SentinelRegistry())
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.CONTENT_HASH_MISMATCH)

    def test_hash_mismatch_beats_version_when_version_is_current(self):
        key = SentinelKey.parse('claude.hooks.stop-write-nudge')
        self.assertIsNotNone(key)
        block = OwnedBlock(key=key, version='2', content='body', content_hash='badcafe0')
        report = verify_owned_block(
            block,
            registry=SentinelRegistry({'claude.hooks.stop-write-nudge': '2'}),
        )
        self.assertIsInstance(report, BreachReport)
        self.assertEqual(report.breach_kind, BreachKind.CONTENT_HASH_MISMATCH)


if __name__ == '__main__':
    unittest.main()
