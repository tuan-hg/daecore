"""Unit tests for the owned-block verification surface.

This file pins the breach-detection branches of ``verify_owned_block`` /
``verify_owned_text`` plus the hashing, marker, and ownership primitives
they compose. Defect class: hash drift and parse/render asymmetry — the
failure mode where a block renders one way and verifies another, or where
a registry/version/hash mismatch returns the wrong breach kind (or none).

Registry is constructed in-test (never the live ``known_keys``) so a
sentinel failure can't be coupled to setup-engine state.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.sentinel.hashing import (  # noqa: E402
    HASH_PREFIX_LEN,
    compute_content_hash,
    normalise_newlines,
)
from daecore.sentinel.header import parse_header_ownership  # noqa: E402
from daecore.sentinel.marker import parse_marker, render_marker  # noqa: E402
from daecore.sentinel.ownership import (  # noqa: E402
    parse_ownership_line,
    render_ownership_line,
)
from daecore.sentinel.registry import SentinelRegistry  # noqa: E402
from daecore.sentinel.types import BreachKind, SentinelKey  # noqa: E402
from daecore.sentinel.verify import (  # noqa: E402
    parse_owned_block,
    render_owned_block,
    verify_owned_text,
)

_PREFIX = '#'
_KEY = SentinelKey(namespace='test', name='block')


def _registry(version: str = '2') -> SentinelRegistry:
    return SentinelRegistry({str(_KEY): version})


class HashingTests(unittest.TestCase):
    def test_hash_is_deterministic_and_truncated(self) -> None:
        h1 = compute_content_hash('payload')
        h2 = compute_content_hash('payload')
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), HASH_PREFIX_LEN)

    def test_normalise_collapses_crlf_and_cr(self) -> None:
        self.assertEqual(normalise_newlines('a\r\nb\rc'), 'a\nb\nc')
        # Hash is stable across line-ending variants once normalised.
        self.assertEqual(
            compute_content_hash(normalise_newlines('a\r\nb')),
            compute_content_hash(normalise_newlines('a\nb')),
        )


class MarkerTests(unittest.TestCase):
    def test_marker_round_trips_with_installed_hash(self) -> None:
        rendered = render_marker('1.2.3', 'aaaa', 'bbbb')
        marker = parse_marker(rendered)
        assert marker is not None
        self.assertEqual(
            (marker.version, marker.template_hash, marker.installed_hash),
            ('1.2.3', 'aaaa', 'bbbb'),
        )

    def test_marker_optional_installed_hash(self) -> None:
        marker = parse_marker(render_marker('1', 'cccc'))
        assert marker is not None
        self.assertIsNone(marker.installed_hash)

    def test_unparseable_marker_returns_none(self) -> None:
        self.assertIsNone(parse_marker('not a marker at all'))


class OwnershipLineTests(unittest.TestCase):
    def test_ownership_line_round_trips(self) -> None:
        line = render_ownership_line(_KEY, '1', comment_prefix=_PREFIX)
        parsed = parse_ownership_line(line, comment_prefix=_PREFIX)
        self.assertEqual(parsed, (_KEY, '1'))

    def test_malformed_ownership_line_is_absent(self) -> None:
        self.assertIsNone(
            parse_ownership_line('# _daecore_owned: bad key@1', comment_prefix=_PREFIX)
        )


class HeaderOwnershipTests(unittest.TestCase):
    """A whole file is owned only through its opening comment lines."""

    def test_the_header_names_the_owner(self) -> None:
        line = render_ownership_line(_KEY, '1', comment_prefix='//')
        for text in (f'{line}\ncode();\n', f'#!/usr/bin/env node\n// note\n{line}\n',
                     f'\ufeff// note\r\n{line}\r\ncode();\r\n'):
            with self.subTest(text=text):
                self.assertEqual(parse_header_ownership(text, comment_prefix='//'), (_KEY, '1'))

    def test_a_marker_after_the_header_is_quoted_text(self) -> None:
        line = render_ownership_line(_KEY, '1', comment_prefix='//')
        for text in (f'code();\n{line}\n', f'\n{line}\n', f'/*\n{line}\n*/\n', f'x = `\n{line}\n`;\n',
                     f'// note\u2028x = `\n{line}\n`;\n', f'// note\u2029x = `\n{line}\n`;\n'):
            with self.subTest(text=text):
                self.assertIsNone(parse_header_ownership(text, comment_prefix='//'))


class VerifyOwnedBlockTests(unittest.TestCase):
    """verify_owned_block returns the correct breach kind per invariant."""

    def test_a_byte_order_mark_is_not_part_of_the_owned_text(self) -> None:
        text = render_owned_block(_KEY, '2', 'hook body', comment_prefix=_PREFIX)
        for marks in ('\ufeff', '\ufeff\ufeff'):
            with self.subTest(marks=len(marks)):
                self.assertIsNone(verify_owned_text(marks + text, comment_prefix=_PREFIX, registry=_registry('2')))

    def test_a_marker_shaped_line_outside_the_header_is_hashed_content(self) -> None:
        text = render_owned_block(_KEY, '2', 'hook body', comment_prefix=_PREFIX)
        for separator in ('\u2028', '\u2029'):
            edited = text + f'# daecore-setup-template: note{separator}raise SystemExit("edit")' + '\n'
            with self.subTest(separator=separator):
                report = verify_owned_text(edited, comment_prefix=_PREFIX, registry=_registry('2'))
                self.assertIsNotNone(report)
                self.assertIs(report.breach_kind, BreachKind.CONTENT_HASH_MISMATCH)

    def test_clean_block_verifies(self) -> None:
        text = render_owned_block(_KEY, '2', 'hook body', comment_prefix=_PREFIX)
        self.assertIsNone(verify_owned_text(text, comment_prefix=_PREFIX, registry=_registry()))

    def test_breach_kinds_per_mismatch(self) -> None:
        cases = [
            # (rendered_version, registry_version, expected_kind)
            ('1', '2', BreachKind.VERSION_DRIFT),
            ('2', '1', BreachKind.VERSION_FROM_FUTURE),
        ]
        for rendered_version, reg_version, expected in cases:
            with self.subTest(expected=expected):
                text = render_owned_block(
                    _KEY, rendered_version, 'body', comment_prefix=_PREFIX
                )
                report = verify_owned_text(
                    text, comment_prefix=_PREFIX, registry=_registry(reg_version)
                )
                assert report is not None
                self.assertEqual(report.breach_kind, expected)

    def test_unknown_key_breach(self) -> None:
        text = render_owned_block(_KEY, '2', 'body', comment_prefix=_PREFIX)
        empty = SentinelRegistry({'other/key': '1'})
        report = verify_owned_text(text, comment_prefix=_PREFIX, registry=empty)
        assert report is not None
        self.assertEqual(report.breach_kind, BreachKind.UNKNOWN_KEY)

    def test_content_hash_mismatch_breach(self) -> None:
        # Build a clean block, then tamper the body so the marker's
        # recorded content_hash no longer matches the on-disk content.
        text = render_owned_block(_KEY, '2', 'original', comment_prefix=_PREFIX)
        tampered = text.replace('original', 'tampered-content')
        report = verify_owned_text(tampered, comment_prefix=_PREFIX, registry=_registry())
        assert report is not None
        self.assertEqual(report.breach_kind, BreachKind.CONTENT_HASH_MISMATCH)


class VerifyOwnedTextStructuralTests(unittest.TestCase):
    """verify_owned_text classifies partial / structurally-broken blocks."""

    def test_no_ownership_and_no_marker_is_clean(self) -> None:
        self.assertIsNone(
            verify_owned_text('plain file\n', comment_prefix=_PREFIX, registry=_registry())
        )

    def test_marker_without_ownership(self) -> None:
        text = f'{_PREFIX} daecore-setup-template: {render_marker("1", "aaaa", "bbbb")}\nbody\n'
        report = verify_owned_text(text, comment_prefix=_PREFIX, registry=_registry())
        assert report is not None
        self.assertEqual(report.breach_kind, BreachKind.MARKER_WITHOUT_OWNERSHIP)

    def test_ownership_without_marker(self) -> None:
        text = render_ownership_line(_KEY, '2', comment_prefix=_PREFIX) + '\nbody\n'
        report = verify_owned_text(text, comment_prefix=_PREFIX, registry=_registry())
        assert report is not None
        self.assertEqual(report.breach_kind, BreachKind.OWNERSHIP_WITHOUT_MARKER)

    def test_marker_parse_failed(self) -> None:
        ownership = render_ownership_line(_KEY, '2', comment_prefix=_PREFIX)
        text = f'{_PREFIX} daecore-setup-template: garbage-body\n{ownership}\nbody\n'
        report = verify_owned_text(text, comment_prefix=_PREFIX, registry=_registry())
        assert report is not None
        self.assertEqual(report.breach_kind, BreachKind.MARKER_PARSE_FAILED)

    def test_parse_owned_block_round_trips(self) -> None:
        text = render_owned_block(_KEY, '2', 'body content', comment_prefix=_PREFIX)
        block = parse_owned_block(text, comment_prefix=_PREFIX)
        assert block is not None
        self.assertEqual(block.key, _KEY)
        self.assertEqual(block.version, '2')


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
