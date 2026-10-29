"""Removed source-management spellings are unparseable."""
from __future__ import annotations

import pytest

from daecore import exit_codes
from daecore.cli.parser.builder import build_parser


@pytest.mark.parametrize(
    'argv',
    [
        ['memory', 'sync-native'],
        ['memory', 'receive', 'list'],
        ['memory', 'receive', 'detach'],
        ['sync', '--status'],
        ['sync', '--connect', 'codex'],
        ['sync', '--disconnect', 'codex'],
    ],
)
def test_removed_source_surfaces_are_unparseable(argv):
    parser = build_parser()
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(argv)
    assert exc.value.code == exit_codes.USAGE
