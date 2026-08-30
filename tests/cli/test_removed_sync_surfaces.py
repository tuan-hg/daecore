"""Removed source-management spellings are unparseable."""
from __future__ import annotations

import pytest

from daecore.cli import exit_codes
from daecore.cli.parser import build_parser


@pytest.mark.parametrize(
    'argv',
    [
        ['memory', 'sync-native'],
        ['store', 'import', 'list'],
        ['store', 'import', 'detach'],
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
