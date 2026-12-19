"""Regenerate the settings block in docs/configuring.md from the catalogue.

Usage: ``python scripts/gen_settings_doc.py [--check]``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.config import (  # noqa: E402
    SETTINGS_APPLIES,
    SETTINGS_CATALOGUE,
    SETTINGS_INVALID_VALUE,
    Setting,
)

PAGE = ROOT / 'docs' / 'configuring.md'
BEGIN = '<!-- Generated from the settings catalogue by scripts/gen_settings_doc.py. -->'
END = '<!-- End of the generated settings table. -->'
TYPE_NAMES = {bool: 'boolean', int: 'integer', str: 'string', list: 'array'}


def _type(setting: Setting) -> str:
    """The TOML type, or both when a number setting also takes a word."""
    return ('string or ' if setting.allowed and setting.type is int else '') + TYPE_NAMES[setting.type]


def _values(setting: Setting) -> str:
    words = ' or '.join(f'`{json.dumps(value)}`' for value in setting.allowed)
    if words and setting.type is str:
        return words
    return f'{words}, or {_limits(setting)}' if words else _limits(setting)


def _limits(setting: Setting) -> str:
    if setting.type is bool:
        return '`true` or `false`'
    if setting.minimum is not None and setting.maximum is not None:
        return f'{setting.minimum} to {setting.maximum}'
    if setting.minimum is not None:
        return f'at least {setting.minimum}'
    if setting.maximum is not None:
        return f'at most {setting.maximum}'
    return {int: 'a whole number', str: 'nonempty text', list: 'an array'}[setting.type]


def render() -> str:
    lines = [
        'Unset settings use their defaults. ' + SETTINGS_INVALID_VALUE,
        '',
        '| Setting | Type | Allowed values | Default | Takes effect | What it does |',
        '|---|---|---|---|---|---|',
    ]
    for setting in SETTINGS_CATALOGUE:
        if not setting.listed:
            continue
        table, _, key = setting.key.rpartition('.')
        description = setting.description.replace('|', r'\|')
        lines.append(
            f'| `[{table}]` `{key}` | {_type(setting)} | {_values(setting)} '
            f'| `{json.dumps(setting.default)}` | {SETTINGS_APPLIES[setting.applies]} '
            f'| {description} |'
        )
    return '\n'.join(lines)


def with_table(page: str) -> str:
    """Replace only the generated block, requiring one ordered marker pair."""
    if page.count(BEGIN) != 1 or page.count(END) != 1:
        raise ValueError('docs/configuring.md needs exactly one settings-table marker pair')
    before, rest = page.split(BEGIN, 1)
    if END not in rest:
        raise ValueError('docs/configuring.md settings-table markers are out of order')
    _, after = rest.split(END, 1)
    return f'{before}{BEGIN}\n{render()}\n{END}{after}'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true', help='Fail when the settings block is stale.')
    args = parser.parse_args(argv)
    page = PAGE.read_bytes().decode('utf-8')
    try:
        expected = with_table(page)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.check:
        if expected != page:
            print(
                'docs/configuring.md is out of sync with the settings catalogue. '
                'Re-run `python scripts/gen_settings_doc.py`.', file=sys.stderr,
            )
            return 1
        print('docs/configuring.md is in sync with the settings catalogue')
        return 0
    PAGE.write_bytes(expected.encode('utf-8'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
