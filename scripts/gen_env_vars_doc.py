"""Regenerate ``docs/env-vars.md`` from :mod:`daecore.envconf`.

The doc lists every ``DAECORE_*`` env var grouped by owner, with type,
default, and description sourced directly from the registry. Re-run
after any registry edit; the doc is checked in so consumers can browse
it without installing the package.

Usage: ``python scripts/gen_env_vars_doc.py [--check]``.

  - Default mode rewrites ``docs/env-vars.md``.
  - ``--check`` exits non-zero if the on-disk doc is out of sync with
    the registry. Suitable for a pre-commit hook.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import envconf  # noqa: E402

HEADER = '''# DAECORE_* environment variables

Generated from `daecore.envconf.REGISTRY` by `scripts/gen_env_vars_doc.py`.
Do not edit by hand — re-run the generator after changing the registry.

Empty-string env values are treated as unset; the registry default
applies. Deprecated entries are kept until a future release and emit a
`DeprecationWarning` at first read.

'''

TYPE_LABELS = {
    str: 'str',
    int: 'int',
    float: 'float',
    bool: 'bool',
    list: 'list[str] (comma-separated)',
}


def _type_label(t: type) -> str:
    if t is type(None):
        return 'none'
    return TYPE_LABELS.get(t, t.__name__)


def _default_label(value) -> str:
    if value is None:
        return '_(unset)_'
    if isinstance(value, bool):
        return '`True`' if value else '`False`'
    if isinstance(value, str):
        return f'`{value!r}`' if value == '' else f'`{value}`'
    return f'`{value}`'


def render() -> str:
    by_owner: dict[str, list] = {}
    for name, spec in envconf.REGISTRY.items():
        if not spec.documented:
            continue
        by_owner.setdefault(spec.owner.value, []).append((name, spec))

    out: list[str] = [HEADER]
    for owner in sorted(by_owner):
        out.append(f'## {owner}\n')
        out.append('| Name | Type | Default | Description |')
        out.append('|---|---|---|---|')
        for name, spec in sorted(by_owner[owner]):
            depr = ' _(deprecated)_' if spec.deprecated else ''
            depr_since = (
                f' — deprecated since {spec.deprecated_since}'
                if spec.deprecated and spec.deprecated_since
                else ''
            )
            description = spec.description.replace('|', '\\|') + depr_since
            out.append(
                f'| `{name}`{depr} | {_type_label(spec.type_)} | {_default_label(spec.default)} | {description} |'
            )
        out.append('')
    return '\n'.join(out) + '\n'


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--check',
        action='store_true',
        help='Exit non-zero if docs/env-vars.md is stale instead of rewriting it.',
    )
    args = parser.parse_args()

    target = ROOT / 'docs' / 'env-vars.md'
    rendered = render()
    if args.check:
        on_disk = target.read_text(encoding='utf-8') if target.exists() else ''
        if on_disk == rendered:
            print('docs/env-vars.md is in sync with envconf.REGISTRY')
            return 0
        print(
            'docs/env-vars.md is OUT OF SYNC with envconf.REGISTRY. '
            'Re-run `python scripts/gen_env_vars_doc.py`.',
            file=sys.stderr,
        )
        return 1

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(rendered, encoding='utf-8')
    print(f'wrote {target.relative_to(ROOT)} ({len(envconf.REGISTRY)} entries)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
