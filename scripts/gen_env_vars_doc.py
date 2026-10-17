"""Regenerate ``docs/reference/environment.md`` from :mod:`daecore.envconf`.

The doc lists everyday and troubleshooting variables by category, with type,
default, and description sourced directly from the registry. Re-run
after any registry edit; the doc is checked in so consumers can browse
it without installing the package.

Usage: ``python scripts/gen_env_vars_doc.py [--check]``.

  - Default mode rewrites ``docs/reference/environment.md``.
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

Use [the settings file](../configuring.md) for persistent configuration. Set
troubleshooting variables temporarily for the process you are diagnosing;
internal and test variables are not part of this reference.

Booleans accept only `1`, `0`, `true` and `false`, ignoring case and surrounding
whitespace. Any other supplied value, including an empty value, refuses the
read with an error naming the variable; no default is substituted. Unset a
boolean to use its default. Empty values of other types are treated as unset.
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
        return '`true`' if value else '`false`'
    if isinstance(value, str):
        return f'`{value!r}`' if value == '' else f'`{value}`'
    return f'`{value}`'


def render() -> str:
    out: list[str] = [HEADER]
    for category in (envconf.EnvCategory.EVERYDAY, envconf.EnvCategory.TROUBLESHOOTING):
        out.append(f'## {category.value}\n')
        out.append('| Name | Type | Default | Description |')
        out.append('|---|---|---|---|')
        for name, spec in sorted(envconf.REGISTRY.items()):
            if spec.category is not category:
                continue
            description = spec.description.replace('|', '\\|')
            out.append(
                f'| `{name}` | {_type_label(spec.type_)} | {_default_label(spec.default)} | {description} |'
            )
        out.append('')
    # Each section appends a blank separator; the last one would otherwise
    # leave a trailing blank line that `git diff --check` reports.
    return '\n'.join(out).rstrip('\n') + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--check',
        action='store_true',
        help='Exit non-zero if docs/reference/environment.md is stale instead of rewriting it.',
    )
    args = parser.parse_args(argv)

    target = ROOT / 'docs' / 'reference' / 'environment.md'
    rendered = render()
    if args.check:
        on_disk = target.read_text(encoding='utf-8') if target.exists() else ''
        if on_disk == rendered:
            print('docs/reference/environment.md is in sync with envconf.REGISTRY')
            return 0
        print(
            'docs/reference/environment.md is OUT OF SYNC with envconf.REGISTRY. '
            'Re-run `python scripts/gen_env_vars_doc.py`.',
            file=sys.stderr,
        )
        return 1

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(rendered.encode('utf-8'))
    print(f'wrote {target.relative_to(ROOT)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
