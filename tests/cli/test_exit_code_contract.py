"""Exit-code contract lint gate (canon § 8).

Every CLI command handler's exit code — the value argparse propagates to
``sys.exit`` — must come from the ``daecore.cli.exit_codes`` vocabulary, not an
integer literal, so the machine contract has one auditable spelling of "success
/ failed / usage / drift / interrupted". The AST walk flags a
``return <int-literal>`` inside a handler (``cmd_*`` / ``_cmd_*``, ``main``,
``_dispatch``) and any ``sys.exit(<int>)`` / ``raise SystemExit(<int>)``.
Helpers returning incidental integers are not handlers and are left alone.
The scan is recursive: most command owners live in subpackages now, and a
top-level glob left all of them unchecked. Exemptions are keyed by path
relative to the CLI package so two same-named files cannot exempt each other.
"""
from __future__ import annotations

import ast
from pathlib import Path

_CLI_DIR = Path(__file__).resolve().parents[2] / 'src' / 'daecore' / 'cli'
_EXEMPT_FILES = {'exit_codes.py'}


def _is_handler(name: str) -> bool:
    return name.startswith('cmd_') or name.startswith('_cmd_') or name in {'main', '_dispatch'}


def _int_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, bool) is False and isinstance(node.value, int)


def _scan_module(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    name = path.relative_to(_CLI_DIR).as_posix()
    offenders: list[str] = []

    # sys.exit(<int>) / raise SystemExit(<int>) anywhere in the module.
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args or not _int_literal(node.args[0]):
            continue
        fn = node.func
        if (isinstance(fn, ast.Attribute) and fn.attr == 'exit') or (
                isinstance(fn, ast.Name) and fn.id == 'SystemExit'):
            offenders.append(
                f'{name}:{node.args[0].lineno}: exit() with integer literal '
                f'{node.args[0].value}')

    # `return <int>` inside a handler function.
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _is_handler(node.name):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Return) and inner.value is not None and _int_literal(inner.value):
                    offenders.append(
                        f'{name}:{inner.lineno}: `{node.name}` returns integer literal '
                        f'{inner.value.value} (use exit_codes.*)'
                    )
    return offenders


def test_no_integer_exit_code_literals_in_cli_handlers():
    all_offenders: list[str] = []
    scanned = 0
    for path in sorted(_CLI_DIR.rglob('*.py')):
        if path.relative_to(_CLI_DIR).as_posix() in _EXEMPT_FILES:
            continue
        scanned += 1
        all_offenders.extend(_scan_module(path))
    # A glob that stops matching would pass this gate by scanning nothing.
    assert scanned > 40, f'exit-code scan reached only {scanned} CLI modules'
    assert not all_offenders, (
        'Exit-code literals in CLI handlers — replace each with the matching '
        'daecore.cli.exit_codes symbol AT THE SAME VALUE '
        '(0=OK, 1=FAILED, 2=USAGE, 3=DRIFT, 130=INTERRUPTED):\n  '
        + '\n  '.join(all_offenders)
    )
