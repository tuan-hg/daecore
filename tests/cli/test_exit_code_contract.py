"""Exit-code contract lint gate (canon § 8).

Every CLI command handler's exit code — the value argparse propagates to
``sys.exit`` — must come from the ``daecore.cli.exit_codes`` vocabulary, not an
integer literal, so the machine contract has one auditable spelling of "success
/ failed / usage / drift / interrupted". This walks the AST of every
``daecore.cli`` module and flags:

- a ``return <int-literal>`` inside a command-handler function (``cmd_*`` /
  ``_cmd_*``, or ``main`` / ``_dispatch``);
- any ``sys.exit(<int-literal>)`` or ``raise SystemExit(<int-literal>)``.

Helper functions that return incidental integers (counts, indices, comparison
results) are NOT handlers and are left alone — only a handler's return is an
exit code. The gate lists every offender with file:line so the fix set is
exact, never guessed.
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
    offenders: list[str] = []

    # sys.exit(<int>) / raise SystemExit(<int>) anywhere in the module.
    for node in ast.walk(tree):
        target = None
        if isinstance(node, ast.Call):
            fn = node.func
            is_sys_exit = isinstance(fn, ast.Attribute) and fn.attr == 'exit'
            is_systemexit = isinstance(fn, ast.Name) and fn.id == 'SystemExit'
            if (is_sys_exit or is_systemexit) and node.args and _int_literal(node.args[0]):
                target = node.args[0]
        if target is not None:
            offenders.append(f'{path.name}:{target.lineno}: exit() with integer literal {target.value}')

    # `return <int>` inside a handler function.
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_handler(node.name):
            for inner in ast.walk(node):
                if isinstance(inner, ast.Return) and inner.value is not None and _int_literal(inner.value):
                    offenders.append(
                        f'{path.name}:{inner.lineno}: `{node.name}` returns integer literal '
                        f'{inner.value.value} (use exit_codes.*)'
                    )
    return offenders


def test_no_integer_exit_code_literals_in_cli_handlers():
    all_offenders: list[str] = []
    for path in sorted(_CLI_DIR.glob('*.py')):
        if path.name in _EXEMPT_FILES:
            continue
        all_offenders.extend(_scan_module(path))
    assert not all_offenders, (
        'Exit-code literals in CLI handlers — replace each with the matching '
        'daecore.cli.exit_codes symbol AT THE SAME VALUE '
        '(0=OK, 1=FAILED, 2=USAGE, 3=DRIFT, 130=INTERRUPTED):\n  '
        + '\n  '.join(all_offenders)
    )
