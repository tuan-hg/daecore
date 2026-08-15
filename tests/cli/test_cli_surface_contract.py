"""Live CLI parser, handler, and machine-output contracts.

The parser is the census. This intentionally avoids a second prose manifest
that can retain deleted commands or point at tests which no longer exist.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from daecore.cli import machine
from daecore.cli.parser import _build_command_handlers, build_parser

_INTERNAL_MACHINE_ONLY = {'_context-bind'}


def _subparser_actions(parser: argparse.ArgumentParser):
    return [
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    ]


def _live_leaves() -> dict[str, tuple[argparse.ArgumentParser, object]]:
    top_level_handlers = _build_command_handlers()
    leaves: dict[str, tuple[argparse.ArgumentParser, object]] = {}

    def walk(
        parser: argparse.ArgumentParser,
        path: tuple[str, ...] = (),
        inherited_defaults: dict[str, object] | None = None,
    ) -> None:
        defaults = dict(inherited_defaults or {})
        defaults.update(getattr(parser, '_defaults', {}))
        actions = _subparser_actions(parser)
        handler = next(
            (value for key, value in defaults.items() if key.endswith('_func')),
            None,
        )
        if not actions:
            handler = handler or top_level_handlers.get(path[0])
        if handler is not None:
            leaves[' '.join(path)] = (parser, handler)
        if not actions:
            return
        for action in actions:
            for name, child in action.choices.items():
                walk(child, (*path, name), defaults)

    walk(build_parser())
    return leaves


def _json_capable_leaves() -> set[str]:
    capable: set[str] = set()
    for name, (parser, _handler) in _live_leaves().items():
        for action in parser._actions:
            if '--json' in action.option_strings or (
                action.choices is not None and 'json' in action.choices
            ):
                capable.add(name)
                break
    return capable


def test_every_live_parser_leaf_binds_a_callable_handler():
    leaves = _live_leaves()
    assert leaves
    assert all(name.strip() for name in leaves)
    assert all(callable(handler) for _parser, handler in leaves.values())


def test_machine_manifest_exactly_matches_live_json_capable_leaves():
    classes = (machine.CONTRACTED, machine.DIRECT_CONTRACTED, machine.UNSTABLE)
    assert not any(a & b for i, a in enumerate(classes) for b in classes[i + 1 :])
    assert set().union(*classes) == _json_capable_leaves() - _INTERNAL_MACHINE_ONLY


def test_cli_modules_have_no_unclassified_direct_output_calls():
    """Human chrome uses term; plain data uses the explicit data emitter."""

    cli_root = Path(__file__).resolve().parents[2] / 'src' / 'daecore' / 'cli'
    allowed = {'data.py', 'machine.py'}
    offenders: list[str] = []
    for path in sorted(cli_root.rglob('*.py')):
        if path.name in allowed:
            continue
        tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == 'print':
                offenders.append(f'{path.name}:{node.lineno}:print')
                continue
            if not isinstance(node.func, ast.Attribute) or node.func.attr != 'write':
                continue
            owner = node.func.value
            if (
                isinstance(owner, ast.Attribute)
                and isinstance(owner.value, ast.Name)
                and owner.value.id == 'sys'
                and owner.attr in {'stdout', 'stderr'}
            ):
                offenders.append(f'{path.name}:{node.lineno}:sys.{owner.attr}.write')
    assert not offenders, 'direct output calls require classification:\n' + '\n'.join(
        offenders
    )
