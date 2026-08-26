"""Live CLI parser, handler, and machine-output contracts.

The parser is the census. This intentionally avoids a second prose manifest
that can retain deleted commands or point at tests which no longer exist.
Route classification, disclosure, and the approved target live in
``test_cli_surface_census`` and ``test_cli_target_surface``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from daecore.cli import machine

_SRC = Path(__file__).resolve().parents[2] / 'src' / 'daecore'
_INTERNAL_MACHINE_ONLY = {'serve', '_drift-plan'}
"""Internal routes exempt from the published machine manifest.

Every name here must still parse, or the exemption silently drops a live
route's manifest requirement — which is exactly what a retired route left
behind does.
"""


def test_every_invocable_route_declares_its_own_handler(routes):
    """A leaf may not borrow the handler its parent group set as a default.

    ``reports`` sets ``reports_func`` on the group parser so the bare form
    works; argparse layers that default onto every child, so a leaf wired
    without its own handler used to dispatch to its sibling instead of failing.
    """
    assert routes
    orphans = [r.spelling for r in routes if r.invocable and r.handler is None]
    assert not orphans, f'invocable routes with no owned handler: {orphans}'
    assert all(callable(r.handler) for r in routes if r.invocable)


def test_machine_manifest_exactly_matches_live_json_capable_routes(routes):
    classes = (machine.CONTRACTED, machine.DIRECT_CONTRACTED, machine.UNSTABLE)
    assert not any(a & b for i, a in enumerate(classes) for b in classes[i + 1 :])
    live = {r.spelling for r in routes if r.invocable}
    stale = _INTERNAL_MACHINE_ONLY - live
    assert not stale, f'exemptions for routes that no longer parse: {sorted(stale)}'
    capable = {r.spelling for r in routes if r.invocable and r.json_capable}
    assert set().union(*classes) == capable - _INTERNAL_MACHINE_ONLY


def test_cli_modules_have_no_unclassified_direct_output_calls():
    """Human chrome uses term; plain data uses the explicit data emitter."""

    cli_root = _SRC / 'cli'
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
