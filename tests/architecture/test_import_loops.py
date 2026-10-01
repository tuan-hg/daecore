"""Import-loop guards over src/daecore.

``_import_graph`` builds the module graph from every runtime import: module
level and deferred, absolute and relative, and the registered string routes;
``if TYPE_CHECKING:`` imports are excluded.

- Inside each top-level package, the modules that sit in any loop must equal
  ``_baselines/import_loops.json``. A module joining a loop fails, and a module
  that left every loop must leave the baseline in the same change, so a split
  that turns one loop into two still has to shrink the set.
- A loop of module-level imports never crosses a top-level package; none does
  today, so this needs no baseline.
- Across packages, the package pairs joined only by deferred or string
  imports that close a package-level loop must equal
  ``_baselines/deferred_package_loop_pairs.json``. A new deferred import that
  joins two packages on a loop for the first time fails, and a pair that left
  every loop must leave the baseline. ``test_layering`` holds the module-level
  package edges; ``test_import_edges`` also lists the files behind the deferred
  pairs that run against them.

Regenerate both baselines with

    python -m tests.architecture.test_import_loops --write [--rename MAP]

which refuses to grow either; MAP carries module moves and renamed package
pairs (``tests/architecture/_renames.py``), and an entry split in the map may
keep its place in one of its parts only.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pytest

from tests.architecture import _census, _import_graph, _renames

BASELINE_PATH = Path(__file__).parent / '_baselines' / 'import_loops.json'
PAIRS_PATH = Path(__file__).parent / '_baselines' / 'deferred_package_loop_pairs.json'
_USAGE = 'usage: python -m tests.architecture.test_import_loops --write [--rename MAP]'


def _baseline() -> dict[str, list[str]]:
    return json.loads(BASELINE_PATH.read_text(encoding='utf-8'))


def _diff(current: dict[str, list[str]], baseline: dict[str, list[str]]) -> list[str]:
    problems: list[str] = []
    for package, modules in current.items():
        joined = sorted(set(modules) - set(baseline.get(package, ())))
        if joined:
            problems.append(f'{package}: modules joined an import loop: {joined}')
    for package, modules in baseline.items():
        left = sorted(set(modules) - set(current.get(package, ())))
        if left:
            problems.append(f'{package}: modules left every loop; shrink the baseline: {left}')
    return problems


def test_import_loops_match_the_baseline():
    problems = _diff(_import_graph.loops_by_package(), _baseline())
    assert not problems, (
        f'import loops drifted from {BASELINE_PATH.name}:\n' + '\n'.join(problems)
    )


def _recorded_pairs() -> list[str]:
    return json.loads(PAIRS_PATH.read_text(encoding='utf-8'))


def test_deferred_package_loop_pairs_match_the_baseline():
    current = set(_import_graph.deferred_package_loop_pairs())
    recorded = set(_recorded_pairs())
    problems = []
    if current - recorded:
        problems.append(f'deferred imports newly close a package loop: {sorted(current - recorded)}')
    if recorded - current:
        problems.append(
            f'pairs left every package loop; shrink the baseline: {sorted(recorded - current)}'
        )
    assert not problems, f'package loop pairs drifted from {PAIRS_PATH.name}:\n' + '\n'.join(problems)


def test_no_module_level_loop_crosses_packages():
    crossing = _import_graph.module_level_loops_across_packages()
    assert not crossing, (
        'module-level imports form a loop across top-level packages; move the '
        f'shared code below both: {crossing}'
    )


def test_dynamic_import_sites_are_registered():
    found = _import_graph.import_graph().dynamic_sites
    registered = set(_import_graph.DYNAMIC_IMPORT_SITES)
    assert found == registered, (
        'a dynamic import computes its target at run time; register the site '
        'and the route that supplies its targets in _import_graph.DYNAMIC_IMPORT_SITES\n'
        f'unregistered: {sorted(found - registered)}\n'
        f'gone: {sorted(registered - found)}'
    )


def test_every_registered_string_route_is_found():
    routes = _import_graph.import_graph().string_routes
    registered = {route for route in _import_graph.DYNAMIC_IMPORT_SITES.values() if route}
    empty = sorted(route for route in registered | {'literal_imports'} if not routes.get(route))
    assert not empty, f'string routes the census no longer finds: {empty}'


def test_memory_implementation_never_imports_the_cli_adapter_layer():
    violations: list[str] = []
    memory_root = _census.SRC / 'memory'
    for path in memory_root.rglob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                target = node.module or ''
                if target == 'daecore.cli' or target.startswith('daecore.cli.'):
                    violations.append(f'{path.relative_to(_census.REPO)}:{node.lineno}')
            elif isinstance(node, ast.Import):
                if any(
                    alias.name == 'daecore.cli'
                    or alias.name.startswith('daecore.cli.')
                    for alias in node.names
                ):
                    violations.append(f'{path.relative_to(_census.REPO)}:{node.lineno}')
    assert not violations, (
        'memory owns durable classifier orchestration; CLI modules may adapt '
        f'it, but memory must not import them: {violations}'
    )


def _tree(tmp_path, monkeypatch, files: dict[str, str]):
    src = tmp_path / 'daecore'
    paths = []
    for relative, body in files.items():
        path = src / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding='utf-8')
        paths.append(path)
    monkeypatch.setattr(_census, 'SRC', src)
    monkeypatch.setattr(_census, 'source_python_files', lambda: sorted(paths))
    return _import_graph.build_import_graph()


def test_relative_deferred_and_submodule_imports_are_edges(tmp_path, monkeypatch):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '',
        'pkg/__init__.py': '',
        'pkg/a.py': 'from . import b\ndef later():\n    from .c import thing\n',
        'pkg/b.py': 'from daecore.pkg import c\n',
        'pkg/c.py': 'import daecore.pkg.a\nthing = 1\n',
    })

    assert graph.edges['daecore.pkg.a'] == {
        'daecore.pkg.b': frozenset({'module'}),
        'daecore.pkg.c': frozenset({'deferred'}),
    }
    assert graph.edges['daecore.pkg.b'] == {'daecore.pkg.c': frozenset({'module'})}
    assert _import_graph.loops_by_package(graph) == {
        'pkg': ['daecore.pkg.a', 'daecore.pkg.b', 'daecore.pkg.c'],
    }


def test_type_checking_imports_are_not_edges_but_their_else_branch_is(tmp_path, monkeypatch):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '',
        'pkg/__init__.py': '',
        'pkg/a.py': (
            'import typing\n'
            'if typing.TYPE_CHECKING:\n    from daecore.pkg import b\n'
            'else:\n    from daecore.pkg import c\n'
        ),
        'pkg/b.py': 'from daecore.pkg import a\n',
        'pkg/c.py': '',
    })

    assert graph.edges['daecore.pkg.a'] == {'daecore.pkg.c': frozenset({'module'})}
    assert _import_graph.loops_by_package(graph) == {}


def test_an_outside_import_runs_the_target_package_init_first(tmp_path, monkeypatch):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '',
        'pkg/__init__.py': 'from daecore.pkg.store import Store\n',
        'pkg/store.py': 'class Store:\n    pass\n',
        'other/__init__.py': '',
        'other/user.py': 'from daecore.pkg.store import Store\n',
        'pkg/inner.py': 'from daecore.pkg.store import Store\n',
    })

    assert set(graph.edges['daecore.other.user']) == {'daecore.pkg', 'daecore.pkg.store'}
    # A module inside the package already runs under its initialized parent.
    assert set(graph.edges['daecore.pkg.inner']) == {'daecore.pkg.store'}


def test_process_targets_and_code_strings_are_cross_runtime_references(tmp_path, monkeypatch):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '',
        'pkg/__init__.py': '',
        'pkg/probe.py': (
            'import sys\n'
            'COMMAND = [sys.executable, "-m", "daecore.pkg.target"]\n'
            'CODE = "from daecore.pkg.status import build\\nprint(build())"\n'
            'SELF = [sys.executable, "-I", "-m", __name__, "--protocol"]\n'
        ),
        'pkg/target.py': '',
        'pkg/status.py': '',
    })

    assert graph.edges['daecore.pkg.probe'] == {}
    assert graph.cross_runtime['daecore.pkg.probe'] == frozenset({
        'daecore.pkg.target', 'daecore.pkg.status', 'daecore.pkg.probe',
    })


def test_string_routes_are_edges_and_stale_ones_fail(tmp_path, monkeypatch):
    files = {
        '__init__.py': '',
        'cli/__init__.py': '',
        'cli/parser/__init__.py': '',
        'cli/parser/handlers.py': 'class LazyHandler:\n    pass\n',
        'cli/parser/groups.py': (
            'from daecore.cli.parser import handlers\n'
            'from daecore.cli.parser.handlers import LazyHandler as lazy\n'
            "HANDLERS = {'go': lazy('go_commands', 'cmd_go'),\n"
            "            'stop': lazy(module='stop_commands', name='cmd_stop'),\n"
            "            'wait': handlers.LazyHandler('wait_commands', 'cmd_wait')}\n"
        ),
        'cli/go_commands.py': '',
        'cli/stop_commands.py': '',
        'cli/wait_commands.py': '',
        'server/__init__.py': '',
        'server/app.py': (
            'from importlib import import_module\n'
            "import_module('daecore.server.tools')\n"
        ),
        'server/tools.py': '',
    }
    graph = _tree(tmp_path, monkeypatch, files)
    assert graph.string_routes['cli_lazy_handlers'] == frozenset({
        ('daecore.cli.parser.groups', 'daecore.cli.go_commands'),
        ('daecore.cli.parser.groups', 'daecore.cli.stop_commands'),
        ('daecore.cli.parser.groups', 'daecore.cli.wait_commands'),
    })
    groups = graph.edges['daecore.cli.parser.groups']
    assert groups['daecore.cli.go_commands'] == frozenset({'string', 'deferred'})
    # A literal import at module level loads its target when the module loads.
    assert graph.edges['daecore.server.app']['daecore.server.tools'] == frozenset({'string', 'module'})

    files['cli/parser/groups.py'] = files['cli/parser/groups.py'].replace("'wait_commands'", "'gone'")
    with pytest.raises(AssertionError, match='stale'):
        _tree(tmp_path, monkeypatch, files)


@pytest.mark.parametrize('alias', [
    'from importlib import import_module as load',
    'from builtins import __import__ as load',
    'from importlib._bootstrap import __import__ as load',
], ids=['importlib', 'builtins', 'import-machinery'])
def test_a_literal_import_through_an_aliased_importer_is_a_route(tmp_path, monkeypatch, alias):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '', 'pkg/__init__.py': '', 'pkg/peer.py': '',
        'pkg/loader.py': f"{alias}\nload('daecore.pkg.peer')\n",
    })

    assert graph.string_routes['literal_imports'] == frozenset({('daecore.pkg.loader', 'daecore.pkg.peer')})
    assert graph.dynamic_sites == frozenset()


def test_a_registration_without_a_module_literal_fails(tmp_path, monkeypatch):
    with pytest.raises(AssertionError, match='string literal'):
        _tree(tmp_path, monkeypatch, {
            '__init__.py': '',
            'cli/__init__.py': '',
            'cli/parser/__init__.py': '',
            'cli/parser/handlers.py': 'class LazyHandler:\n    pass\n',
            'cli/parser/groups.py': (
                'from daecore.cli.parser.handlers import LazyHandler\n'
                "NAME = 'go_commands'\n"
                "HANDLERS = {'go': LazyHandler(module=NAME, name='cmd_go')}\n"
            ),
        })


@pytest.mark.parametrize('body', [
    'import daecore.pkg.gone\n',
    'from daecore.pkg.gone import thing\n',
    'def later():\n    from .gone import thing\n',
    'from daecore.pkg import gone\n',
    'import sys\nCOMMAND = [sys.executable, "-m", "daecore.pkg.gone"]\n',
    'CODE = "import daecore.pkg.gone"\n',
], ids=['import', 'from-import', 'relative', 'unbound-name', 'process-target', 'code-string'])
def test_a_name_that_is_no_module_fails(tmp_path, monkeypatch, body):
    with pytest.raises(AssertionError, match='stale import or string'):
        _tree(tmp_path, monkeypatch, {
            '__init__.py': '', 'pkg/__init__.py': '', 'pkg/user.py': body,
        })


@pytest.mark.parametrize(('init', 'bound'), [
    ('gone = 1\n', True),
    ('from .impl import thing as gone\n', True),
    ('try:\n    from .impl import thing\nexcept ImportError:\n    gone = None\n', True),
    ('def __getattr__(name):\n    raise AttributeError(name)\n', True),
    ('from .impl import *\n', True),
    ('from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    gone = 1\n', False),
    ('def helper():\n    gone = 1\n', False),
    ('gone: int = 1\n', True),
    ('gone: int\n', False),
], ids=[
    'assigned', 'imported', 'in-try', 'module-getattr', 'star', 'typing-only', 'local',
    'annotated-value', 'annotation-only',
])
def test_a_from_import_needs_the_name_bound_in_that_module(tmp_path, monkeypatch, init, bound):
    files = {
        '__init__.py': '', 'pkg/__init__.py': init, 'pkg/impl.py': 'thing = 1\n',
        'pkg/user.py': 'from daecore.pkg import gone\n',
    }
    if bound:
        graph = _tree(tmp_path, monkeypatch, files)
        assert graph.edges['daecore.pkg.user'] == {'daecore.pkg': frozenset({'module'})}
    else:
        with pytest.raises(AssertionError, match='daecore.pkg.gone'):
            _tree(tmp_path, monkeypatch, files)


def test_decorators_and_default_values_load_when_the_def_runs(tmp_path, monkeypatch):
    # Python evaluates decorators and default values while defining the
    # function, at module import; only the body is deferred.
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '',
        'a.py': (
            'from importlib import import_module\n'
            "def value(x=import_module('daecore.b')):\n"
            "    return import_module('daecore.e')\n"
            "pick = lambda y=import_module('daecore.c'): y\n"
            "@import_module('daecore.d').mark\n"
            'def marked():\n    pass\n'
        ),
        'b.py': '', 'c.py': '', 'd.py': 'def mark(f):\n    return f\n', 'e.py': '',
    })

    edges = graph.edges['daecore.a']
    assert {target: edges[target] for target in ('daecore.b', 'daecore.c', 'daecore.d')} == {
        target: frozenset({'string', 'module'}) for target in ('daecore.b', 'daecore.c', 'daecore.d')
    }
    assert edges['daecore.e'] == frozenset({'string', 'deferred'})


@pytest.mark.parametrize(('body', 'site'), [
    ('import importlib\ndef load(name):\n    return importlib.import_module(name)\n', 'load'),
    ('from importlib import import_module as fetch\ndef load(name):\n    return fetch(name)\n', 'load'),
    ('import importlib\nLOADER = importlib.import_module\n', ''),
    ("import importlib\ndef load():\n    return importlib.import_module('.peer', __package__)\n", 'load'),
    ("def load():\n    return __import__('daecore', fromlist=['pkg'])\n", 'load'),
    ("def load():\n    return __import__('peer', globals(), None, (), 1)\n", 'load'),
    ("from builtins import __import__ as load\ndef load_peer():\n    return load('daecore', fromlist=['pkg'])\n",
     'load_peer'),
    ("from _frozen_importlib import __import__ as load\ndef load_peer():\n"
     "    return load('daecore', fromlist=['pkg'])\n", 'load_peer'),
], ids=['computed', 'aliased', 'passed-on', 'relative', 'fromlist', 'level', 'aliased-fromlist',
        'machinery-fromlist'])
def test_an_unregistered_dynamic_import_site_is_found(tmp_path, monkeypatch, body, site):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '', 'pkg/__init__.py': '', 'pkg/peer.py': '', 'pkg/loader.py': body,
    })

    assert graph.dynamic_sites == frozenset({('daecore.pkg.loader', site)})


def test_deferred_pairs_are_recorded_only_where_they_close_a_package_loop(tmp_path, monkeypatch):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '',
        'store/__init__.py': '',
        'store/core.py': 'def later():\n    from daecore.cli import commands\n',
        'cli/__init__.py': '',
        'cli/commands.py': 'from daecore.store import core\n',
        'report/__init__.py': '',
        'report/view.py': 'def later():\n    from daecore.store import core\n',
        'term.py': 'def later():\n    from daecore.cli import commands\n',
        'cli/output.py': 'def later():\n    from daecore import term\n',
    })

    # store->cli closes cli->store; term and cli close each other lazily in
    # both directions; report->store is lazy but nothing leads back to report.
    assert _import_graph.deferred_package_loop_pairs(graph) == [
        'cli->term', 'store->cli', 'term->cli',
    ]


def test_a_module_level_loop_across_packages_is_found(tmp_path, monkeypatch):
    graph = _tree(tmp_path, monkeypatch, {
        '__init__.py': '',
        'memory/__init__.py': '',
        'memory/probe_a.py': 'from daecore.inference import probe_b\n',
        'inference/__init__.py': '',
        'inference/probe_b.py': 'from daecore.memory import probe_a\n',
        'inference/probe_c.py': 'def later():\n    from daecore.memory import probe_d\n',
        'memory/probe_d.py': 'from daecore.inference import probe_c\n',
    })

    assert _import_graph.module_level_loops_across_packages(graph) == [
        ['daecore.inference.probe_b', 'daecore.memory.probe_a'],
    ]


def write_baseline(renames: _renames.RenameMap = _renames.EMPTY) -> int:
    current = _import_graph.loops_by_package()
    pairs = _import_graph.deferred_package_loop_pairs()
    growth = []
    if BASELINE_PATH.exists():
        growth += _renames.unaccounted(
            [module for modules in _baseline().values() for module in modules],
            [module for modules in current.values() for module in modules],
            renames.module,
        )
    if PAIRS_PATH.exists():
        growth += _renames.unaccounted(_recorded_pairs(), pairs, renames.pair)
    if growth:
        print(
            'refusing to grow the baselines; new loop members or package pairs:\n'
            + '\n'.join(sorted(growth)),
            file=sys.stderr,
        )
        return 1
    BASELINE_PATH.write_text(json.dumps(current, indent=1) + '\n', encoding='utf-8')
    PAIRS_PATH.write_text(json.dumps(pairs, indent=1) + '\n', encoding='utf-8')
    members = sum(len(modules) for modules in current.values())
    print(
        f'wrote {BASELINE_PATH.name} ({len(current)} packages, {members} modules in loops) '
        f'and {PAIRS_PATH.name} ({len(pairs)} package pairs)'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(write_baseline(_renames.writer_arguments(sys.argv[1:], _USAGE)))
