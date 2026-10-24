"""Nothing Daecore starts may open a visible window.

Every process start in the shipped package and the launcher stub names its
Windows no-window policy (``no_window_kwargs()``, ``console_handoff_kwargs()``
or ``CREATE_NO_WINDOW``). Multiprocessing constructors must use a context from
``windowless_spawn_context()``; constructor and context aliases are followed.
Venv creation must disable its implicit pip bootstrap; that bootstrap needs
an explicit no-window start, including its own pip child.
Interactive starts may share a console only after checking one exists; the
conditional policy is exercised by the console handoff tests, with no blanket
exemptions here. ``DETACHED_PROCESS`` is refused outright: a console program
started detached gets a new visible console of its own, and a windowless
interpreter needs no flag to stay hidden.

The check is lexical. A start that passes its arguments through ``**kwargs``
counts as windowless when its enclosing function names one of the no-window
spellings, because that function decides the flags.
It rejects tty-based flag decisions, including local aliases, but is not a
general interprocedural data-flow proof. Behavioral tests cover the policies.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCES = tuple(sorted((ROOT / 'src').rglob('*.py')))

_STARTERS = {
    'daecore.runtime_use': {'runtime_popen', 'runtime_run'},
    'subprocess': {'Popen', 'run', 'call', 'check_call', 'check_output'},
    'os': {
        'system', 'popen', 'startfile', 'execv', 'execve', 'execvp', 'execvpe',
        'spawnl', 'spawnle', 'spawnlp', 'spawnv', 'spawnve', 'spawnvp', 'posix_spawn',
    },
    'asyncio': {'create_subprocess_exec', 'create_subprocess_shell'},
    '_winapi': {'CreateProcess'},
    'venv': {'create', 'EnvBuilder'},
}
_NO_WINDOW = ('no_window_kwargs', 'console_handoff_kwargs', 'CREATE_NO_WINDOW', 'runtime_child')
_WORKER_CONTEXT = 'daecore.subprocesses.windowless_spawn_context()'


def _qualified(node: ast.AST, aliases: dict[str, str]) -> str:
    text = ast.unparse(node)
    if text in aliases:
        return aliases[text]
    if isinstance(node, ast.Attribute):
        return f'{_qualified(node.value, aliases)}.{node.attr}'
    if isinstance(node, ast.Call):
        return f'{_qualified(node.func, aliases)}()'
    return text


def _aliases(tree: ast.AST) -> dict[str, str]:
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for name in node.names:
                aliases[name.asname or name.name.split('.')[0]] = name.name if name.asname else name.name.split('.')[0]
        elif isinstance(node, ast.ImportFrom):
            for name in node.names:
                aliases[name.asname or name.name] = f'{node.module}.{name.name}'
    # Include self.context assignments so constructors in another method are
    # checked too. Conflicting assignments cannot prove a windowless context.
    imports = dict(aliases)
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign | ast.AnnAssign)]
    for _ in range(len(assignments) + 1):
        previous = dict(aliases)
        bindings = {name: {value} for name, value in imports.items()}
        for node in assignments:
            if node.value is None:
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                bindings.setdefault(ast.unparse(target), set()).add(_qualified(node.value, previous))
        for name, values in bindings.items():
            aliases[name] = next(iter(values)) if len(values) == 1 else '<ambiguous>'
        if aliases == previous:
            break
    return aliases

def _possible_worker_aliases(tree: ast.AST, aliases: dict[str, str]) -> set[str]:
    """Retain possible constructors even when reassignment loses their proof."""
    constructors = {'Process', 'Pool', 'SpawnProcess', 'ForkProcess', 'ForkServerProcess',
                    'Manager', 'ProcessPoolExecutor'}
    possible = {
        name.asname or name.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module or '').startswith(('multiprocessing', 'concurrent.futures'))
        for name in node.names if name.name in constructors
    }
    assignments = [node for node in ast.walk(tree) if isinstance(node, ast.Assign | ast.AnnAssign)]
    for _ in range(len(assignments) + 1):
        previous = set(possible)
        for node in assignments:
            if node.value is None:
                continue
            value = _qualified(node.value, aliases)
            if (ast.unparse(node.value) in possible
                    or isinstance(node.value, ast.Attribute) and node.value.attr in constructors
                    and value != 'psutil.Process'):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                possible.update(ast.unparse(target) for target in targets)
        if possible == previous:
            break
    return possible


def _starts(
    sources: tuple[Path, ...] = SOURCES, *, root: Path = ROOT,
) -> dict[str, list[tuple[ast.Call, str, str]]]:
    """Every Windows-reachable start, keyed by ``file::qualified function``."""
    found: dict[str, list[tuple[ast.Call, str, str]]] = {}
    for path in sources:
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source, filename=str(path))
        relative = path.relative_to(root).as_posix()
        aliases = _aliases(tree)
        possible_workers = _possible_worker_aliases(tree, aliases)

        class Visitor(ast.NodeVisitor):
            def __init__(self, source, tree, relative, aliases, possible_workers) -> None:
                self.source = source
                self.tree = tree
                self.relative = relative
                self.aliases = aliases
                self.possible_workers = possible_workers
                self.scope: list[str] = []
                self.functions: list[ast.AST] = []

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                self.scope.append(node.name)
                self.generic_visit(node)
                self.scope.pop()

            def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
                self.scope.append(node.name)
                self.functions.append(node)
                self.generic_visit(node)
                self.functions.pop()
                self.scope.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_If(self, node: ast.If) -> None:
                test = node.test
                if (
                    isinstance(test, ast.Compare)
                    and ast.unparse(test.left) == 'os.name'
                    and len(test.ops) == 1
                    and isinstance(test.ops[0], ast.Eq | ast.NotEq)
                    and isinstance(test.comparators[0], ast.Constant)
                    and test.comparators[0].value == 'nt'
                ):
                    # Only a proven platform branch is excluded. Unknown guards
                    # and every reachable Windows start remain subject to policy.
                    self.visit(test)
                    branch = node.body if isinstance(test.ops[0], ast.Eq) else node.orelse
                    for statement in branch:
                        self.visit(statement)
                else:
                    self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                func = node.func
                qualified = _qualified(func, self.aliases)
                module, _, name = qualified.rpartition('.')
                starter = name in _STARTERS.get(module, ()) or qualified in {'runtime_popen', 'runtime_run'}
                # Unknown Process/Pool receivers cannot silently evade the
                # policy. psutil.Process only inspects an existing process.
                worker = (
                    qualified.startswith('multiprocessing.') and name in {
                        'Process', 'Pool', 'SpawnProcess', 'ForkProcess', 'ForkServerProcess', 'Manager',
                    }
                ) or (
                    (name in {'Process', 'Pool', 'Manager'}
                     or isinstance(func, ast.Attribute) and func.attr in {'Process', 'Pool', 'Manager'})
                    and qualified != 'psutil.Process'
                ) or qualified == 'concurrent.futures.ProcessPoolExecutor'
                if ast.unparse(func) in self.possible_workers and not worker:
                    worker = True
                    qualified = 'multiprocessing.<unproven-constructor>'
                starter = starter or worker
                if starter:
                    owner = self.functions[-1] if self.functions else self.tree
                    key = f"{self.relative}::{'.'.join(self.scope) or '<module>'}"
                    if qualified == 'concurrent.futures.ProcessPoolExecutor':
                        context = next((keyword.value for keyword in node.keywords if keyword.arg == 'mp_context'), None)
                        qualified += f'[{_qualified(context, self.aliases) if context is not None else "default"}]'
                    found.setdefault(key, []).append(
                        (node, ast.get_source_segment(self.source, owner) or self.source, qualified),
                    )
                self.generic_visit(node)

        Visitor(source, tree, relative, aliases, possible_workers).visit(tree)
    return found


def _tty_controls_flags(owner_source: str) -> bool:
    tree = ast.parse(owner_source)
    aliases = _aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.If | ast.IfExp):
            test = _qualified(node.test, aliases)
            # Resolve names inside bool/comparison expressions as well.
            tests = [test, *(_qualified(item, aliases) for item in ast.walk(node.test))]
            if any('isatty' in item for item in tests):
                body = ast.unparse(node)
                if any(name in body for name in (*_NO_WINDOW, 'creationflags')):
                    return True
    return False


def _windowless(call: ast.Call, owner_source: str, qualified: str = '') -> bool:
    if _tty_controls_flags(owner_source):
        return False
    flags = [keyword.value for keyword in call.keywords if keyword.arg == 'creationflags']
    if qualified == '_winapi.CreateProcess' and len(call.args) > 5:
        flags.append(call.args[5])
    if any(isinstance(node, ast.Constant) and type(node.value) is int and node.value & 0x04000000
           for value in flags for node in ast.walk(value)):
        return False  # CREATE_DEFAULT_ERROR_MODE, including literal flag masks.
    if qualified == '_winapi.CreateProcess':
        return len(call.args) > 5 and 'CREATE_NO_WINDOW' in ast.unparse(call.args[5])
    if qualified in {'venv.create', 'venv.EnvBuilder'}:
        return any(
            keyword.arg == 'with_pip' and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is False for keyword in call.keywords
        )
    if qualified.startswith('concurrent.futures.ProcessPoolExecutor['):
        return qualified == f'concurrent.futures.ProcessPoolExecutor[{_WORKER_CONTEXT}]'
    if qualified.endswith(('.Process', '.Pool', 'ProcessPoolExecutor', 'Manager')) or 'multiprocessing.' in qualified:
        return qualified in {f'{_WORKER_CONTEXT}.{name}' for name in ('Process', 'Pool', 'Manager')}
    for keyword in call.keywords:
        text = ast.unparse(keyword.value)
        if keyword.arg == 'creationflags' and 'CREATE_NO_WINDOW' in text:
            return True
        if keyword.arg is None and (
            any(name in text for name in _NO_WINDOW)
            or any(name in owner_source for name in _NO_WINDOW)
        ):
            return True
    return False


def test_every_process_start_opens_no_window() -> None:
    offenders = sorted(
        site
        for site, calls in _starts().items()
        for call, owner, qualified in calls
        if not _windowless(call, owner, qualified)
    )
    assert offenders == []


def test_a_bare_console_start_has_no_implicit_exemption() -> None:
    source = 'subprocess.run(argv, env=env)'
    assert not _windowless(ast.parse(source).body[0].value, source)


def test_no_window_flag_cannot_hide_a_reset_to_default_error_mode():
    source = 'subprocess.run(argv, creationflags=subprocess.CREATE_NO_WINDOW | 0x04000000)'
    assert not _windowless(ast.parse(source).body[0].value, source)


@pytest.mark.parametrize(('source', 'safe'), [
    ('import venv\nvenv.create(target)', False),
    ('import venv as v\nv.create(target, with_pip=True)', False),
    ('from venv import create as build\nbuild(target, with_pip=False)', True),
    ('from venv import EnvBuilder\nEnvBuilder(with_pip=True)', False),
    ('import venv\nvenv.EnvBuilder(with_pip=False)', True),
])
def test_venv_bootstrap_cannot_start_implicit_children(tmp_path, source, safe):
    path = tmp_path / 'bootstrap.py'
    path.write_text(source, encoding='utf-8')
    starts = [start for values in _starts((path,), root=tmp_path).values() for start in values]
    assert len(starts) == 1
    assert _windowless(*starts[0]) is safe


@pytest.mark.parametrize(('source', 'expected'), [
    (
        "if os.name == 'nt':\n    subprocess.run(argv)\nelse:\n    os.execve(*args)",
        ['subprocess.run'],
    ),
    (
        "if os.name != 'nt':\n    os.execve(*args)\nelse:\n    subprocess.run(argv)",
        ['subprocess.run'],
    ),
    (
        'if unknown_guard:\n    subprocess.run(argv)\nelse:\n    os.execve(*args)',
        ['subprocess.run', 'os.execve'],
    ),
    ('subprocess.run(argv)\nos.execve(*args)', ['subprocess.run', 'os.execve']),
])
def test_only_proven_non_windows_branches_are_excluded(tmp_path, source, expected):
    path = tmp_path / 'platform_branches.py'
    path.write_text(source, encoding='utf-8')
    calls = [call for values in _starts((path,), root=tmp_path).values() for call, _, _ in values]
    assert [ast.unparse(call.func) for call in calls] == expected
    assert all(not _windowless(call, source) for call in calls)


@pytest.mark.parametrize(('source', 'safe'), [
    ('import multiprocessing as mp\nmp.Process(target=work)', False),
    ('from multiprocessing import Process as Worker\nWorker(target=work)', False),
    ('from multiprocessing import Pool\nPool(2)', False),
    ('import multiprocessing.pool as pools\npools.Pool(2)', False),
    ("import multiprocessing as mp\nmp.get_context('spawn').Process(target=work)", False),
    ("from multiprocessing import get_context as context\nctx = context('spawn')\nctx.Pool(2)", False),
    ("from multiprocessing.context import SpawnContext\nSpawnContext().Process(target=work)", False),
    ('from multiprocessing import Manager\nManager()', False),
    ('def launch(ctx):\n    ctx.Process(target=work)', False),
    ('from concurrent.futures import ProcessPoolExecutor as Executor\nExecutor()', False),
    ('from daecore.subprocesses import windowless_spawn_context as context\ncontext().Process(target=work)', True),
    ('from daecore.subprocesses import windowless_spawn_context\nctx = windowless_spawn_context()\nctx.Pool(2)', True),
    ('from daecore import subprocesses as policy\nctx = policy.windowless_spawn_context()\nWorker = ctx.Process\nWorker(target=work)', True),
    ('from daecore.subprocesses import windowless_spawn_context\nclass Pool:\n    def __init__(self):\n        self.ctx = windowless_spawn_context()\n    def launch(self):\n        self.ctx.Process(target=work)', True),
    ('from daecore.subprocesses import windowless_spawn_context\nfrom concurrent.futures import ProcessPoolExecutor\nctx = windowless_spawn_context()\nProcessPoolExecutor(mp_context=ctx)', True),
    ("from daecore.subprocesses import windowless_spawn_context\nimport multiprocessing\nctx = windowless_spawn_context()\nctx = multiprocessing.get_context('spawn')\nctx.Process(target=work)", False),
    ('from multiprocessing import Process as Worker\nif condition:\n    Worker = replacement\nWorker(target=work)', False),
    ('from multiprocessing import Process as Worker\nfrom daecore.subprocesses import windowless_spawn_context\nif condition:\n    Worker = windowless_spawn_context().Process\nWorker(target=work)', False),
    ('from concurrent.futures import ProcessPoolExecutor as Executor\nif condition:\n    Executor = replacement\nExecutor()', False),
    ('from daecore.subprocesses import windowless_spawn_context\nctx = windowless_spawn_context()\nWorker = ctx.Process\nif condition:\n    Worker = replacement\nWorker(target=work)', False),
])
def test_worker_constructor_policies_have_no_exemptions(tmp_path, source, safe):
    path = tmp_path / 'worker.py'
    path.write_text(source, encoding='utf-8')
    starts = [start for values in _starts((path,), root=tmp_path).values() for start in values]
    assert len(starts) == 1
    assert _windowless(*starts[0]) is safe


@pytest.mark.parametrize('decision', [
    "kwargs = no_window_kwargs() if not sys.stdout.isatty() else {}",
    "if sys.stdout.isatty():\n    kwargs = {}\nelse:\n    kwargs = no_window_kwargs()",
    "interactive = sys.stderr.isatty()\nkwargs = {} if interactive else no_window_kwargs()",
    "flags = 0 if sys.stdout.isatty() else subprocess.CREATE_NO_WINDOW\nkwargs = {'creationflags': flags}",
])
def test_isatty_cannot_choose_console_flags(decision):
    source = decision + '\nsubprocess.run(argv, **kwargs)'
    call = ast.parse(source).body[-1].value
    assert not _windowless(call, source)


@pytest.mark.parametrize(('flags', 'safe'), [
    ('0', False), ('subprocess.CREATE_NO_WINDOW', True),
    ('subprocess.CREATE_NO_WINDOW if not sys.stdout.isatty() else 0', False),
])
def test_native_process_creation_also_requires_policy(tmp_path, flags, safe):
    source = f'import _winapi\n_winapi.CreateProcess(exe, cmd, None, None, False, {flags}, env, None, None)'
    path = tmp_path / 'native.py'
    path.write_text(source, encoding='utf-8')
    starts = [start for values in _starts((path,), root=tmp_path).values() for start in values]
    assert len(starts) == 1
    assert _windowless(*starts[0]) is safe


def test_no_process_is_started_detached() -> None:
    detached = sorted(
        path.relative_to(ROOT).as_posix()
        for path in SOURCES
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
        if isinstance(node, ast.Attribute | ast.Name)
        and (getattr(node, 'attr', None) or getattr(node, 'id', None)) == 'DETACHED_PROCESS'
    )
    assert detached == []


def test_all_starts_have_an_error_mode_bootstrap_and_cannot_reset_it():
    # Package imports run __init__ before CLI, daemon or worker code. Only the
    # stdlib standalone stub and relay execute outside that package bootstrap.
    roots = ('src/_daecore_entry.py', 'src/daecore/relay.py')
    for relative in roots:
        tree = ast.parse((ROOT / relative).read_text(encoding='utf-8'))
        assert any(isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                   and ast.unparse(node.value.func) == 'suppress_windows_error_dialogs' for node in tree.body)
    package = ast.parse((ROOT / 'src/daecore/__init__.py').read_text(encoding='utf-8'))
    aliases = _aliases(package)
    assert any(isinstance(node, ast.Call) and _qualified(node.func, aliases) == 'daecore._error_mode.suppress_windows_error_dialogs'
               for node in ast.walk(package))
    assert all(site.split('::')[0].startswith('src/daecore/') or site.split('::')[0] in roots for site in _starts())
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            assert not (isinstance(node, ast.Name | ast.Attribute) and
                        (getattr(node, 'id', None) or getattr(node, 'attr', None)) == 'CREATE_DEFAULT_ERROR_MODE'), path
