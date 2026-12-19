"""Every process that can admit operations installs the daemon side's operation hooks when it starts.

The hooks (``daecore.daemon.operation_hooks``) carry the barrier reader, the recovery adapters and the event
log. An entry that forgets the installation fails closed: admission refuses its work that must respect
maintenance, recovery refuses, and its operation events are dropped. This guard finds every way the source
starts a Python process, a module run as ``__main__``, a ``-c`` script, a command built by
``daecore.subprocesses`` and a ``multiprocessing`` spawn, and requires each to be listed here, either with the
function that installs the hooks or with why that process never admits an operation. A new way to start a
process fails until someone decides which.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import PurePosixPath

from tests.architecture import _census


@dataclass(frozen=True)
class Installs:
    """The process installs the hooks in this function before it admits anything."""

    path: str
    function: str


_CLI = Installs('src/daecore/cli/entry.py', 'main')
_MCP = Installs('src/daecore/scripts/mcp_launcher.py', '_route_and_run')

# Files run as __main__ (by -m, runpy or a host running the file).
MAIN_BLOCKS = {
    'src/daecore/__main__.py': 'hands off to the selected runtime, whose command line installs the hooks',
    'src/daecore/_handover.py': "runs on the launcher's own Python, which holds no Daecore runtime",
    'src/daecore/cli/__main__.py': _CLI,
    'src/daecore/document_extraction/entry.py': 'decodes bytes from a pipe and returns native units to its parent',
    'src/daecore/document_extraction/probe_entry.py': 'runs one installed decoder protection check for its parent',
    'src/daecore/document_extraction/windows_probe_owner.py': 'holds one checked decoder open until its parent kills it',
    'src/daecore/entry.py': Installs('src/daecore/entry.py', '_start'),
    'src/daecore/relay.py': 'the generated relay imports no Daecore module',
    'src/daecore/relay_support/broker_entry.py': 'starts the selected service in a Windows broker and admits no operation',
    'src/daecore/scripts/mcp_launcher.py': _MCP,
    'src/daecore/setup/refresh_snapshot.py': Installs('src/daecore/setup/refresh_snapshot.py', 'main'),
    'src/daecore/testing/launch.py': 'starts a test command under a test-launch lease and admits nothing itself',
    'src/daecore/transfer/_verify.py': Installs('src/daecore/transfer/_verify.py', 'main'),
}

# Files that start a Python process with -c: what that script runs.
CODE_SCRIPTS = {
    'src/daecore/document_extraction/probe_entry.py': 'the process-creation canary exits with a known status',
    'src/_daecore_entry.py': (_CLI, _MCP),  # the command line or the MCP launcher it redirects to
    'src/daecore/_handover.py': "continues an install in the hand-over environment, which holds no operations",
    'src/daecore/cli/commands/update/installed_runtime.py': "reads the candidate runtime's version from its package metadata",
    'src/daecore/daemon/runtime/_seed_launcher.py': "asks a runtime's launcher for its version",
    'src/daecore/daemon/update/proof.py': Installs('src/daecore/server/proof_process.py', 'main'),
    'src/daecore/release_install.py': _CLI,
    'src/daecore/runtime_enrollment.py': "reads one interpreter's library path",
    'src/daecore/subprocesses.py': 'builds the commands its callers start; each caller is listed with them',
}

# The builders in daecore.subprocesses: a module command must name a module listed in MAIN_BLOCKS, and a file
# that builds any other command is listed here with what that script runs.
_BUILDERS = ('python_command', 'python_module_command', 'runtime_check_command')
_BUILDER_HOME = 'src/daecore/subprocesses.py'
BUILT_SCRIPTS = {
    'src/daecore/inference/accelerator.py': 'lists the ONNX execution providers in a child',
    'src/daecore/inference/hardware.py': 'probes the graphics device in a child',
    'src/daecore/inference/probe.py': 'runs one hardware probe in a child for the execution profile',
}

# Files that start a multiprocessing spawn: what the child runs.
SPAWNS = {
    'src/daecore/inference/sessions/_worker_transport.py': 'runs model sessions for its parent and admits nothing',
    'src/daecore/workspace/probes.py': 'probes one filesystem path for its parent',
}


def _is_main_guard(node: ast.AST) -> bool:
    test = getattr(node, 'test', None)
    return (
        isinstance(node, ast.If) and isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name) and test.left.id == '__name__'
        and any(isinstance(item, ast.Constant) and item.value == '__main__' for item in test.comparators)
    )


def _starts_code_script(tree: ast.AST) -> bool:
    """Whether a command line holds `-c`, written in a list or tuple or passed to a call that builds one."""
    for node in ast.walk(tree):
        items = node.elts if isinstance(node, ast.List | ast.Tuple) else node.args if isinstance(node, ast.Call) else ()
        if any(isinstance(item, ast.Constant) and item.value == '-c' for item in items):
            return True
    return False


def _starts_spawn(tree: ast.AST) -> bool:
    """Whether a multiprocessing process is created with a target to run (a psutil handle takes none)."""
    return any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'Process'
        and any(keyword.arg == 'target' for keyword in node.keywords)
        for node in ast.walk(tree)
    )


def _builder_starts(tree: ast.AST) -> tuple[bool, set[str]]:
    """Whether the file builds a script command, and the modules its module commands name."""
    script, modules = False, set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', None)
        if name not in _BUILDERS:
            continue
        first = node.args[0] if node.args else None
        if name == 'python_module_command' and isinstance(first, ast.Constant) and isinstance(first.value, str):
            modules.add(first.value)
        else:
            script = True
    return script, modules


def _module_file(module: str) -> str:
    """The file a module command runs: a package's __main__.py, or the module itself."""
    path = PurePosixPath('src', *module.split('.'))
    package = path / '__main__.py'
    return package.as_posix() if (_census.REPO / package).is_file() else f'{path}.py'


def _census_of_starts() -> dict[str, set[str]]:
    found: dict[str, set[str]] = {'main': set(), 'code': set(), 'spawn': set(), 'built': set(), 'modules': set()}
    for path in sorted((_census.REPO / 'src').rglob('*.py')):
        if '__pycache__' in path.parts:
            continue
        tree = ast.parse(path.read_bytes())
        relative = path.relative_to(_census.REPO).as_posix()
        if any(_is_main_guard(node) for node in tree.body):
            found['main'].add(relative)
        if _starts_code_script(tree):
            found['code'].add(relative)
        if _starts_spawn(tree):
            found['spawn'].add(relative)
        if relative != _BUILDER_HOME:
            script, modules = _builder_starts(tree)
            if script:
                found['built'].add(relative)
            found['modules'] |= {_module_file(module) for module in modules}
    return found


def _installs(entry: Installs) -> bool:
    """Whether the function's own body imports the daemon side's operation hooks and then calls their install,
    before anything returns. A call in a branch, in a nested function or after a return can be skipped."""
    tree = ast.parse((_census.REPO / entry.path).read_bytes())
    function = next((node for node in ast.walk(tree)
                     if isinstance(node, ast.FunctionDef) and node.name == entry.function), None)
    if function is None:
        return False
    imported = False
    for statement in function.body:
        if isinstance(statement, ast.Return):
            return False
        if (isinstance(statement, ast.ImportFrom) and statement.module == 'daecore.daemon'
                and any(alias.name == 'operation_hooks' and alias.asname is None for alias in statement.names)):
            imported = True
        elif imported and _is_install_call(statement):
            return True
    return False


def _is_install_call(statement: ast.stmt) -> bool:
    call = statement.value if isinstance(statement, ast.Expr) else None
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == 'install'
            and isinstance(call.func.value, ast.Name) and call.func.value.id == 'operation_hooks')


def test_every_way_to_start_a_process_is_listed():
    found = _census_of_starts()
    for kind, listed in (('main', MAIN_BLOCKS), ('code', CODE_SCRIPTS), ('spawn', SPAWNS), ('built', BUILT_SCRIPTS)):
        assert sorted(found[kind] - set(listed)) == [], (
            f'a new {kind} process start: list it with the function that installs the operation hooks, '
            'or with why it never admits an operation'
        )
        assert sorted(set(listed) - found[kind]) == [], f'listed {kind} process starts that no longer exist'
    assert sorted(found['modules'] - set(MAIN_BLOCKS)) == [], 'a module command names a module MAIN_BLOCKS omits'


def test_each_listed_process_installs_the_hooks_or_says_why_not():
    entries = [item for entry in (*MAIN_BLOCKS.values(), *CODE_SCRIPTS.values(), *SPAWNS.values(),
                                  *BUILT_SCRIPTS.values())
               for item in (entry if isinstance(entry, tuple) else (entry,))]
    missing = sorted({f'{entry.path}::{entry.function}' for entry in entries
                      if isinstance(entry, Installs) and not _installs(entry)})
    assert missing == [], f'these entries no longer install the operation hooks: {missing}'
    assert all(isinstance(entry, Installs) or entry.strip() for entry in entries)


def test_a_function_without_the_installation_is_found(tmp_path, monkeypatch):
    source = tmp_path / 'src' / 'daecore' / 'example.py'
    source.parent.mkdir(parents=True)
    source.write_text('def main():\n    from daecore.daemon import operation_hooks\n', encoding='utf-8')
    monkeypatch.setattr(_census, 'REPO', tmp_path)

    assert not _installs(Installs('src/daecore/example.py', 'main'))
    imported = 'def main():\n    from daecore.daemon import operation_hooks\n'
    for skipped in ('    if False:\n        operation_hooks.install()\n',
                    '    return\n    operation_hooks.install()\n',
                    '    def later():\n        operation_hooks.install()\n'):
        source.write_text(imported + skipped, encoding='utf-8')
        assert not _installs(Installs('src/daecore/example.py', 'main')), skipped
    source.write_text(imported + '    operation_hooks.install()\n', encoding='utf-8')
    assert _installs(Installs('src/daecore/example.py', 'main'))
