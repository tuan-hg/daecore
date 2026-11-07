"""The file a launcher runs to give a release control of an install, update or repair.

The launcher stages a release and runs this file on its own Python, so every install meets
the newest release's code before anything it already holds. Its request is one JSON file,
and that request and the exit codes are a contract with launchers already on machines:
a later release may add fields and may not remove or rename one. Exit 0 means finished,
exit 1 means failed with the reason printed, and any other code passes through.

This is the only part of a release that runs on a launcher's Python, which can be any
version from 3.12 up and holds nothing but uv, so it imports the standard library alone and
stays valid on 3.12. It fetches the uv and the exact Python this release locks, makes a
small environment on that Python, and continues there. Nothing it does depends on a runtime
or a managed Python already being healthy, so it can repair the loss of either.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

_LISTS = Path(__file__).resolve().parent / '_release'
_CONTINUE = (
    'import sys; sys.path.insert(0, sys.argv[1]); from daecore import release_install; '
    'sys.exit(release_install.main(sys.argv[2]))'
)


class _Failed(RuntimeError):
    """A step failed; its message says what happened."""


def _uv(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> str:
    """Run one uv step quietly; its output is shown only when it fails."""
    done = subprocess.run(
        command, cwd=cwd, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding='utf-8',
        errors='replace', check=False, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if done.returncode:
        raise _Failed(done.stderr.strip() or done.stdout.strip() or f'uv {command[1]} exited {done.returncode}')
    return done.stdout


def _private_folder(staging: Path) -> Path:
    """An empty folder to run uv from, so no project's settings around the caller can redirect it."""
    folder = staging / 'handover'
    folder.mkdir()
    (folder / 'uv.toml').write_text('', encoding='utf-8')
    (folder / 'pyproject.toml').write_text(
        '[project]\nname = "daecore-handover"\nversion = "0"\n[tool.uv.workspace]\nmembers = []\n', encoding='utf-8',
    )
    return folder


def _locked_uv(request: dict, staging: Path, folder: Path) -> str:
    """The uv this release was tested with, fetched by whichever uv the launcher holds.

    uv's list of Python versions is frozen per uv release, so the launcher's uv only ever
    has to fetch this one, which knows the Python the lock names.
    """
    tools = staging / 'tools'
    _uv([request['uv'], 'pip', 'install', '--python', request['launcher_python'], '--no-deps', '--require-hashes',
         '--only-binary', ':all:', '--target', str(tools), '-r', str(_LISTS / 'tools.lock')], cwd=folder)
    return str(tools / 'bin' / ('uv.exe' if os.name == 'nt' else 'uv'))


def _managed_python(uv: str, root: Path, folder: Path) -> str:
    """Install the exact Python the lock names, in a folder only Daecore uses."""
    version = (_LISTS / 'python-version').read_text(encoding='utf-8').strip()
    root.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'UV_PYTHON_INSTALL_DIR': str(root)}
    _uv([uv, 'python', 'install', version, '--no-bin', '--no-registry'], cwd=folder, env=env)
    return _uv([uv, 'python', 'find', '--python-preference', 'only-managed', '--no-project', version],
               cwd=folder, env=env).strip()


def _small_environment(uv: str, python: str, staging: Path, folder: Path) -> str:
    """An environment on the managed Python holding what the rest of the install imports."""
    environment = staging / 'environment'
    _uv([uv, 'venv', '--no-python-downloads', '--python', python, str(environment)], cwd=folder)
    interpreter = str(environment / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python'))
    _uv([uv, 'pip', 'install', '--python', interpreter, '--no-deps', '--require-hashes', '--only-binary', ':all:',
         '-r', str(_LISTS / 'handover.lock')], cwd=folder)
    return interpreter


def console_handoff_kwargs() -> dict:
    """Keep the next stage on this console, or on a windowless host's pipes."""
    if os.name != 'nt':
        return {}
    import ctypes

    console_window = ctypes.windll.kernel32.GetConsoleWindow
    console_window.restype = ctypes.c_void_p
    if console_window():
        return {'creationflags': 0}
    kwargs = {'creationflags': subprocess.CREATE_NO_WINDOW}
    for name in ('stdin', 'stdout', 'stderr'):
        stream = getattr(sys, name, None)
        try:
            os.fstat(stream.fileno())
        except (AttributeError, OSError, TypeError, ValueError):
            stream = subprocess.DEVNULL
        kwargs[name] = stream
    return kwargs


def _wait_for_child(command: list[str], **options) -> int:
    """Run the next stage on this terminal and return its exit code; an interrupt is the child's to handle.

    The launcher's ``wait_for_child`` does the same. This file cannot import it, because it
    also runs from a recovery kit under whatever launcher is on the machine.
    """
    with subprocess.Popen(command, **console_handoff_kwargs(), **options) as child:
        while True:
            try:
                return child.wait()
            except KeyboardInterrupt:
                continue


def _surviving_candidate() -> str | None:
    """The interpreter of the update this recovery kit belongs to, if it is still there.

    Recovery needs nothing fetched then, which is how a machine with no network finishes.
    """
    try:
        request = json.loads((Path(__file__).resolve().parents[2] / 'request.json').read_text(encoding='utf-8'))
        interpreter = Path(request['candidate']) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return str(interpreter) if interpreter.is_file() else None


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    request = json.loads(Path(arguments[0]).read_text(encoding='utf-8'))
    staging = Path(request['staging'])
    interpreter = _surviving_candidate() if request['mode'] == 'recover' else None
    if interpreter is None:
        if not request.get('uv'):
            # Only a recovery kit is run by a launcher that has lost its uv, and its candidate is gone too.
            print('daecore: the uv Daecore installs with is missing; reinstall the Daecore command', file=sys.stderr)
            return 1
        try:
            folder = _private_folder(staging)
            uv = _locked_uv(request, staging, folder)
            python = _managed_python(uv, Path(request['python_root']), folder)
            interpreter = _small_environment(uv, python, staging, folder)
        except (_Failed, OSError) as exc:
            print(f'daecore: could not prepare the install: {exc}', file=sys.stderr)
            return 1
        request = {**request, 'uv': uv, 'python': python}
    continued = staging / 'install-request.json'
    continued.write_text(json.dumps(request), encoding='utf-8')
    package_parent = str(Path(__file__).resolve().parent.parent)
    return _wait_for_child([interpreter, '-I', '-c', _CONTINUE, package_parent, str(continued)])


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        # Interrupted while preparing, before the next stage had the terminal.
        raise SystemExit(130) from None
