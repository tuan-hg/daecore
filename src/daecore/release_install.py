"""How a release gets onto a machine: the work a handover continues with.

``_handover.py`` runs this on the exact Python the lock names, in a small environment holding
``handover.lock``. It builds a runtime from the locked lists and then lets that runtime finish
the job, so nearly all of an install or update is the new release's ordinary code.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from _daecore_entry import (
    UNINSTALL_RUNTIME_NAME,
    installed_distribution_evidence,
    managed_python_root,
    runtime_target_problem,
    select_runtime,
    wait_for_child,
)
from daecore import (
    __version__,
    file_probe,
    package_build,
    package_install,
    runtime_enrollment,
    runtime_use,
    source_build,
)
from daecore.held_lock import acquire_held_lock

_CLI = "import sys; sys.argv[0] = 'daecore'; from daecore.cli import main; sys.exit(main())"
_PLAN_SCHEMA = 1


class InstallFailed(RuntimeError):
    """A step failed; its message says what happened and what is unchanged."""


def _say(text: str) -> None:
    print(text, flush=True)


def reusable(target: Path, root: Path, version: str) -> bool:
    """A complete enrolled runtime of this version, left by an earlier attempt."""
    try:
        evidence = installed_distribution_evidence(target)
        return (runtime_target_problem(target, root) is None and evidence is not None and evidence[1] == version
                and runtime_use.runtime_use_record(target) is not None)
    except OSError:
        return False


def build_runtime(request: dict, name: str, version: str, *, install) -> Path:
    """Reuse this release's runtime, or build one beside anything an earlier attempt left."""
    root = Path(request['home']) / 'runtime'
    root.mkdir(parents=True, exist_ok=True)
    ordinal = 0
    while True:
        target = root / f'daecore-{name}{f".r{ordinal}" if ordinal else ""}'
        if not file_probe.path_exists(target, follow_symlinks=False):
            break
        if reusable(target, root, version):
            return target
        ordinal += 1
    _say(f'Installing Daecore {version}')
    package_install.create_runtime(
        target, initialize=runtime_enrollment.enroll_runtime, python=request['python'], uv=request['uv'],
    )
    install(str(package_install.runtime_executable(target, 'python')))
    return target


def _in_runtime(target: Path, *arguments: str) -> int:
    """Run a runtime's own Python, with this terminal and the launcher's handoffs."""
    python = package_install.runtime_executable(target, 'python')
    return wait_for_child([str(python), '-I', *arguments], env=dict(os.environ))


def enter_runtime(target: Path, argv: list[str]) -> int:
    return _in_runtime(target, '-c', _CLI, *argv)


def first_activation(target: Path, *source: str) -> None:
    if _in_runtime(target, '-m', 'daecore.daemon.handover_steps', 'activate', *source):
        raise InstallFailed('the new runtime could not be selected; nothing was changed')


def _update(request: dict, target: Path, *, name: str | None = None, extra: dict | None = None) -> int:
    """Let ``target`` finish the update, with what was typed so it can refuse what it does not know."""
    plan = plan_file(request, runtime_name=name or target.name[len('daecore-'):], extra=extra)
    return enter_runtime(target, [*request['argv'], '--handover', plan])


def plan_file(request: dict, *, runtime_name: str, extra: dict | None = None) -> str:
    """What the runtime finishing this update needs to know, written beside the request."""
    path = Path(request['staging']) / 'update-plan.json'
    artifact = request['artifact']
    path.write_text(json.dumps({
        'schema': _PLAN_SCHEMA, 'version': __version__, 'runtime_name': runtime_name,
        'source': artifact.get('tree'), **(extra or {}),
    }), encoding='utf-8')
    return str(path)


def _package_files(record: str) -> list[str]:
    """A distribution's own files by hash; an installer writes the rest of RECORD itself."""
    return sorted(line for line in record.splitlines() if line.startswith(('daecore/', '_daecore_entry.py,')))


def published_runtime(request: dict) -> Path:
    def install(runtime_python: str) -> None:
        package_install.install_runtime(runtime_python, requirement=f'daecore=={__version__}', uv=request['uv'])

    target = build_runtime(request, __version__, __version__, install=install)
    staged = Path(__file__).resolve().parent.parent / f'daecore-{__version__}.dist-info' / 'RECORD'
    evidence = installed_distribution_evidence(target)
    if evidence is None or _package_files(evidence[2]) != _package_files(staged.read_text(encoding='utf-8')):
        raise InstallFailed(f'the package index served different files for Daecore {__version__}')
    return target


def release_numbers(version: str) -> tuple[int, ...]:
    """The numeric release segment; a pre-release or local label names a variant of one release."""
    return tuple(int(part) for part in re.match(r'\d+(?:\.\d+)*', version).group().split('.'))


def installed_runtime(home: Path) -> tuple[Path | None, str | None]:
    target = select_runtime(home).target
    evidence = installed_distribution_evidence(target) if target is not None else None
    return target, evidence[1] if evidence is not None else None


def _pending_update(home: Path) -> dict | None:
    """An interrupted update, read tolerantly: any release back to the floor may have written it."""
    try:
        active = json.loads((home / 'runtime-update.json').read_text(encoding='utf-8'))
        folder = home / 'recovery' / 'updates' / str(active['id'])
        journal = json.loads((folder / 'request.json').read_text(encoding='utf-8'))
        return {'folder': folder, 'candidate': Path(journal['candidate']), 'version': journal['candidate_version']}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _lost_candidate(home: Path) -> dict | None:
    """An interrupted update whose candidate is gone, or ``None``."""
    pending = _pending_update(home)
    if pending is None or file_probe.path_is_file(package_install.runtime_executable(pending['candidate'], 'python')):
        return None
    return pending


def restore_candidate(request: dict) -> None:
    """Give an interrupted update its candidate back, by the release that started it.

    Everything after this reaches that candidate through the update's own journal, so only a
    lost candidate needs work here. Its release's kit rebuilds it and finishes the update.
    """
    pending = _lost_candidate(Path(request['home']))
    if pending is None:
        return
    kit = pending['folder'] / 'kit' / 'daecore' / '_handover.py'
    if not file_probe.path_is_file(kit):
        raise InstallFailed('an interrupted update lost its candidate and has no recovery kit')
    staging = Path(request['staging']) / 'recovery'
    staging.mkdir()
    path = staging / 'request.json'
    path.write_text(json.dumps({**request, 'mode': 'recover', 'staging': str(staging)}), encoding='utf-8')
    failed = wait_for_child([request['launcher_python'], '-I', str(kit), str(path)])
    # Another update may have finished it meanwhile; only a candidate still lost is this one's failure.
    if failed and _lost_candidate(Path(request['home'])) is not None:
        raise InstallFailed('the interrupted update could not be finished')


def recover(request: dict) -> int:
    """Finish this release's own interrupted update, rebuilding its candidate if it is gone."""
    pending = _pending_update(Path(request['home']))
    if pending is None:
        raise InstallFailed('there is no interrupted update to finish')
    target = pending['candidate']
    if not file_probe.path_is_file(package_install.runtime_executable(target, 'python')):
        if file_probe.path_exists(target, follow_symlinks=False):
            raise InstallFailed(f'{target} is incomplete; move it aside and run `daecore update` again')
        package_install.create_runtime(
            target, initialize=runtime_enrollment.enroll_runtime, python=request['python'], uv=request['uv'],
        )
        python = str(package_install.runtime_executable(target, 'python'))
        wheels = tuple(str(wheel) for wheel in file_probe.path_glob(pending['folder'] / 'kit' / 'wheels', '*.whl'))
        package_install.install_runtime(
            python, wheels=wheels, requirement=f'daecore=={pending["version"]}', uv=request['uv'],
        )
        restore_install_record(target, pending['folder'] / 'kit')
    return _in_runtime(target, '-m', 'daecore.daemon.handover_steps', 'finish-update')


def restore_install_record(target: Path, kit: Path) -> None:
    """Give a rebuilt candidate the install record its update was journaled with.

    An install from wheel files records the temporary folder it read them from, so two installs
    of the same wheels differ in that one entry, and the update's journal identifies its candidate
    by the whole record. The kit keeps the original record, and it goes back only once the
    package's own files match it. The update still checks those files itself before it continues.
    """
    kept = next(iter(file_probe.path_glob(kit, 'daecore-*.dist-info')), None)
    evidence = installed_distribution_evidence(target)
    if kept is None or evidence is None:
        raise InstallFailed('the rebuilt candidate has no install record to compare')
    record = (kept / 'RECORD').read_text(encoding='utf-8')
    if _package_files(evidence[2]) != _package_files(record):
        raise InstallFailed('the rebuilt candidate differs from the one the update prepared')
    info = evidence[0].parent / kept.name
    (info / 'RECORD').write_text(record, encoding='utf-8')
    origin = kept / 'direct_url.json'
    if file_probe.path_is_file(origin):
        (info / 'direct_url.json').write_bytes(origin.read_bytes())
    else:
        (info / 'direct_url.json').unlink(missing_ok=True)


def provision(request: dict) -> int:
    """First run: give this machine a runtime, then let setup carry on inside it."""
    target = published_runtime(request)
    first_activation(target)
    return enter_runtime(target, request['argv'])


def _finishes_an_uninstall(request: dict) -> bool:
    """Whether the launcher staged this release to finish an uninstall that lost its runtime."""
    return next((arg for arg in request['argv'] if not arg.startswith('-')), None) == 'uninstall'


def update(request: dict) -> int:
    """Move to the newest release, repairing a lost runtime, or let the current one say it is current."""
    home = Path(request['home'])
    current, version = installed_runtime(home)
    if current is None:
        target = published_runtime(request)
        if _finishes_an_uninstall(request):
            # The uninstall removes this runtime again when it finishes, so nothing selects it. A
            # launcher waiting outside removes it, and the managed Python, once both have exited.
            (Path(request['staging']) / UNINSTALL_RUNTIME_NAME).write_text(str(target), encoding='utf-8')
            return enter_runtime(target, request['argv'])
        first_activation(target)
        return _update(request, target)
    if version is not None and (version == __version__ or release_numbers(__version__) < release_numbers(version)):
        return _update(request, current)
    return _update(request, published_runtime(request))


def update_from_source(request: dict) -> int:
    """Move to a local tree, which is this file's own tree, built by its own code."""
    home = Path(request['home'])
    tree = Path(request['artifact']['tree'])
    fingerprint = package_build.source_tree_hash(str(tree))
    name = f'{__version__}+src{fingerprint}'
    current, _version = installed_runtime(home)
    if current is not None and current.name == f'daecore-{name}':
        return _update(request, current, name=name)
    wheel_dir = Path(request['staging']) / 'wheels'
    wheel_dir.mkdir()
    built = source_build.build_wheels(tree, wheel_dir, uv=request['uv'], python=request['python'], say=_say)
    if package_build.source_tree_hash(str(tree)) != fingerprint:
        raise InstallFailed('source files changed during the build; retry from a stable checkout')

    def install(runtime_python: str) -> None:
        package_install.install_runtime(runtime_python, wheels=built.wheels, uv=request['uv'])
        if built.core_identity is not None:
            package_build.record_core_identity(Path(runtime_python).parent.parent, built.core_identity)

    target = build_runtime(request, name, __version__, install=install)
    if current is None:
        first_activation(target, str(tree), fingerprint)
    return _update(request, target, extra={
        'wheels': list(built.wheels), 'core_identity': built.core_identity, 'core_built': built.core_built,
        'core_binary_identity': built.core_binary_identity, 'events': list(built.events),
    })


MODES = {'provision': provision, 'recover': recover, 'repair': update, 'update': update}


def main(path: str) -> int:
    return run(json.loads(Path(path).read_text(encoding='utf-8')))


def run(request: dict) -> int:
    """Carry out one launcher request, one at a time on this machine."""
    try:
        return _run(request)
    except (InstallFailed, OSError, RuntimeError) as exc:
        print(f'daecore: {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        # Interrupted while building, before a runtime had the terminal.
        return 130


def _run(request: dict) -> int:
    root = managed_python_root()
    root.mkdir(parents=True, exist_ok=True)
    if request['mode'] in ('update', 'repair'):
        # The release that started an interrupted update rebuilds a lost candidate in a process of its own,
        # which takes the lock below for itself, so this request takes it only after that finishes.
        restore_candidate(request)
    lock = acquire_held_lock(root / 'install.lock')
    if lock is None:
        print('daecore: another install or update is already running; wait for it to finish', file=sys.stderr)
        return 1
    try:
        if request['artifact']['kind'] == 'source' and request['mode'] != 'recover':
            return update_from_source(request)
        return MODES[request['mode']](request)
    finally:
        lock.release()


__all__ = [
    'MODES',
    'InstallFailed',
    'enter_runtime',
    'first_activation',
    'installed_runtime',
    'main',
    'plan_file',
    'provision',
    'published_runtime',
    'recover',
    'restore_candidate',
    'restore_install_record',
    'release_numbers',
    'reusable',
    'run',
    'update',
    'update_from_source',
]
