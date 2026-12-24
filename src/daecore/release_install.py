"""How a release gets onto a machine: the work a handover continues with.

``_handover.py`` runs this on the exact Python the lock names, in a small environment holding
``handover.lock``. It builds a runtime from the locked lists and then lets that runtime finish
the job, so nearly all of an install or update is the new release's ordinary code.
"""
from __future__ import annotations

import contextlib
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
    _handover,
    file_probe,
    package_build,
    package_install,
    relay_payload,
    runtime_enrollment,
    runtime_use,
    source_build,
)
from daecore.held_lock import acquire_held_lock
from daecore.managed_pythons import retire_unused_pythons
from daecore.relay_support.environment import SCREEN_HANDOFF

_CLI = "import sys; sys.argv[0] = 'daecore'; from daecore.cli import main; sys.exit(main())"
_PLAN_SCHEMA = 1
_AGENT_PROGRAM = 'the program that connects agents'


class InstallFailed(RuntimeError):
    """A step failed; its message says what happened. ``fix`` is what to do when running it again would not help."""

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.fix = fix


#: The handover's screen, continued here; ``run`` resumes it from the request.
_screen = _handover.Screen()


@contextlib.contextmanager
def _installing(request: dict):
    """One row for the whole install, under the title the new version's screen continues."""
    working, done = _handover.install_rows(request)
    _screen.title(_handover.install_title(request, __version__))
    _screen.work(working)
    yield
    _screen.done(done)


def reusable(target: Path, root: Path, version: str) -> bool:
    """A complete enrolled runtime of this version, left by an earlier attempt."""
    try:
        evidence = installed_distribution_evidence(target)
        return (runtime_target_problem(target, root) is None and evidence is not None and evidence[1] == version
                and runtime_use.runtime_use_record(target) is not None)
    except OSError:
        return False


def _matches_relay(target: Path, expected: relay_payload.RelayPayload | None) -> bool:
    """Whether the runtime holds the program that was expected, if any was."""
    if expected is None:
        return True
    try:
        evidence = installed_distribution_evidence(target)
        return evidence is not None and relay_payload.installed(*evidence, expected=expected) == expected
    except (OSError, RuntimeError, ValueError):
        return False


def _place(root: Path, name: str, expected_relay) -> tuple[Path, bool]:
    """This release's runtime when an earlier attempt completed one, and otherwise the first free folder for it."""
    ordinal = 0
    while True:
        target = root / f'daecore-{name}{f".r{ordinal}" if ordinal else ""}'
        if not file_probe.path_exists(target, follow_symlinks=False):
            return target, False
        if reusable(target, root, __version__) and _matches_relay(target, expected_relay):
            return target, True
        ordinal += 1


def build_runtime(request: dict, name: str, *, install, expected_relay=None) -> Path:
    """Reuse this release's runtime, or build one beside anything an earlier attempt left."""
    root = Path(request['home']) / 'runtime'
    root.mkdir(parents=True, exist_ok=True)
    target, complete = _place(root, name, expected_relay)
    if complete:
        return target
    try:
        package_install.create_runtime(
            target, initialize=runtime_enrollment.enroll_runtime, python=request['python'], uv=request['uv'],
        )
        install(str(package_install.runtime_executable(target, 'python')))
        if not _matches_relay(target, expected_relay):
            raise InstallFailed('the installed files differ from the release that was downloaded')
    except (OSError, RuntimeError) as exc:
        raise InstallFailed(f'{exc}\nInstallation folder: {target}') from exc
    return target


def _in_runtime(target: Path, *arguments: str) -> int:
    """Run a runtime's own Python, with this terminal and the launcher's handoffs.

    The install screen stops drawing first. Once it shows a title, the runtime's own screen
    continues under it, timed from the command's start.
    """
    python = package_install.runtime_executable(target, 'python')
    _screen.clear()
    environment = dict(os.environ)
    if _screen.titled:
        environment[SCREEN_HANDOFF] = json.dumps({'started': _screen.started})
    return wait_for_child([str(python), '-I', *arguments], env=environment)


def enter_runtime(target: Path, argv: list[str]) -> int:
    return _in_runtime(target, '-c', _CLI, *argv)


def first_activation(target: Path, *source: str) -> None:
    if _in_runtime(target, '-m', 'daecore.entry', 'activate', *source):
        raise InstallFailed('the new version could not be selected')


def _update(request: dict, target: Path, *, extra: dict | None = None) -> int:
    """Let ``target`` finish the update, with what was typed so it can refuse what it does not know."""
    plan = plan_file(request, runtime_name=target.name[len('daecore-'):], extra=extra)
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


def _staged_package() -> tuple[str, relay_payload.RelayPayload]:
    package = Path(__file__).resolve().parent
    staged = package.parent / f'daecore-{__version__}.dist-info' / 'RECORD'
    record = staged.read_text(encoding='utf-8')
    program = relay_payload.installed(package, __version__, record)
    if program is None:
        raise InstallFailed(f'the downloaded release is incomplete: {_AGENT_PROGRAM} is missing')
    return record, program


def published_runtime(request: dict) -> Path:
    record, expected = _staged_package()

    def install(runtime_python: str) -> None:
        package_install.install_runtime(runtime_python, requirement=f'daecore=={__version__}', uv=request['uv'])

    with _installing(request):
        target = build_runtime(request, __version__, install=install, expected_relay=expected)
    evidence = installed_distribution_evidence(target)
    if evidence is None or _package_files(evidence[2]) != _package_files(record):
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
        raise InstallFailed('an interrupted update lost its files, and nothing is left to recover them from', 'daecore doctor')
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
            raise InstallFailed(f'{target} is incomplete', 'move that folder away, then run `daecore update`')
        package_install.create_runtime(
            target, initialize=runtime_enrollment.enroll_runtime, python=request['python'], uv=request['uv'],
        )
        python = str(package_install.runtime_executable(target, 'python'))
        wheels = tuple(str(wheel) for wheel in file_probe.path_glob(pending['folder'] / 'kit' / 'wheels', '*.whl'))
        package_install.install_runtime(
            python, wheels=wheels, requirement=f'daecore=={pending["version"]}', uv=request['uv'],
        )
        restore_install_record(target, pending['folder'] / 'kit')
    return _in_runtime(target, '-m', 'daecore.entry', 'finish-update')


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
        raise InstallFailed('the rebuilt files have no install record to compare with')
    record = (kept / 'RECORD').read_text(encoding='utf-8')
    if _package_files(evidence[2]) != _package_files(record):
        raise InstallFailed('the rebuilt files differ from the ones the update prepared')
    relay_payload.installed(*evidence, expected=relay_payload.from_record(record))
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
    current, version = installed_runtime(Path(request['home']))
    if current is None:
        return _replace_lost_runtime(request)
    if not _serves_this_release(version):
        return _update(request, published_runtime(request))
    if _lacks_its_relay(current, version):
        return _update(request, published_runtime(request), extra={'repair_relay': True})
    return _update(request, current)


def _replace_lost_runtime(request: dict) -> int:
    target = published_runtime(request)
    if _finishes_an_uninstall(request):
        # The uninstall removes this runtime again when it finishes, so nothing selects it. A
        # launcher waiting outside removes it, and the managed Python, once both have exited.
        (Path(request['staging']) / UNINSTALL_RUNTIME_NAME).write_text(str(target), encoding='utf-8')
        return enter_runtime(target, request['argv'])
    first_activation(target)
    return _update(request, target)


def _serves_this_release(version: str | None) -> bool:
    """Whether the installed version is this release or a newer one."""
    if version is None:
        return False
    return version == __version__ or release_numbers(__version__) < release_numbers(version)


def _lacks_its_relay(current: Path, version: str | None) -> bool:
    """Whether this release's runtime lost its own relay. A local build can deliberately differ at the same version."""
    if version != __version__ or '+src' in current.name:
        return False
    return not _matches_relay(current, _staged_package()[1])


def _built_before(current: Path | None, name: str, native: str) -> bool:
    """Whether the installed runtime came from this very tree."""
    if current is None or not re.fullmatch(rf'daecore-{re.escape(name)}(?:\.r[0-9]+)?', current.name):
        return False
    return source_build.reusable_relay(current, native) is not None


def _built_from(request: dict, fingerprint: str, native: str, current: Path | None):
    """The packages of the request's tree, exactly as it was when the update began."""
    tree, wheel_dir = Path(request['artifact']['tree']), Path(request['staging']) / 'wheels'
    wheel_dir.mkdir()
    built = source_build.build_wheels(tree, wheel_dir, uv=request['uv'], python=request['python'], current=current,
                                      say=lambda _step: None)
    if package_build.source_tree_hash(str(tree)) != fingerprint:
        raise InstallFailed('source files changed during the build', 'run it again when nothing changes them')
    if built.relay is None or built.relay_key != native:
        raise InstallFailed(f'the build left out {_AGENT_PROGRAM}, or used other source files')
    return built


def _runtime_of(built, name: str, request: dict) -> Path:
    def install(runtime_python: str) -> None:
        package_install.install_runtime(runtime_python, wheels=built.wheels, uv=request['uv'])
        if built.core_identity is not None:
            package_build.record_core_identity(Path(runtime_python).parent.parent, built.core_identity)

    target = build_runtime(request, name, install=install, expected_relay=built.relay)
    built.record_relay(target)
    return target


def update_from_source(request: dict) -> int:
    """Move to a local tree, which is this file's own tree, built by its own code."""
    home = Path(request['home'])
    tree = Path(request['artifact']['tree'])
    fingerprint = package_build.source_tree_hash(str(tree))
    name = f'{__version__}+src{fingerprint}'
    current, _version = installed_runtime(home)
    native = package_build.native_relay_identity(tree)
    if native is None:
        raise InstallFailed(f'{tree} cannot build {_AGENT_PROGRAM}', 'use a complete copy of the source')
    if _built_before(current, name, native):
        return _update(request, current)
    with _installing(request):
        # Building the wheels is part of installing: one row covers both.
        built = _built_from(request, fingerprint, native, current)
        target = _runtime_of(built, name, request)
    if current is None:
        first_activation(target, str(tree), fingerprint)
    return _update(request, target, extra={
        'repair_relay': target != current,
        'wheels': list(built.wheels), 'core_identity': built.core_identity, 'core_built': built.core_built,
        'events': list(built.events),
    })


MODES = {'provision': provision, 'recover': recover, 'repair': update, 'update': update}


def main(path: str) -> int:
    return run(json.loads(Path(path).read_text(encoding='utf-8')))


def run(request: dict) -> int:
    """Carry out one launcher request, one at a time on this machine."""
    global _screen
    _screen = _handover.Screen.resume(request.get('screen'))
    try:
        return _run(request)
    except (OSError, RuntimeError) as exc:
        _screen.failed(request, str(exc), server=_unreached(exc), fix=getattr(exc, 'fix', None))
        return 1
    except KeyboardInterrupt:
        # Interrupted while building, before a runtime had the terminal; a runtime cancels for itself.
        _screen.cancelled('nothing was installed' if request['mode'] == 'provision' else 'nothing changed')
        return 130


def _unreached(exc: BaseException | None) -> str | None:
    """The server that a lost connection kept this install from."""
    while exc is not None:
        if isinstance(exc, package_install.PackageDownloadError):
            return exc.server
        exc = exc.__cause__
    return None


def _run(request: dict) -> int:
    root = managed_python_root()
    root.mkdir(parents=True, exist_ok=True)
    if request['mode'] in ('update', 'repair'):
        # The release that started an interrupted update rebuilds a lost candidate in a process of its own,
        # which takes the lock below for itself, so this request takes it only after that finishes.
        restore_candidate(request)
    lock = acquire_held_lock(root / 'install.lock')
    if lock is None:
        _screen.problem('Another install or update is already running', 'Wait for it to finish, then try again.')
        return 1
    try:
        if request['artifact']['kind'] == 'source' and request['mode'] != 'recover':
            code = update_from_source(request)
        else:
            code = MODES[request['mode']](request)
        if code == 0 and not _finishes_an_uninstall(request):
            # Only an install that worked may judge what the machine still needs. Routine
            # cleanup says nothing, even when Ctrl-C stops it: what it leaves, a later update removes.
            with contextlib.suppress(OSError, ValueError, ImportError, KeyboardInterrupt):
                retire_unused_pythons(Path(request['home']), (
                    request.get('python', ''), sys.executable, sys.base_prefix))
        return code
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
