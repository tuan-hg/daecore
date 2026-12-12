"""Building a candidate runtime beside the one in use.

In-place ``pipx upgrade`` would overwrite the running environment on disk. Python loads modules lazily, so the running
daemon would hit ``ModuleNotFoundError`` on any module it had not imported yet and crash instead of draining cleanly.
Side-by-side is the only safe install pattern. Only ``daecore update`` may install code, and the candidate's journaled
update transaction (``daecore.daemon.update.transaction``) moves the runtime pointer.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from daecore import file_probe
from daecore.daemon import candidate_checks
from daecore.daemon.maintenance.events import measure_update_phases


def default_runtime_root() -> Path:
    """Resolve ``~/.daecore/runtime/`` honoring DAECORE_HOME."""
    from daecore.paths import home
    return home() / 'runtime'


@dataclass
class InstallOutcome:
    """Result of the staging primitive."""

    status: str  # 'staged' | 'noop' | 'error'
    target_dir: Path | None = None
    detail: str = ''
    reused_existing: bool = False
    # A refusal of custody, validation or cleanup is never an unavailable optional download.
    blocked: bool = False


def _staging_identity(path: Path) -> Path:
    """Resolve an existing prefix strictly, retaining only proven missing suffixes."""
    missing = []
    while not file_probe.path_exists(path, follow_symlinks=False):
        if path.parent == path:
            raise FileNotFoundError(path)
        missing.append(path.name)
        path = path.parent
    return path.resolve(strict=True).joinpath(*reversed(missing))


def _staging_current(runtime_root: Path) -> Path | None:
    from daecore.daemon import runtime

    current = runtime.pointer_target(runtime_root)
    if current is None and file_probe.path_exists(runtime_root / 'current', follow_symlinks=False):
        raise OSError('current pointer cannot be read; runtime staging stopped')
    return _staging_identity(current) if current is not None else None


def resolve_candidate_target(
    runtime_root: Path,
    target_version: str,
    *,
    current_runtime: Path | None,
    protected: Iterable[Path],
) -> tuple[str, list[tuple[str, str, str]]]:
    """Reclaim an abandoned build, or choose a free, unprotected sibling.

    Resolve every protected identity before deleting anything. Missing active
    and pending targets still own their names. An unreadable identity stops
    staging because a spelling difference does not prove distinct storage.
    """
    reserved = {_staging_identity(path) for path in protected}
    if current_runtime is not None:
        reserved.add(_staging_identity(current_runtime))
    current = _staging_current(runtime_root)
    if current is not None:
        reserved.add(current)
    notes: list[tuple[str, str, str]] = []
    target_dir = runtime_root / f'daecore-{target_version}'
    if _staging_identity(target_dir) not in reserved:
        if not file_probe.path_exists(target_dir, follow_symlinks=False):
            return target_version, notes
        if remove_runtime_tree(target_dir):
            notes.append((
                'info', 'runtime staging',
                f'removed the abandoned candidate {target_dir.name}',
            ))
            return target_version, notes
        notes.append((
            'warn', 'runtime staging',
            f'{target_dir.name} could not be removed; staging beside it',
        ))
    ordinal = 1
    while True:
        version = f'{target_version}.r{ordinal}'
        candidate = runtime_root / f'daecore-{version}'
        if _staging_identity(candidate) not in reserved and not file_probe.path_exists(candidate, follow_symlinks=False):
            return version, notes
        ordinal += 1


@measure_update_phases('candidate_build')
def install_side_by_side(
    *,
    target_version: str,
    runtime_root: Path | None = None,
    requirement_version: str | None = None,
    create_venv: Callable[[Path], None] | None = None,
    pip_install: Callable[[Path, str], None] | None = None,
    validate: Callable[[Path], None] | None = None,
) -> InstallOutcome:
    """Provision and validate a side-by-side venv without moving any pointer.

    Staging only: the candidate is built (or an existing complete build is
    reused) and fully validated, and the ``current`` pointer never moves.
    The candidate's journaled update transaction
    (``daecore.daemon.update.transaction``) moves the pointer and recovers an
    interrupted update.

    ``target_version`` names the runtime DIRECTORY; ``requirement_version``
    is what the installer is asked to resolve, defaulting to the same string.
    They diverge for an accelerator flavor: the directory must be distinct per
    flavor (``daecore-1.2.3+cuda``), while the flavor is applied by a
    separate provider install afterwards and is not part of any published
    requirement — asking for ``daecore==1.2.3+cuda`` can only fail.

    The callables (``create_venv``, ``pip_install``, ``validate``) carry the
    production defaults but exist as injection seams so tests can run the
    full primitive without spawning subprocesses or touching real
    ``~/.daecore/runtime/``.

    An already-present target dir is NOT a blanket rebuild. A COMPLETE
    runtime that ``current`` already points at is a true ``noop``. A complete
    build the pointer does not name — e.g. a candidate a failed activation
    left behind — is validated and REUSED (``reused_existing``), so a retry
    converges without rebuilding healthy work. A dir that exists but is
    INCOMPLETE (an interrupted install left a venv skeleton without daecore)
    is removed and rebuilt. ``validate`` runs for both fresh and reused
    candidates; a validation failure removes only a freshly built dir.
    """
    root = runtime_root if runtime_root is not None else default_runtime_root()
    target_dir = root / f'daecore-{target_version}'
    try:
        current_now = _staging_current(root)
        is_current = current_now is not None and current_now == _staging_identity(target_dir)
        present = file_probe.path_exists(target_dir, follow_symlinks=False)
    except (OSError, RuntimeError) as exc:
        return InstallOutcome(status='error', detail=f'runtime staging stopped: {exc}', blocked=True)

    if present and candidate_checks.runtime_is_complete(target_dir):
        if not is_current:
            from daecore.daemon.runtime import prepare_runtime_candidate

            try:
                prepare_runtime_candidate(target_dir)
            except OSError as exc:
                return InstallOutcome(status='error', target_dir=target_dir, detail=f'runtime staging stopped: {exc}',
                                      blocked=True)
        validation_error = _validation_error(target_dir, validate)
        if validation_error is not None:
            return validation_error
        if is_current:
            return InstallOutcome(
                status='noop',
                target_dir=target_dir,
                detail=f'already current: {target_dir}',
            )
        return InstallOutcome(
            status='staged',
            target_dir=target_dir,
            detail=f'staged existing candidate: {target_dir}',
            reused_existing=True,
        )

    if is_current:
        return InstallOutcome(
            status='error', detail=f'cannot rebuild an incomplete active runtime: {target_dir}', blocked=True,
        )
    # A partial abandoned candidate is reusable only after complete removal.
    if present and not remove_runtime_tree(target_dir):
        return InstallOutcome(
            status='error', detail=f'incomplete candidate could not be removed: {target_dir}', blocked=True,
        )
    root.mkdir(parents=True, exist_ok=True)

    from daecore.package_install import PackageDownloadError, create_runtime

    pip_fn = pip_install if pip_install is not None else _default_pip_install
    requirement = (
        requirement_version if requirement_version is not None else target_version
    )
    installing = False
    try:
        with measure_update_phases('candidate_venv') as next_phase:
            from daecore.daemon.runtime import enroll_runtime

            if create_venv is None:
                create_runtime(target_dir, initialize=enroll_runtime)
            else:
                create_venv(target_dir)
                enroll_runtime(target_dir)
            next_phase('candidate_install')
            installing = True
            pip_fn(target_dir, requirement)
            installing = False
    except Exception as exc:  # noqa: BLE001 - every install failure is cleaned up and reported
        from daecore._exclusive_lock import lock_fault

        unavailable = installing and isinstance(exc, PackageDownloadError) and lock_fault(exc) is None
        return _discard_failed_candidate(target_dir, f'install failed: {exc}', blocked=not unavailable)

    validation_error = _validation_error(target_dir, validate)
    if validation_error is not None:
        return _discard_failed_candidate(target_dir, validation_error.detail, blocked=True)

    return InstallOutcome(
        status='staged',
        target_dir=target_dir,
        detail=f'staged candidate: {target_dir}',
    )


def _discard_failed_candidate(target_dir: Path, detail: str, *, blocked: bool) -> InstallOutcome:
    if remove_runtime_tree(target_dir):
        return InstallOutcome(status='error', detail=detail, blocked=blocked)
    return InstallOutcome(status='error', target_dir=target_dir, blocked=True,
                          detail=f'{detail}. Could not remove the failed installation at {target_dir}')


def _validation_error(
    target_dir: Path,
    validate: Callable[[Path], None] | None,
) -> InstallOutcome | None:
    """Run the caller's readiness gate against the staged candidate."""
    if validate is None:
        return None
    try:
        with measure_update_phases('candidate_validation'):
            validate(target_dir)
    except Exception as exc:  # noqa: BLE001 - the caller's validation failure is the outcome
        return InstallOutcome(
            status='error',
            target_dir=target_dir,
            blocked=True,
            detail=f'candidate validation failed: {exc}',
        )
    return None


def _default_pip_install(venv_dir: Path, target_version: str) -> None:
    """Install the pinned release with this release's locked dependencies."""
    from daecore.package_install import install_runtime, runtime_executable

    install_runtime(str(runtime_executable(venv_dir, 'python')), requirement=f'daecore=={target_version}')


def remove_runtime_tree(path: Path) -> bool:
    """Retire through the shared runtime owner, preserving live or unknown use."""
    from daecore.daemon.runtime_retirement import retire_candidate_runtime

    return retire_candidate_runtime(path)


__all__ = [
    'InstallOutcome',
    'default_runtime_root',
    'install_side_by_side',
    'remove_runtime_tree',
    'resolve_candidate_target',
]
