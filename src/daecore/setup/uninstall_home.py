"""Reduce the Daecore home to the memory bundle uninstall keeps, or remove it.

`daecore uninstall` removes the ENTIRE Daecore system by default — the
sentinel-marked host wiring, the side-by-side runtime, the index, model
caches, config/registry, and backups — leaving only the *orphaned memory
bundle* under `~/.daecore/`: the encrypted store(s), the sealed-key material
(`.keystore/`, whose on-disk key is the only copy of the SQLCipher key on the
OS-sealed-storage branch), and an `orphaned.json` manifest. The OS credential
store is left intact so the bundle stays decryptable, and a later
`daecore setup` auto-adopts it. `--purge` additionally removes the bundle and
this home's key material — nothing of this home survives.

Home reduction (`reduce_home_to_bundle` / `remove_bundle_payload` /
`remove_bundle_custody` / `remove_home_root`) is preserve-by-allowlist over the
home, keyed on the shared store-recognition set
(`daecore.paths.memory_store_dirs`) so the reducer can never delete a layout
the presence probe calls a store.

The running code may be among what is removed, so uninstall can import nothing
new after it. The manifest module it still needs is loaded here for that reason
as well as for its names.
"""
from __future__ import annotations

import json
import os
import shutil
import stat
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from daecore import exception_text, file_probe
from daecore.filesystem_walk import physical_path
from daecore.paths import home
from daecore.setup.uninstall_manifest import BUNDLE_MANIFEST_FILENAME, MANIFEST_SCHEMA
from daecore.setup.uninstall_types import UninstallItem, UninstallReport

# `.keystore/` holds the on-disk sealed master key on the OS-sealed-storage
# branch. There it is the ONLY copy of the SQLCipher key, so deleting it would
# orphan `store.enc` permanently — it MUST be preserved alongside the store.
_KEYSTORE_DIRNAME = '.keystore'
_PROJECTS_DIRNAME = 'projects'
_RUNTIME_DIRNAME = 'runtime'

# UNAMBIGUOUS Daecore-authored names: their mere presence proves the directory
# is a Daecore home. The reducer deletes every entry it does not recognise, so
# before it sweeps ANYTHING the directory must prove ownership — a mistyped or
# repurposed DAECORE_HOME pointing at an unrelated directory must never have its
# contents destroyed. Deliberately EXCLUDES generic names (`config.toml`,
# `runtime/`) that collide with countless unrelated projects; those are
# content-verified separately so a bare look-alike cannot authorise the sweep.
# Bare-name ownership markers: a Daecore-SPECIFIC filename whose mere existence
# is proof enough. Deliberately NARROW — generic names that collide with
# unrelated projects (a Java `.keystore` file, a foreign `orphaned.json`, an
# encrypted `meta.enc`, a `runtime/current` pointer) are content- or
# structure-verified below, never trusted by name alone.
_OWNERSHIP_MARKERS: tuple[str, ...] = (
    'daemon_events.jsonl',    # daemon event log — a Daecore-specific filename
)


def _is_daecore_registry_config(path: Path) -> bool:
    """True only when ``path`` is a Daecore registry ``workspaces.toml``.

    A file merely named ``workspaces.toml`` must never satisfy the ownership gate.
    Daecore's registry carries ``registry_version`` and/or a ``[[workspaces]]``
    array of ``workspace_id`` entries — a signature no unrelated file shares.
    """
    import tomllib
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError, tomllib.TOMLDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    if 'registry_version' in data:
        return True
    workspaces = data.get('workspaces')
    return isinstance(workspaces, list) and any(
        isinstance(w, dict) and 'workspace_id' in w for w in workspaces
    )


def _is_daecore_runtime(path: Path) -> bool:
    """True only when ``path`` is Daecore's side-by-side runtime root.

    Requires a versioned ``daecore-*`` runtime directory — the Daecore-specific
    naming. A directory merely named ``runtime`` holding a bare ``current``
    pointer must NOT satisfy the gate (``current`` is a common marker name), so a
    foreign ``runtime/current`` layout can never authorise the sweep.
    """
    try:
        if not file_probe.path_is_dir(path):
            return False
        return any(
            file_probe.path_is_dir(child) and child.name.startswith('daecore-')
            for child in path.iterdir()
        )
    except OSError:
        return False


def _is_daecore_keystore(path: Path) -> bool:
    """True when ``path`` is Daecore's ``.keystore`` DIRECTORY holding sealed key
    material — never a bare FILE named ``.keystore`` (the default Java/Android
    keystore filename), which must not authorise the destructive sweep."""
    try:
        if not file_probe.path_is_dir(path):
            return False
        from daecore.security.key_material import owns_keystore_dir

        return owns_keystore_dir(path)
    except OSError:
        return False


def _is_daecore_manifest(path: Path) -> bool:
    """True when ``path`` is a Daecore ``orphaned.json`` bundle manifest — it
    parses as JSON carrying the Daecore manifest ``schema`` marker. A foreign
    file that merely shares the name never qualifies."""
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get('schema') == MANIFEST_SCHEMA


def _daecore_store_present(target: Path) -> bool:
    """True when ``target`` holds a Daecore-authored memory store.

    Authorising the destructive sweep requires Daecore-specific evidence:
    an encrypted ``store.enc`` below ``projects/``.
    """
    try:
        projects_root = target / 'projects'
        return file_probe.path_is_dir(projects_root) and any(
            file_probe.path_is_dir(child) and file_probe.path_is_file(child / 'store.enc')
            for child in projects_root.iterdir()
        )
    except OSError:
        return False


def _looks_like_daecore_home(target: Path) -> bool:
    """True when ``target`` carries a Daecore-authored artifact.

    Every admission is either an UNAMBIGUOUS Daecore-specific name (existence is
    proof) or CONTENT/STRUCTURE-verified. Generic names that collide with
    unrelated projects — ``config.toml``, ``runtime/``, ``index.db``, a bare
    ``memory/*.jsonl``, a Java ``.keystore`` FILE, a foreign ``orphaned.json``,
    an encrypted ``meta.enc`` — never authorise by mere existence, so a mistyped
    DAECORE_HOME cannot authorise the destructive sweep of an unrelated
    directory.
    """
    try:
        for name in _OWNERSHIP_MARKERS:
            if file_probe.path_exists(target / name):
                return True
        if _daecore_store_present(target):
            return True
        if _is_daecore_registry_config(target / 'workspaces.toml'):
            return True
        if _is_daecore_keystore(target / _KEYSTORE_DIRNAME):
            return True
        if _is_daecore_manifest(target / BUNDLE_MANIFEST_FILENAME):
            return True
        return _is_daecore_runtime(target / _RUNTIME_DIRNAME)
    except OSError:
        return False


def _dangerous_root_reason(target: Path) -> str | None:
    """Reason ``target`` is a location no uninstall may sweep, or None.

    Applies even to a directory that carries ownership markers: if Daecore
    was ever (mis)configured to use the user home or a workspace root AS its
    home, its markers land next to everything the user owns — sweeping
    "unrecognised" entries there is exactly the disaster this refuses.
    """
    try:
        resolved = target.resolve()
    except OSError as exc:
        return f'cannot resolve {target} ({exception_text.reason(exc)})'
    if resolved.parent == resolved:
        return 'refusing to operate on a filesystem root'
    # Refuse a target that CONTAINS the user home or the cwd, not only one equal
    # to them. An ancestor sweep is the disaster: if DAECORE_HOME was pointed at a
    # monorepo/workspace root above the cwd (or above home), reducing "target"
    # would recursively delete the live repository and its siblings. `X.is_relative_to(resolved)`
    # is True when `resolved` is `X` itself OR any ancestor of `X`, so it covers
    # both the equality and the ancestor case in one check.
    for name, anchor in (('user home directory', Path.home), ('current working directory', Path.cwd)):
        try:
            protected = anchor()
            # A named user profile may not exist yet. Keep its path protected.
            protected = protected.resolve(strict=file_probe.path_exists(protected))
        except (OSError, RuntimeError) as exc:
            return f'cannot resolve the {name} ({exception_text.reason(exc)})'
        if protected.is_relative_to(resolved):
            return f'refusing to operate on the {name} or an ancestor of it'
    return None


def _refuse_home_reduction(target: Path) -> str | None:
    """Reason the reducer must NOT sweep ``target``, or None to proceed.

    Two independent blast-radius gates: dangerous roots are refused
    unconditionally, and any other directory must carry a Daecore ownership
    marker before its unrecognised entries may be deleted. A marker-less
    directory with nothing to delete passes: an empty or never-provisioned
    home, or the empty folders that a stopped purge left.
    """
    reason = _dangerous_root_reason(target)
    if reason is not None:
        return reason
    if _looks_like_daecore_home(target):
        return None
    try:
        has_entries = any(
            _is_fs_link(entry) or not file_probe.path_is_dir(entry) or any(entry.iterdir()) for entry in target.iterdir())
    except OSError as exc:
        return f'cannot enumerate {target} ({exception_text.reason(exc)})'
    if has_entries:
        return (
            f'{target} contains no Daecore-authored artifact (config, runtime, '
            'index, store, or key material) — refusing to remove its contents'
        )
    return None


def preflight_home_reduction(target: Path) -> str | None:
    """Return a blast-radius refusal before an uninstall approval boundary.

    The destructive reducers retain their own fail-closed checks. This public
    read-only probe lets the command validate the exact same target before it
    asks for approval or stops the daemon.
    """
    if not file_probe.path_exists(target):
        return None
    return _refuse_home_reduction(target)


@dataclass(frozen=True)
class HomeSafetyProof:
    """Frozen filesystem identity for a destructive home operation.

    The ownership predicates prove that a path is eligible at one instant;
    this proof additionally binds approval to the same directory entry and,
    for purge, the same recognised store directories. It intentionally does
    not hash mutable store contents, which the running daemon may update before
    the maintenance lease is acquired.
    """

    target: Path
    resolved_target: Path
    target_identity: tuple[int, ...] | None
    includes_stores: bool
    store_identities: tuple[tuple[str, Path, tuple[int, int, int, int]], ...]


def _filesystem_identity(path: Path) -> tuple[int, int, int, int]:
    info = path.stat(follow_symlinks=False)
    return (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mode)


def _home_identity(path: Path, pin: ExitStack | None) -> tuple[int, ...]:
    # On POSIX a child coming or going changes its parent's ctime. Hold
    # the approved directory open so its inode cannot be reused, then
    # compare the current path under the removal lock. Links and purge
    # store entries keep their separate, stricter change checks.
    if os.name == 'nt' or _is_fs_link(path):
        return _filesystem_identity(path)
    if pin is not None:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        pin.callback(os.close, fd)
        info = os.fstat(fd)
    else:
        info = path.lstat()
    if not stat.S_ISDIR(info.st_mode):
        raise NotADirectoryError(str(path))
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)


def freeze_home_safety(
    target: Path, *, include_stores: bool = False, home_pin: ExitStack | None = None,
) -> HomeSafetyProof:
    """Capture the path identities that one approved destructive plan owns."""
    from daecore.paths import memory_store_dirs

    target = Path(target)
    exists = file_probe.path_exists(target) or _is_fs_link(target)
    resolved = target.resolve(strict=False)
    target_identity = _home_identity(target, home_pin) if exists else None
    stores: list[tuple[str, Path, tuple[int, int, int, int]]] = []
    if exists and include_stores:
        for store in sorted(memory_store_dirs(target)):
            stores.append((
                str(store.relative_to(target)),
                store.resolve(strict=False),
                _filesystem_identity(store),
            ))
    return HomeSafetyProof(
        target=target,
        resolved_target=resolved,
        target_identity=target_identity,
        includes_stores=include_stores,
        store_identities=tuple(stores),
    )


def revalidate_home_safety(proof: HomeSafetyProof) -> str | None:
    """Return why a frozen destructive target is no longer the approved one."""
    try:
        current = freeze_home_safety(
            proof.target,
            include_stores=proof.includes_stores,
        )
    except OSError as exc:
        return (
            f'cannot revalidate {proof.target} '
            f'({exception_text.reason(exc)})'
        )
    if current.resolved_target != proof.resolved_target:
        return f'{proof.target} resolves to a different location after approval'
    if current.target_identity != proof.target_identity:
        return f'{proof.target} was replaced after approval'
    if current.store_identities != proof.store_identities:
        return f'{proof.target}: its memory store changed since the review'
    refusal = preflight_home_reduction(proof.target)
    if refusal is not None:
        return refusal
    return None


def _is_fs_link(path: Path) -> bool:
    """True when ``path`` is itself a filesystem link — a symlink on any
    platform or a Windows directory junction. Anything true here must be
    removed AS a link (delete the link entry, never the tree it points at):
    a linked directory can target a location outside the Daecore home, so
    recursing through it would delete files this process does not own.
    """
    return file_probe.path_is_symlink(path) or file_probe.path_is_junction(path)


def _same_entry(entry: Path, named: Path) -> bool:
    """Whether ``entry`` is the file or folder Daecore opens as ``named``.

    Windows resolves a path to its name's case on disk, so resolved paths compare there. Elsewhere a
    resolved path keeps the case it was given, and on a case-insensitive macOS volume a folder named in
    another case is still the one Daecore opens, so file identity decides.
    """
    if entry.resolve() == named.resolve():
        return True
    if os.name == 'nt':
        return False
    entry_stat, named_stat = file_probe.path_stat(entry), file_probe.path_stat(named)
    return entry_stat is not None and named_stat is not None and os.path.samestat(entry_stat, named_stat)


def _empty_except(folder: Path, kept: str) -> None:
    """Delete everything in ``folder`` but the entry named ``kept``, links as links."""
    for entry in folder.iterdir():
        if entry.name == kept:
            continue
        if file_probe.path_is_dir(entry) and not _is_fs_link(entry):
            shutil.rmtree(entry)
        else:
            entry.unlink()


def _remove_path(
    path: Path, *, dry_run: bool, bundle_payload: bool = False, first: Path | None = None, last: Path | None = None,
) -> UninstallReport:
    """Remove one non-bundle home artifact (file or dir tree), best-effort.

    A busy or ACL-denied path reports ``error`` rather than raising, so the
    reduce pass finishes and the receipt shows exactly what could not go.
    A symlink or junction is unlinked as a link — the target tree is never
    entered (``os.unlink`` removes directory links on Windows without
    touching their contents). ``first`` goes before the rest of its folder, so
    that its absence shows a later uninstall that the removal had begun.
    ``last`` goes after the rest, so that a later uninstall still knows the folder.
    """
    item = UninstallItem(
        target_path=path,
        kind='remove-non-bundle',
        rationale='Non-bundle home artifact (index, model cache, config/registry, backups, logs, assurance state)',
    )
    try:
        linked = _is_fs_link(path)
        if not linked and not file_probe.path_exists(path):
            return UninstallReport(item=item, status='noop', detail='absent')
        if dry_run:
            return UninstallReport(item=item, status='removed', detail=f'dry-run: would remove {path}')
        linked_store = path.resolve(strict=True) if bundle_payload and linked else None
        if not linked and file_probe.path_is_dir(path):
            if first is not None:
                physical_path(first).unlink(missing_ok=True)
            if last is not None:
                _empty_except(physical_path(path), last.name)
            shutil.rmtree(physical_path(path))
        else:
            path.unlink()
    except (OSError, RuntimeError) as exc:
        return UninstallReport(item=item, status='error', detail=exception_text.reason(exc))
    if linked_store is not None:
        return UninstallReport(
            item=UninstallItem(
                target_path=path, kind='purge-store-residue',
                rationale='linked store: contents survive at the physical location',
            ),
            status='warn',
            detail=f'removed the link only; store contents at {linked_store} were left on disk — remove them manually',
        )
    return UninstallReport(item=item, status='removed', detail=f'removed {path}')


def reduce_home_to_bundle(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
    remove_runtime: Callable[[Path], UninstallReport] | None = None,
) -> list[UninstallReport]:
    """Reduce the Daecore home to the orphaned memory bundle.

    Preserve exactly three things: every recognised memory store
    (``paths.memory_store_dirs`` — the SHARED store-recognition set, so the
    reducer can never eat a layout the presence probe calls a store), the
    sealed-key material (``.keystore/`` — where a sealing provider owns this
    home, the only copy of the store's key), and the ``orphaned.json`` manifest. Everything else
    under the home is removed: index, model caches, config/registry, backups,
    logs, and the assurance store.

    Preserve-by-ALLOWLIST, not delete-by-denylist: an unrecognised top-level
    entry is deleted, but any recognised store is preserved wholesale, so a new
    encrypted store layout is never silently destroyed.

    ``runtime/`` is routed through ``remove_runtime`` (the busy-interpreter-
    tolerant remover injected by the CLI) instead of a blind ``rmtree`` that
    would choke on the Windows venv this process may be running from.

    Links bound the blast radius: a symlink or junction is only ever removed
    AS a link, and nothing is deleted whose physical location resolves outside
    the home. A linked ``projects/`` root (whose children live elsewhere) is
    preserved wholesale with a loud skip rather than swept through.

    Ownership bounds it further: the sweep refuses dangerous roots and any
    directory carrying no Daecore-authored artifact (see
    :func:`_refuse_home_reduction`) — deleting the unrecognised contents of a
    directory that was never a Daecore home is data destruction, not cleanup.
    A refusal returns one ``error`` report and touches nothing.
    """
    target = daecore_home if daecore_home is not None else home()
    if not file_probe.path_exists(target):
        return []
    refusal = _refuse_home_reduction(target)
    if refusal is not None:
        return [UninstallReport(
            item=UninstallItem(
                target_path=target,
                kind='refuse-home-reduction',
                rationale='blast-radius guard: ownership / dangerous-root check',
            ),
            status='error',
            detail=refusal,
        )]
    return _HomeReduction(target, dry_run, remove_runtime).run()


class _HomeReduction:
    """One reduction of a proven Daecore home: what becomes of each entry in it.

    Every entry is matched as Daecore opens it (``_same_entry``), so under a case variation the reducer
    cannot diverge from ``memory_store_dirs`` and delete a store the presence probe would preserve.
    """

    def __init__(self, target: Path, dry_run: bool, remove_runtime: Callable[[Path], UninstallReport] | None) -> None:
        from daecore.memory.canonical.erasure_ledger import ERASURE_LEDGER_FILENAME
        from daecore.paths import memory_store_dirs

        self._target, self._physical, self._dry_run = target, target.resolve(), dry_run
        self._remove_runtime = remove_runtime
        # The erasure authority travels with the memory it fences. The preserved
        # store carries a monotone erasure-generation floor; deleting the ledger here
        # would hand re-adoption a store that proves erasures happened next to an
        # installation that cannot, and every owned-memory publication path would
        # then fail closed forever. Pending requests live in this same encrypted
        # authority and therefore survive the orphan interval with it.
        self._kept = (
            target / _KEYSTORE_DIRNAME,
            target / BUNDLE_MANIFEST_FILENAME,
            *(target / f'{ERASURE_LEDGER_FILENAME}{suffix}' for suffix in ('', '-wal', '-shm')),
            *memory_store_dirs(target),
        )

    def run(self) -> list[UninstallReport]:
        return [report for entry in sorted(self._target.iterdir()) for report in self._reduce(entry)]

    def _is_kept(self, entry: Path) -> bool:
        return any(_same_entry(entry, named) for named in self._kept)

    def _reduce(self, entry: Path) -> list[UninstallReport]:
        if self._is_kept(entry):
            return []
        if _same_entry(entry, self._target / _RUNTIME_DIRNAME) and self._remove_runtime is not None:
            return [self._remove_runtime(entry)]
        if _same_entry(entry, self._target / _PROJECTS_DIRNAME) and file_probe.path_is_dir(entry):
            return self._reduce_projects(entry)
        return [_remove_path(entry, dry_run=self._dry_run)]

    def _reduce_projects(self, projects: Path) -> list[UninstallReport]:
        """Sweep what is no memory store. A linked folder's children live outside the physical home, so it
        stays whole and is named: any recognised stores behind it stay intact."""
        if _is_fs_link(projects):
            return [_left_in_place(projects, 'projects root is a link; children resolve outside the home',
                                   f'link to {projects.resolve()}; stray children left untouched')]
        return [self._remove_stray(child) for child in sorted(projects.iterdir()) if not self._is_kept(child)]

    def _remove_stray(self, child: Path) -> UninstallReport:
        resolved = child.resolve()
        # A real folder that resolves outside the home, such as a mount point, is beyond this
        # uninstall's reach. A link is fine: only the link itself is deleted.
        if not _is_fs_link(child) and not resolved.is_relative_to(self._physical):
            return _left_in_place(child, 'resolves outside the Daecore home',
                                  f'resolves to {resolved}, outside the home; refusing to remove')
        return _remove_path(child, dry_run=self._dry_run)


def _left_in_place(path: Path, rationale: str, detail: str) -> UninstallReport:
    return UninstallReport(UninstallItem(target_path=path, kind='preserve-linked-path', rationale=rationale),
                           status='skip', detail=detail)


def remove_bundle_payload(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
) -> list[UninstallReport]:
    """Delete encrypted payload bytes while their key still exists.

    This is the irreversible first half of purge. It removes every recognised
    memory store and the erasure authority, but deliberately leaves key
    material and the manifest untouched. A failed payload removal therefore
    cannot strand surviving ciphertext without its only key.

    A store directory that is itself a link (the operator relocated it by
    symlink/junction) is unlinked as a link — the contents at the physical
    location are NOT deleted through it; the report says so loudly. The purge
    contract is that nothing of this home survives. Linked store bytes require
    manual removal; purge then stays incomplete and keeps their key.
    """
    from daecore.paths import memory_store_dirs

    target = daecore_home if daecore_home is not None else home()
    reports: list[UninstallReport] = []
    if not file_probe.path_exists(target):
        return reports
    from daecore.memory.canonical.erasure_ledger import ERASURE_LEDGER_FILENAME

    targets: list[Path] = list(memory_store_dirs(target))
    # The encrypted erasure authority was preserved with the memory spine;
    # purge means nothing of this home survives.
    targets.extend(
        path for path in (
            target / ERASURE_LEDGER_FILENAME,
            target / f'{ERASURE_LEDGER_FILENAME}-wal',
            target / f'{ERASURE_LEDGER_FILENAME}-shm',
        ) if file_probe.path_exists(path)
    )
    for path in targets:
        # A folder without store.enc no longer counts as memory.
        reports.append(_remove_path(path, dry_run=dry_run, bundle_payload=True, first=path / 'store.enc'))
    return reports


def remove_bundle_custody(
    daecore_home: Path | None = None,
    *,
    dry_run: bool = False,
) -> list[UninstallReport]:
    """Remove the owned custody directory and orphan manifest after keys.

    The caller may reach this only after payload absence is proven and the
    frozen key-deletion plan completed. Ownership is verified from content,
    never from the two filenames alone.
    """
    from daecore.security.key_material import home_id_path

    target = Path(daecore_home if daecore_home is not None else home())
    if not file_probe.path_exists(target):
        return []
    reports: list[UninstallReport] = []
    keystore = target / _KEYSTORE_DIRNAME
    if file_probe.path_exists(keystore) and _is_daecore_keystore(keystore):
        # Anything left here without the home's identity would make every later purge refuse.
        reports.append(_remove_path(keystore, dry_run=dry_run, last=home_id_path(target)))
    manifest = target / BUNDLE_MANIFEST_FILENAME
    if file_probe.path_exists(manifest) and _is_daecore_manifest(manifest):
        reports.append(_remove_path(manifest, dry_run=dry_run))
    return reports


def remove_home_root(
    daecore_home: Path | None = None, *, dry_run: bool = False, keep_runtime: bool = False,
) -> UninstallReport:
    """`--purge` final step: remove the (bundle-stripped) home directory itself
    so nothing of this home survives, including the now-empty ``projects/``
    and the home dir. Best-effort: a busy runtime remnant on
    Windows reports ``error`` with
    the pipx hint rather than raising. It runs only after payload absence,
    exact key deletion, and custody-directory removal have been proved, so a
    failure here is residual empty-home/runtime cleanup rather than stranded
    ciphertext.

    ``keep_runtime`` leaves the runtime and so the home for the launcher,
    which removes both once this process has exited.
    """
    target = daecore_home if daecore_home is not None else home()
    item = UninstallItem(
        target_path=target,
        kind='remove-home-root',
        rationale='Daecore home directory (final --purge wipe)',
    )
    if not file_probe.path_exists(target):
        return UninstallReport(item=item, status='noop', detail='absent')
    # Dangerous-root guard only: by the time this final wipe runs, the reduce
    # and bundle passes have already removed the ownership markers, so the
    # marker gate cannot apply here — but a home that IS the filesystem root,
    # the user home, or the cwd must still never be rmtree'd.
    danger = _dangerous_root_reason(target)
    if danger is not None:
        return UninstallReport(item=item, status='error', detail=danger)
    if dry_run:
        return UninstallReport(item=item, status='removed', detail=f'dry-run: would remove {target}')
    if keep_runtime:
        failed = [
            report.detail for entry in target.iterdir() if entry.name.casefold() != _RUNTIME_DIRNAME
            if (report := _remove_path(entry, dry_run=False)).status == 'error'
        ]
        if failed:
            return UninstallReport(item=item, status='error', detail='; '.join(failed))
        return UninstallReport(item=item, status='deferred', detail=f'{target} goes when this command exits')
    try:
        shutil.rmtree(physical_path(target))
    except OSError as exc:
        return UninstallReport(
            item=item, status='error',
            detail=(
                f'{exception_text.reason(exc)} -- a runtime file is still in use (likely the '
                'running interpreter). Review the retained path after Daecore processes exit'
            ),
        )
    return UninstallReport(item=item, status='removed', detail=f'removed {target}')
