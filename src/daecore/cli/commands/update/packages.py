"""The Daecore an update installs: the published release, or a local source tree.

The plan says which, once. Both answer the same questions, so no later step asks where the packages come from.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from daecore import package_build, term
from daecore.cli.commands.update import installed_runtime
from daecore.cli.commands.update.screen import stop
from daecore.daemon.update import progress as update_progress
from daecore.package_install import runtime_executable

if TYPE_CHECKING:
    from daecore.cli.commands.update.plan import UpdatePlan
    from daecore.daemon.update.state import UpdateState


class PublishedRelease:
    """The newest stable release. The activation installs it by version, so it has no wheels of its own."""

    title = 'Updating from the published package'
    description = 'published package · daecore'
    is_local = False
    wheels = ()
    install = None

    def __init__(self, plan: UpdatePlan, active_version: str | None):
        from daecore.daemon import release_notices

        active = active_version or plan.current_version
        # An installation newer than the index keeps its own version, and the screen says why.
        self.version = plan.version if release_notices.version_is_newer(plan.version, active) else active
        self.offer = f'the package index offers only {term.version(plan.version)}' if self.version != plan.version else None
        self.requirement = self.version
        self.release_notes = release_notices.CHANGELOG_URL

    def installed_in(self, runtime: Path | None) -> bool:
        """Whether ``runtime`` reports this version. A local ``+src`` runtime reports its plain package version,
        so it counts as current at that version."""
        return runtime is not None and installed_runtime.installed_version(runtime) == self.version

    def build(self, current: Path | None) -> None:
        """Nothing to build: the index serves this release's wheels."""

    def keep_core(self, runtime: Path | None) -> None:
        """The compiled core came from the index, so there is none to keep."""

    def receipt(self, target: Path, *, replaces: Path | None) -> UpdateState:
        """Where the runtime at ``target`` came from. An in-place repair keeps the receipt of what it repairs."""
        from dataclasses import replace

        from daecore.daemon.update import state as update_state

        receipt = update_state.UpdateState(
            source_kind='published', installed_version=self.version, runtime_target=str(target), checked_at=time.time())
        if replaces is None or target.resolve() != replaces.resolve():
            return receipt
        prior = update_state.read_update_state()
        if (prior and Path(prior.runtime_target).resolve() == replaces.resolve()
                and prior.installed_version == self.version):
            return replace(prior, checked_at=receipt.checked_at)
        return receipt


class LocalTree:
    """A source tree, identified by every byte its packages would ship."""

    is_local = True
    offer = None
    release_notes = None

    def __init__(self, plan: UpdatePlan):
        self.path = plan.source
        self.version = plan.version
        self.requirement = plan.runtime_name
        self.title = f'Updating from {self.path}'
        self.description = f'source tree · {self.path}'
        self.wheels = plan.wheels
        self._built_runtime, self._staging = plan.venv_root, plan.staging
        self._core = _compiled_core(plan)
        self._hash = package_build.source_tree_hash(self.path)
        if self._hash is None:
            stop('The source folder cannot be used', f"{self.path} no longer holds Daecore's source")

    def installed_in(self, runtime: Path | None) -> bool:
        """Whether the install record names exactly these bytes and binds them to ``runtime``.

        After a side-by-side change the record names the new runtime, so a stale binding cannot make every later
        run reinstall. Anything unknown answers no: only a provably current tree skips its install.
        """
        from daecore.daemon.update.state import UpdateStateError, read_update_state

        try:
            record = read_update_state()
        except UpdateStateError:
            return False
        if record is None or record.source_kind != 'local' or record.source_hash != self._hash:
            return False
        return record.runtime_target == (str(runtime) if runtime is not None else '')

    def build(self, current: Path | None) -> None:
        """Build this tree's wheels when the handover did not.

        It builds nothing for a tree already installed, because a current one needs nothing. A repair or an
        accelerator change beside it does, and only this runtime can tell.
        """
        if self.wheels:
            return
        from daecore import package_install, source_build
        from daecore.daemon.maintenance.events import emit_maintenance_event

        wheels = self._staging / 'wheels'
        try:
            wheels.mkdir()
            built = source_build.build_wheels(
                Path(self.path), wheels, uv=package_install.require_uv(sys.executable), python=sys.executable,
                current=current,
                say=lambda work: update_progress.now(work[:1].lower() + work[1:]),
            )
        except (OSError, RuntimeError) as exc:
            stop('Could not build the source tree', str(exc))
        if package_build.source_tree_hash(self.path) != self._hash:
            stop('Source files changed during the build', 'run it again when nothing changes them')
        for event in built.events:
            emit_maintenance_event(**event)
        self.wheels, self._core = built.wheels, _compiled_core(built)

    def install(self, venv_dir: Path, _target_version: str) -> None:
        """Install this tree's wheels into another runtime, such as an accelerator flavor beside the built one.

        uv links every unchanged distribution from its cache, so an update whose dependencies did not change
        copies almost nothing.
        """
        from daecore.package_install import install_runtime

        install_runtime(str(runtime_executable(venv_dir, 'python')), wheels=self.wheels)
        if self._core is not None:
            package_build.record_core_identity(venv_dir, self._core.identity)
        if venv_dir != self._built_runtime:
            from daecore.source_build import inherit_relay_receipt

            inherit_relay_receipt(self._built_runtime, venv_dir)

    def keep_core(self, runtime: Path | None) -> None:
        """Keep a core this run built, once ``runtime`` was selected and its own record names that core.

        The record decides whether this run installed the runtime, a retry adopted it or a recovery selected it,
        so the cache never serves a core that no update has run.
        """
        core = self._core
        if core is None or core.built is None or runtime is None:
            return
        if package_build.installed_core_identity(runtime) != core.identity:
            return
        failure = package_build.store_core_wheel(core.identity, core.built)
        if failure is not None:
            term.step('warn', 'Compiled core not kept for reuse', detail=failure, stream=sys.stdout)

    def receipt(self, target: Path, *, replaces: Path | None) -> UpdateState:
        """Where the runtime at ``target`` came from."""
        from daecore.daemon import release_notices
        from daecore.daemon.update import state as update_state

        return update_state.UpdateState(
            source_kind='local', installed_version=self.version, runtime_target=str(target), source_path=self.path,
            source_hash=self._hash, source_revision=release_notices.committed_revision(self.path), checked_at=time.time())


def _compiled_core(build) -> package_build.CompiledCore | None:
    """The compiled core a handover's plan or a build of wheels names, if it has one."""
    if build.core_identity is None:
        return None
    return package_build.CompiledCore(build.core_identity, Path(build.core_built) if build.core_built else None)


def planned_packages(plan: UpdatePlan, active_version: str | None) -> PublishedRelease | LocalTree:
    """What ``plan`` installs. A folder here that is named after the package is never the source."""
    return PublishedRelease(plan, active_version) if plan.source is None else LocalTree(plan)


__all__ = ['LocalTree', 'PublishedRelease', 'planned_packages']
