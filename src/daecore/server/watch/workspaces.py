"""Which registered workspace owns a path, and the settings its files are indexed under."""
from __future__ import annotations

import os
import threading
from collections.abc import Callable
from pathlib import Path

from daecore.config import Config
from daecore.server.watch.file_memo import FileMemo


def _registry_path() -> Path:
    from daecore.workspace.registry import registry_path

    return registry_path()


def _load_registry():
    from daecore.workspace.registry import load_registry

    return load_registry()


class WatchedWorkspaces:
    """The registry and each serving workspace's settings, kept until something changes them.

    ``verify_with`` gives the check of a workspace's root. Until then every root counts as checked.
    """

    def __init__(self, serving) -> None:
        self._serving = serving
        self._registry = FileMemo(_registry_path, _load_registry)
        self._configs: dict[str, Config] | None = None
        self._configs_lock = threading.RLock()
        self._verified: Callable[[object], bool] | None = None

    def verify_with(self, verified: Callable[[object], bool]) -> None:
        self._verified = verified

    def invalidate(self) -> None:
        with self._configs_lock:
            self._configs = None

    def registry(self):
        """The workspace registry, read again once its file changes."""
        return self._registry.get()

    def verified(self, entry) -> bool:
        return self._verified is None or self._verified(entry)

    def configs(self) -> dict[str, Config]:
        """Bind watch roots to the current settings without walking or reading their documents."""
        from daecore.config import load_authority_document, resolve_workspace_policy
        from daecore.retrieval.build.workspaces import CandidateWorkspace

        with self._configs_lock:
            if self._configs is not None:
                return self._configs
        registry = self.registry()
        doc = load_authority_document()
        resolved = {}
        for entry in registry.serving_workspaces():
            if not self.verified(entry):
                continue
            policy = resolve_workspace_policy(doc, entry.workspace_id)
            resolved[entry.workspace_id] = CandidateWorkspace.from_policy(self._serving.config(), entry, policy).config
        with self._configs_lock:
            self._configs = resolved
        return resolved

    def config_for(self, path: Path) -> Config | None:
        """Resolve the indexing Config for a watched file event.

        Looks up the registered workspace CONTAINING the file (longest-root-wins)
        in the cached workspace-config map. Returns None when no registered workspace
        owns the path (an un-absorbed edit is not indexed) so the caller can skip
        rather than misattribute the edit to daecore's own corpus.
        """
        configs = self.configs()
        entry = self.registry().workspace_for_path(path)
        return None if entry is None else configs.get(entry.workspace_id)

    def unverified_owner(self, path: Path):
        """Retain events while the first root probe is pending, without source I/O."""
        if self._verified is None:
            return None
        entry = self.registry().workspace_for_path(path)
        if entry is None or entry.disabled or entry.availability != 'available' or self._verified(entry):
            return None
        return entry

    def is_disabled(self, scope: str) -> bool:
        """True when ``scope`` names a registered workspace the operator disabled.

        Queue payloads carry the Config resolved at enqueue time, so a drain that
        runs after ``daecore disable <workspace>`` must re-check the registry:
        buffered work for a disabled workspace is dropped, per the availability
        contract — an event can otherwise sit deferred behind a maintenance fence
        for minutes and then index a workspace the operator turned off. A
        path-shaped scope (single-repo mode, no workspace id) never matches; a
        registry read failure fails open so a transient fault cannot drop live
        work for an enabled workspace.
        """
        try:
            registry = self.registry()
            entry = registry.get(scope) if registry is not None else None
        except Exception:  # noqa: BLE001 - fail open on registry read faults
            return False
        return entry is not None and entry.disabled

    def watch_specs(self, config: Config) -> list[tuple[Path, bool]]:
        """Resolve one recursive corpus watch root per registered workspace.

        Watching every declared or discovered source creates hundreds of watchdog
        emitter threads and thousands of Windows handles in larger installations.
        The event handler already applies the workspace's parser, source, and ignore
        policy, so one recursive workspace-root observer has the same admission
        boundary with bounded operating-system resources.
        """
        configs = list(self.configs().values())
        if not configs and not getattr(config, 'is_global', False):
            configs = [config]
        return existing_roots((workspace.repo_root for workspace in configs), lambda root: os.path.normcase(str(root)))

    def roots_to_keep(self, config: Config) -> set:
        """The roots whose watches stay while their settings are read again."""
        from daecore.workspace.identity import root_key

        if not getattr(config, 'is_global', False):
            return set()
        # Pending policy does not prove that existing healthy roots disappeared.
        return {root_key(entry.root_path) for entry in self.registry().serving_workspaces()}


def existing_roots(paths, key: Callable[[Path], object]) -> list[tuple[Path, bool]]:
    """Each folder that is there, once, to watch with everything below it."""
    roots = {}
    for path in paths:
        try:
            root = Path(path).resolve()
        except OSError:
            continue
        if root.exists() and root.is_dir():
            roots.setdefault(key(root), root)
    return [(root, True) for root in roots.values()]
