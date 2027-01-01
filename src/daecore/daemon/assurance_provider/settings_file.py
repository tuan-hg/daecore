"""The settings file: whether the settings load beside the workspace list, and the port they give the service."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from daecore import file_probe
from daecore.assurance.campaign import SubjectWatch
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ObservationVerdict, ProviderResult
from daecore.daemon.assurance_provider.check import Check
from daecore.time_utils import utc_now

_MAX_SETTINGS_BYTES = 1_048_576


def settings_port(home: Path) -> int:
    """The ``[setup.daemon] port`` of the settings file in ``home``."""
    from daecore.config import build_setup_config, load_authority_document

    document = load_authority_document(home / "daecore.toml")
    return build_setup_config(document.raw.get("setup") or {}).daemon_port


class _WorkspacesDiffer(ValueError):
    """The settings file is sound, but it does not load beside the workspace list."""


def _load_settings_document(path: Path):
    """Parse the settings file and check each value, and its workspaces, as runtime readers will."""
    from daecore.config import (
        load_authority_document,
        resolve_authority_values,
        validate_against_registry,
    )
    from daecore.workspace.registry import Registry, load_registry

    document = load_authority_document(path)
    resolve_authority_values(document, Registry())
    registry = load_registry(path.parent)
    try:
        validate_against_registry(document, registry)
    except ValueError as exc:
        raise _WorkspacesDiffer from exc
    return document


def _unreadable(path: Path) -> tuple[str, int] | None:
    """Why the file cannot be parsed, with how many files that judged, or None when it can be tried."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return "configuration_authority_missing", 0
    except OSError:
        return "configuration_authority_unreadable", 0
    if size > _MAX_SETTINGS_BYTES:
        return "configuration_authority_oversized", 1
    return None if file_probe.path_is_file(path) else ("configuration_authority_invalid", 1)


class SettingsFileProvider(Check):
    """Whether the settings load: the file is there, readable and valid, the workspace list can be used and names the
    same workspaces, and the file holds only keys this release reads. Checks that need the settings point here."""

    provider_id = "runtime.settings.provider"
    provider_version = "3"

    def __init__(self, home: Path, *, document_loader: Callable[[Path], object] | None = None, clock=utc_now) -> None:
        super().__init__(clock=clock)
        self._path = Path(home) / "daecore.toml"
        self._workspace_list = Path(home) / "workspaces.toml"
        self._document_loader = document_loader or _load_settings_document
        # A saved settings file or workspace list is re-checked on the background service's next pass.
        self._watch = SubjectWatch(clock)
        self.evidence_changed_at = self._watch.evidence_changed_at

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_own(health)
        self._watch.look((self._path, self._workspace_list))
        if (refused := _unreadable(self._path)) is not None:
            return self._failed(*refused)
        try:
            ignored_keys = self._document_loader(self._path).unknown_keys
        except Exception as exc:  # noqa: BLE001 - an invalid file is the evidence
            reason, fault = self._fault(exc)
            return self._failed(reason, 1, (fault,) if fault else ())
        if not ignored_keys:
            return self._result(ObservationVerdict.PASS, "settings_file_verified", {"configuration_files": 1})
        # Names only, never values: a key path is structure, not content.
        shown = ignored_keys if len(ignored_keys) <= 20 else (*ignored_keys[:19], f"and {len(ignored_keys) - 19} more")
        return self._result(ObservationVerdict.WARN, "configuration_keys_ignored",
                            {"configuration_files": 1, "ignored_keys": len(ignored_keys)}, tuple(shown))

    def _fault(self, exc: Exception) -> tuple[str, str | None]:
        """Why the settings do not load, and the file and place where that is known."""
        from daecore.config import setting_at_fault
        from daecore.workspace.registry import RegistryError

        if isinstance(exc, RegistryError):
            return "workspace_registry_unavailable", exc.brief
        if isinstance(exc, _WorkspacesDiffer):
            return "configuration_workspaces_differ", setting_at_fault(exc.__cause__, self._path)
        return "configuration_authority_invalid", setting_at_fault(exc, self._path)

    def _failed(self, reason: str, files: int, details: tuple[str, ...] = ()) -> ProviderResult:
        return self._result(ObservationVerdict.FAIL, reason, {"configuration_files": files}, details)


__all__ = ["SettingsFileProvider", "settings_port"]
