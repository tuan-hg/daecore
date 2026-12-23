"""The settings file: whether every consumer can use it, and the port it gives the service."""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

from daecore import exception_text, file_probe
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


def _load_settings_document(path: Path):
    """Parse the settings file and check each value as runtime readers will."""
    from daecore.config import load_authority_document, resolve_authority_values
    from daecore.workspace.registry import Registry

    document = load_authority_document(path)
    resolve_authority_values(document, Registry())
    return document


def _invalid_setting(exc: Exception, path: Path) -> tuple[str, ...]:
    """The file, key and rule a settings error names, as a Doctor detail.

    The full path and the echoed value stay out: a value is always the message's trailing `` (got ...)``, so
    the rule before it is structure. A TOML syntax error keeps only its position, since the decoder may quote
    what was written.
    """
    from daecore.config import AuthorityConfigError

    prefix = ' '.join(str(path).split()) + ': '
    text = exception_text.reason(exc)
    if not isinstance(exc, AuthorityConfigError) or not text.startswith(prefix):
        return ()
    rule = text[len(prefix):].split(' (got ', 1)[0]
    if rule.startswith('invalid TOML'):
        position = re.search(r'\((at line \d+, column \d+|at end of document)\)$', rule)
        rule = 'invalid TOML' + (f' {position.group(0)}' if position else '')
    rule = ''.join(char if char.isprintable() else '?' for char in rule)
    return (f'{path.name}: {rule}'[:512],)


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
    """The settings file: present, readable, valid, and holding only keys this release reads.

    The workspace list's file name is checked first: a list still under its retired name needs a manual rename
    before settings are read.
    """

    provider_id = "runtime.settings.provider"
    provider_version = "1"

    def __init__(self, home: Path, *, document_loader: Callable[[Path], object] | None = None, clock=utc_now) -> None:
        super().__init__(clock=clock)
        self._path = Path(home) / "daecore.toml"
        self._document_loader = document_loader or _load_settings_document
        # A saved settings file is re-checked on the background service's next pass.
        self._watch = SubjectWatch(clock)
        self.evidence_changed_at = self._watch.evidence_changed_at

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_own(health)
        self._watch.look((self._path,))
        from daecore.workspace.registry import (
            RegistryRenameRequiredError,
            require_current_registry_name,
        )

        try:
            require_current_registry_name(self._path.parent)
        except RegistryRenameRequiredError:
            return self._failed("workspace_registry_rename_required", 0)
        if (refused := _unreadable(self._path)) is not None:
            return self._failed(*refused)
        try:
            ignored_keys = self._document_loader(self._path).unknown_keys
        except Exception as exc:  # noqa: BLE001 - an invalid file is the evidence
            return self._failed("configuration_authority_invalid", 1, _invalid_setting(exc, self._path))
        if not ignored_keys:
            return self._result(ObservationVerdict.PASS, "settings_file_verified", {"configuration_files": 1})
        # Names only, never values: a key path is structure, not content.
        shown = ignored_keys if len(ignored_keys) <= 20 else (*ignored_keys[:19], f"and {len(ignored_keys) - 19} more")
        return self._result(ObservationVerdict.WARN, "configuration_keys_ignored",
                            {"configuration_files": 1, "ignored_keys": len(ignored_keys)}, tuple(shown))

    def _failed(self, reason: str, files: int, details: tuple[str, ...] = ()) -> ProviderResult:
        return self._result(ObservationVerdict.FAIL, reason, {"configuration_files": files}, details)


__all__ = ["SettingsFileProvider", "settings_port"]
