"""Scope-mode auto-detection for the install-wide memory containment policy."""
from __future__ import annotations

from pathlib import Path

from daecore.config.schema import VALID_SCOPE_MODES, ConfigError, ScopeConfig


def count_registered_workspaces() -> int:
    """Count registered workspaces; 0 when the registry is absent/unreadable.

    Drives the ``[scope]`` mode auto-detect: containment is keyed on
    origin-workspace attribution, so the registry — not the store's
    historical contents — is the signal for whether more than one
    workspace exists.
    """
    try:
        from daecore.workspace.registry import load_registry

        return len(load_registry().workspaces)
    except Exception:  # noqa: BLE001 — absent/malformed registry means no workspaces
        return 0


def auto_detect_scope_mode(records_path: Path | None = None) -> str:
    """Auto-detected ``[scope]`` mode.

    Multi-workspace installs default to ``all`` (memory is federated across
    workspaces; silently narrowing recall to one workspace would hide the
    others' records); single/zero-workspace installs default to ``relaxed``.
    ``records_path`` is accepted for call-site parity and unused — the
    registry, not the store file, carries the signal.
    """
    return "all" if count_registered_workspaces() >= 2 else "relaxed"


def _build_scope_config(raw: dict, records_path: Path) -> ScopeConfig:
    """Parse ``[scope]`` TOML section; apply auto-detect when no explicit mode."""
    explicit_mode = raw.get("mode")
    if explicit_mode is not None:
        explicit_mode = str(explicit_mode)
        if explicit_mode not in VALID_SCOPE_MODES:
            raise ConfigError(
                f"scope.mode must be one of {sorted(VALID_SCOPE_MODES)} "
                f"(got {explicit_mode!r})"
            )
        return ScopeConfig(mode=explicit_mode, _auto_detected=False)
    detected = auto_detect_scope_mode(records_path)
    return ScopeConfig(mode=detected, _auto_detected=True)
