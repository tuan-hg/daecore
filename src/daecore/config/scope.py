"""Scope auto-detection heuristic for daecore recall filtering."""
from __future__ import annotations

import json
from pathlib import Path

from daecore.config.schema import VALID_SCOPE_MODES, ConfigError, ScopeConfig


def count_distinct_scopes(records_path: Path) -> int:
    """Count distinct non-empty scope values in *records_path*.

    Returns 0 when the file is absent or unreadable.  Used by scope
    auto-detect to decide between ``relaxed`` (0 or 1 scope) and
    ``strict`` (≥2 scopes) defaults.
    """
    if not records_path.exists():
        return 0
    scopes: set[str] = set()
    try:
        for line in records_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            scope_val = obj.get("scope") or ""
            if scope_val:
                scopes.add(scope_val)
    except OSError:
        return 0
    return len(scopes)


def auto_detect_scope_mode(records_path: Path) -> str:
    """Return ``"strict"`` when ≥2 distinct scopes are in the store, else ``"relaxed"``."""
    return "strict" if count_distinct_scopes(records_path) >= 2 else "relaxed"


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
