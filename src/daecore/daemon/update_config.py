"""Manage the ``[update].auto`` boolean in ``daecore.toml``.

Backing module for ``daecore update --auto on`` and ``daecore update --auto off``.
Uses ``tomlkit`` so the round-trip preserves user comments and the table order
of every untouched section.

Precedence for the resolved auto-update state lives in
``daecore.daemon.auto_update.auto_update_enabled``: the
``DAECORE_AUTO_UPDATE`` env wins over this file.
"""
from __future__ import annotations

from pathlib import Path

import tomlkit


def set_auto_update(*, project_root: Path, enabled: bool) -> Path:
    """Persist ``[update].auto = enabled`` and return the touched path.

    Creates ``daecore.toml`` if it does not exist, otherwise round-trips
    the existing document so comments and unrelated tables survive.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    config_path = project_root / 'daecore.toml'
    if config_path.exists():
        doc = tomlkit.parse(config_path.read_text(encoding='utf-8'))
    else:
        doc = tomlkit.document()
    update_section = doc.get('update')
    if update_section is None:
        update_section = tomlkit.table()
        doc['update'] = update_section
    update_section['auto'] = enabled
    config_path.write_text(tomlkit.dumps(doc), encoding='utf-8')
    return config_path


def get_auto_update(*, project_root: Path) -> bool | None:
    """Read the persisted ``[update].auto`` value, or None if unset.

    Returns None when the file is missing OR the section/key is absent
    so the caller can fall back to the documented default.
    """
    config_path = project_root / 'daecore.toml'
    if not config_path.exists():
        return None
    try:
        doc = tomlkit.parse(config_path.read_text(encoding='utf-8'))
    except Exception:  # noqa: BLE001
        return None
    update_section = doc.get('update')
    if update_section is None:
        return None
    raw = update_section.get('auto')
    if raw is None:
        return None
    return bool(raw)


__all__ = [
    'get_auto_update',
    'set_auto_update',
]
