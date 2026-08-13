"""Shared test helper: author a schema-v2 configuration authority file.

Most suites isolate ``DAECORE_HOME`` to a tmp dir; any test that registers
workspaces must also give the installation its authority document (the
exactly-one-stanza-per-registered-workspace contract is enforced at load).
"""
from __future__ import annotations

from pathlib import Path


def write_authority(
    home: Path,
    *,
    workspace_ids: tuple[str, ...] = (),
    global_ignore: tuple[str, ...] = (),
    stanza_bodies: dict[str, str] | None = None,
    top_level: str = '',
) -> Path:
    """Write ``<home>/daecore.toml`` (schema v2) and return its path.

    ``stanza_bodies`` maps a workspace id to raw TOML lines placed under its
    stanza (sources/ignore/discovery tables, already fully qualified).
    """
    lines = ['schema_version = 2', '']
    if top_level:
        lines.append(top_level)
        lines.append('')
    if global_ignore:
        lines.append('[ignore]')
        patterns = ', '.join(f'"{p}"' for p in global_ignore)
        lines.append(f'patterns = [{patterns}]')
        lines.append('')
    bodies = stanza_bodies or {}
    for ws_id in workspace_ids:
        lines.append(f'[workspace."{ws_id}"]')
        body = bodies.get(ws_id, '')
        if body:
            lines.append(body)
        lines.append('')
    target = home / 'daecore.toml'
    target.write_text('\n'.join(lines), encoding='utf-8')
    return target


def docs_source_stanza(
    wsid: str,
    *,
    name: str = 'docs',
    path: str = 'docs',
    glob: str = '*.md',
    recursive: bool = True,
    extra: str = '',
) -> str:
    """One declared ``[[workspace."<id>".sources]]`` block (the common shape)."""
    lines = [
        f'[[workspace."{wsid}".sources]]',
        f'name = "{name}"',
        f'path = "{path}"',
        f'glob = "{glob}"',
        f'recursive = {str(recursive).lower()}',
    ]
    if extra:
        lines.append(extra)
    return '\n'.join(lines)


def write_stanzas(
    ids_to_bodies: dict[str, str],
    *,
    global_ignore: tuple[str, ...] = (),
    top_level: str = '',
) -> Path:
    """Author the current home's authority with exactly these stanzas.

    For fixtures that drive builds with in-memory ``Registry`` objects (no
    disk registration): the resolver reads only the target workspace's
    stanza, so the file need not mirror a disk registry.
    """
    from daecore.paths import home as _home

    target = _home()
    target.mkdir(parents=True, exist_ok=True)
    return write_authority(
        target,
        workspace_ids=tuple(ids_to_bodies),
        global_ignore=global_ignore,
        stanza_bodies=ids_to_bodies,
        top_level=top_level,
    )


def sync_authority_with_registry(
    stanza_bodies: dict[str, str] | None = None,
    *,
    global_ignore: tuple[str, ...] = (),
    top_level: str = '',
    home: Path | None = None,
) -> Path:
    """Author one stanza per currently-registered workspace.

    The exactly-one-stanza contract binds registration to the authority
    file; fixtures that call ``register_workspace`` directly use this to
    stay valid (production couples the two writes in the absorb
    transaction).
    """
    from daecore.paths import home as _home
    from daecore.workspace.registry import load_registry

    ids = tuple(
        entry.workspace_id for entry in load_registry().workspaces
    )
    return write_authority(
        home if home is not None else _home(),
        workspace_ids=ids,
        global_ignore=global_ignore,
        stanza_bodies=stanza_bodies,
        top_level=top_level,
    )
