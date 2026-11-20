"""Workspace names for the MCP inspection view, outside the shared CLI read.

The input is the successful, canonical-id payload from ``execute_inspection``,
which already holds every fact read from the store. Names come from the
registered folders and retained project descriptors; when it cannot be read they stay absent, and inspection
never fails for them.
"""
from __future__ import annotations

from daecore.server.reply_views import InspectionExtras


def read_inspection_extras(payload: dict, *, names=None) -> InspectionExtras:
    """The public names of the workspace an inspected item belongs to and of those that saved its text."""
    from daecore.memory.records.schema import workspace_origins
    from daecore.server.scoping import origin_workspace_names, workspace_name, workspace_names

    record = payload.get('record')
    occurrence = payload.get('occurrence')
    named = (record or occurrence or payload.get('document') or {}).get('workspace_id')
    try:
        metadata = (record or {}).get('metadata') or {}
        origins = workspace_origins(named, metadata.get('corroboration_origins')) if record is not None else ()
        if named is None and all(origin is None for origin in origins):
            return InspectionExtras()
        if names is None:
            names = workspace_names()
        return InspectionExtras(
            workspace=workspace_name(named, names) if named is not None else None,
            origin_workspaces=tuple(origin_workspace_names(origins, names, include_single=named is None)))
    except Exception:  # noqa: BLE001 -- the names are optional enrichment
        return InspectionExtras()


__all__ = ['read_inspection_extras']
