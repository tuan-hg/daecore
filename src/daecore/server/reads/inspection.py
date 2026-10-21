"""Optional facts for the MCP inspection view, outside the shared CLI read.

The input is the successful, canonical-id payload from ``execute_inspection``.
Each enrichment reopens a read-only boundary; missing or changed evidence stays
absent. It never constructs a searcher, prepares a store, or fails inspection.
"""
from __future__ import annotations

import logging

from daecore import read_posture
from daecore.server.reads.attribution import read_creators
from daecore.server.reads.dating import STORED_BASIS_SQL, passage_basis
from daecore.server.reply_views import InspectionExtras

_LOG = logging.getLogger(__name__)


def read_inspection_extras(payload: dict, *, serving) -> InspectionExtras:
    """Best-effort creator and document-date basis for a successful inspection.

    ``serving`` is the current ServingContext. Ordinary failures return empty
    extras, preserving the successful primary read. Imported memories need no
    extra read: their source provider is already in the record metadata.
    """
    from daecore.server.scoping import workspace_name, workspace_names

    record = payload.get('record')
    occurrence = payload.get('occurrence')
    named = (record or occurrence or {}).get('workspace_id')
    try:
        workspace = workspace_name(named, workspace_names()) if named is not None else None
    except Exception:  # noqa: BLE001 -- the name is optional enrichment too
        workspace = None
    try:
        if record is not None and record['id'].startswith('mem_'):
            with serving.inspection_store() as store:
                if store is None:
                    return InspectionExtras(workspace=workspace)
                with store.backend.query_snapshot() as reader:
                    current = reader.get_record(record['id'])
                    if current is None:
                        return InspectionExtras(workspace=workspace)
                    from daecore.time_utils import format_time

                    if (current.correction_revision_identity != record.get('revision_identity')
                            or format_time(current.created_at) != record.get('created_at')):
                        return InspectionExtras(workspace=workspace)
                    creator = read_creators(reader, [record['id']]).get(record['id'], {})
                    return InspectionExtras(creator_client=_known(creator.get('client')),
                                            creator_model=_known(creator.get('model')), workspace=workspace)
        if occurrence is not None and occurrence.get('corpus_date') is not None:
            with serving.inspection_index() as conn:
                if conn is None:
                    return InspectionExtras(workspace=workspace)
                row = conn.execute(
                    f'SELECT corpus_date, {STORED_BASIS_SQL.format(alias="c")} AS stored_basis '
                    'FROM chunks c WHERE c.id = ?', (occurrence['id'],),
                ).fetchone()
                if row is not None and row['corpus_date'] == occurrence['corpus_date']:
                    return InspectionExtras(corpus_date_basis=passage_basis('corpus_date', row['stored_basis']),
                                            workspace=workspace)
    except Exception:  # noqa: BLE001 -- optional MCP enrichment cannot retract the primary evidence
        if not read_posture.active():
            _LOG.debug('inspection enrichment unavailable', exc_info=True)
    return InspectionExtras(workspace=workspace)


def _known(value) -> str | None:
    return value if isinstance(value, str) and value else None


__all__ = ['read_inspection_extras']
