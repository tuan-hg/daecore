"""The workspaces a table holds, by one index lookup for each instead of a read of every row."""
from __future__ import annotations


def held_workspaces(conn, table: str) -> set[str]:
    """Every workspace in ``table``, a name from static code whose ``workspace_id`` leads one of its indexes."""
    return {str(workspace) for (workspace,) in conn.execute(
        f'WITH RECURSIVE held(id) AS (SELECT min(workspace_id) FROM {table} UNION ALL '
        f'SELECT (SELECT min(workspace_id) FROM {table} WHERE workspace_id>held.id) FROM held WHERE held.id IS NOT NULL) '
        'SELECT id FROM held WHERE id IS NOT NULL')}
