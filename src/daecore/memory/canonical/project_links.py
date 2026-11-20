"""Canonical project descriptors, confirmed attribution links and their projection work."""
from __future__ import annotations

import json
import threading
from dataclasses import astuple, replace

from daecore.memory.canonical import _rows
from daecore.workspace.project_links import ProjectDescriptor, ProjectView

_COLUMNS = 'original_id, display_name, remote, from_label, first_export_id, linked_id, minted_here'
_cached = None
_cache_lock = threading.Lock()


def project_view(conn, registry):
    """Read from the caller's pinned canonical snapshot."""
    global _cached
    epoch, revision = conn.execute(
        "SELECT e.value, r.value FROM daecore_meta e CROSS JOIN daecore_meta r "
        "WHERE e.key='memory_publication_epoch' AND r.key='project_link_revision'"
    ).fetchone()
    version = (epoch, int(revision))
    with _cache_lock:
        if _cached is not None and _cached.version == version and _cached.registry == registry:
            return _cached
        records = conn.execute(f'SELECT {_COLUMNS} FROM workspace_aliases ORDER BY original_id')
        _cached = ProjectView(registry, (ProjectDescriptor(*row) for row in records), version=version)
        return _cached


def update_local(conn, registry, descriptor, *, removed=False, accepted=()):
    """Apply one membership outcome under the registry and store writer locks."""
    key = descriptor.original_id
    row = conn.execute(f'SELECT {_COLUMNS} FROM workspace_aliases WHERE original_id=?', (key,)).fetchone()
    if not descriptor.minted_here or descriptor.first_export_id is not None:
        raise ValueError('local project registration requires a locally minted identity')
    if row and not row[-1]:
        raise ValueError('this project identity already belongs to another device')
    if removed != (registry.get(key) is None):
        raise ValueError('project registration changed before its descriptor could be saved')
    if not removed and row and row[-2] is not None:
        raise ValueError('this project identity is already linked')
    changed = False
    if removed and row:
        # The folder may have been missing for days. Its last observed remote remains evidence.
        descriptor = replace(descriptor, remote=row[2], from_label=row[3], linked_id=row[5])
    if row is None or tuple(row) != astuple(descriptor):
        conn.execute(f'INSERT INTO workspace_aliases ({_COLUMNS}) VALUES (?,?,?,?,?,?,?) '
                     'ON CONFLICT(original_id) DO UPDATE SET display_name=excluded.display_name, '
                     'remote=excluded.remote, from_label=excluded.from_label', astuple(descriptor))
        changed = True
    scopes = set()
    if removed:
        scopes.update(r[0] for r in conn.execute('SELECT original_id FROM workspace_aliases WHERE linked_id=?', (key,)))
        conn.execute('UPDATE workspace_aliases SET linked_id=NULL WHERE linked_id=?', (key,))
        if changed:
            scopes.add(key)
    elif accepted:
        rows = conn.execute(f'SELECT {_COLUMNS} FROM workspace_aliases')
        view = ProjectView(registry, (ProjectDescriptor(*row) for row in rows))
        eligible = set(view.offers(registry.get(key), descriptor.remote))
        if any(tuple(offer) not in eligible for offer in accepted):
            raise ValueError('the project link offer changed; review the folder again')
        return link_projects(conn, registry, [(offer[0], key) for offer in accepted], changed=changed, enqueue=True)
    return _finish(conn, scopes, changed=changed, enqueue=True)


def _finish(conn, scopes, *, changed, enqueue):
    holders = ()
    if changed or scopes:
        conn.execute("UPDATE daecore_meta SET value=CAST(value AS INTEGER)+1 WHERE key='project_link_revision'")
        _rows.advance_record_revision(conn)
        holders = [row[0] for row in conn.execute(
            'SELECT DISTINCT holder_id FROM canonical_citations WHERE scope IN (SELECT value FROM json_each(?))',
            (json.dumps(sorted(scopes)),))]
        if enqueue:
            for holder in holders:
                _rows.enqueue_projection(conn, holder, 'links')
        _rows.advance_links_revision(conn, holders)
    return tuple(holders)


def reconcile_restored_projects(conn, registered, missing):
    """Keep the checkpoint's attribution alongside the registry that survived restore."""
    conn.executemany(f'INSERT INTO workspace_aliases ({_COLUMNS}) VALUES (?,?,?,?,?,?,?)',
                     (astuple(descriptor) for descriptor in missing))
    cleared = conn.execute('UPDATE workspace_aliases SET linked_id=NULL WHERE linked_id IS NOT NULL AND '
                           'linked_id NOT IN (SELECT value FROM json_each(?))',
                           (json.dumps(registered),)).rowcount
    if missing or cleared:
        conn.execute("UPDATE daecore_meta SET value=CAST(value AS INTEGER)+1 WHERE key='project_link_revision'")


def link_projects(conn, registry, pairs, *, changed, enqueue):
    """Bind each original directly to a registered local project in the caller's transaction."""
    from daecore.workspace.identity import portable_remote

    sources = {source for source, _ in pairs}
    if pairs:
        targets = {target for _, target in pairs}
        registered = {e.workspace_id: e for e in registry.workspaces} if registry else {}
        if sources & (targets | registered.keys()) or len(sources) != len(pairs):
            raise ValueError('a project link needs a distinct, unregistered original')
        if any(key not in registered or registered[key].availability == 'removing' for key in targets):
            raise ValueError('the selected project is missing or being removed')
        stored = {row[0]: row[1:] for row in conn.execute(
            'SELECT original_id, minted_here, linked_id FROM workspace_aliases '
            'WHERE original_id IN (SELECT value FROM json_each(?))', (json.dumps(sorted(targets)),))}
        if any(tuple(facts) != (1, None) for facts in stored.values()):
            raise ValueError('a project link needs a registered local destination')
        # A registry can predate the creation of this installation's memory store.
        missing = (registered[key] for key in sorted(targets - stored.keys()))
        conn.executemany(f'INSERT INTO workspace_aliases ({_COLUMNS}) VALUES (?,?,?,?,?,?,?)',
                         (astuple(ProjectDescriptor.local(e, portable_remote(e.git_remote))) for e in missing))
        cursor = conn.execute("UPDATE workspace_aliases SET linked_id=json_extract(pair.value,'$[1]') "
                              "FROM json_each(?) pair WHERE original_id=json_extract(pair.value,'$[0]') AND linked_id IS NULL",
                              (json.dumps(pairs),))
        if cursor.rowcount != len(sources):
            raise ValueError('the selected project is already linked or missing')
    return _finish(conn, sources, changed=changed, enqueue=enqueue)


def apply_import(conn, plan, pairs, *, enqueue):
    plan.confirmed(pairs)
    conn.executemany(f'INSERT INTO workspace_aliases ({_COLUMNS}) VALUES (?,?,?,?,?,?,?)',
                     (astuple(row) for row in plan.missing))
    return link_projects(conn, plan.registry, pairs, changed=bool(plan.missing), enqueue=enqueue)


def citation_work_bytes(conn, scopes):
    """Budget the full holder payload and SQLite page overhead for each selected citation."""
    if not scopes:
        return 0
    return conn.execute(
        'SELECT coalesce(sum(length(CAST(r.document AS BLOB)) + 4096),0) FROM canonical_citations c '
        'JOIN records r ON r.id=c.holder_id WHERE c.scope IN (SELECT value FROM json_each(?))',
        (json.dumps(scopes),)).fetchone()[0]
