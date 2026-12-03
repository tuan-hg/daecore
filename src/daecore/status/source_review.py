"""Operator review of workspace documents and a read-only test of candidate ignore lines."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path

from daecore.eligibility import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore, pattern_problem


def _survey(root, policy, patterns):
    return survey_workspace(root, declarations=policy.sources, discovers=policy.discovery.enabled,
                            ignore_rules=WorkspaceIgnore(root, patterns))


def preview_ignore_lines(root, policy, lines):
    """Run the build's listing with the current policy and the proposed lines, including declarations."""
    from daecore.status.sources import SourceSelectionError

    for line in lines:
        if issue := pattern_problem(line):
            raise SourceSelectionError(f'--test-ignore {issue}')

    def listing(patterns):
        survey = _survey(root, policy, patterns)
        if not survey.complete:
            raise RuntimeError(survey.error or 'workspace listing incomplete')
        return {file.workspace_path(key, survey.anchors) for key, file in survey.files.items()}

    previous = listing(policy.ignore_patterns)
    proposed = listing((*policy.ignore_patterns, *lines))
    return {'lines': list(lines), 'excluded': sorted(previous - proposed), 'kept': sorted(proposed),
            'newly_included': sorted(proposed - previous)}


def _count_selections(groups, root, policy):
    """Count today's eligible files in each displayed action, including unflagged files."""
    actions = {}
    for group in groups:
        group['selected_count'] = group['selected_flagged_count'] = 0
        actions[group['path'], group['declaration'], group['folder']] = group, {f['path'] for f in group['files']}
    if not actions:
        return
    survey = _survey(root, policy, policy.ignore_patterns)
    if not survey.complete:
        for group in groups:
            group['selected_count'] = group['selected_flagged_count'] = None
        return
    for key, file in survey.files.items():
        path, declaration = file.workspace_path(key, survey.anchors), file.source_name
        action = actions.get((path, declaration, False))
        parent = path
        while action is None and parent:
            parent = parent.rpartition('/')[0]
            action = actions.get((parent or '.', declaration, True))
        if action is not None:
            group, flagged = action
            group['selected_count'] += 1
            group['selected_flagged_count'] += path in flagged


@contextmanager
def _snapshot(config):
    from daecore.memory.citation_lookup import CitationSnapshot
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.memory.support_reads import upkeep_snapshot
    from daecore.storage.index import connections
    from daecore.storage.index.generations import capture_generation_snapshot

    path = capture_generation_snapshot(config.index_path).path
    with ExitStack() as stack:
        try:
            store = MemoryStore(config, create=False, recovery_ro=True)
        except StoreNotProvisionedError:
            from daecore.storage.index.payloads import payloads

            conn = connections.open_db_readonly(path, allow_wal=True, require_current_schema=True)
            stack.callback(conn.close)
            stack.enter_context(payloads(conn).lease())
            conn.execute('BEGIN')
            yield conn, None
        else:
            stack.callback(store.close)
            reader, conn = stack.enter_context(upkeep_snapshot(store, path, config=config, include_text=True))
            reader.attach_query_snapshot(conn)
            yield conn, CitationSnapshot(reader)


def _references(conn, snapshot, view, scopes, consent, document):
    from daecore.memory.citation_lookup import incoming_citations
    from daecore.memory.index_projection import link_revisions

    after = None
    while snapshot is not None:
        rows, after, _ = incoming_citations(snapshot, conn, document.id, visible_scopes=scopes, consent=consent,
                                            documents=view, after=after, limit=1, examine=64)
        if rows:
            return True, True
        if after is None:
            break
    after = None
    while True:
        edges, after, _ = view.incoming(document, reference=document.id, after=after, examine=64)
        for edge in edges:
            if edge.owner is None and edge.source_id != document.id:
                return False, True
            if edge.owner and snapshot is not None:
                record = snapshot.get(edge.source_id)
                if record and link_revisions(record).get(edge.owner) == edge.revision:
                    return False, True
        if after is None:
            return False, False


def build_review(*, workspace=None, lines=None):
    from daecore.config import load_authority_document, load_config, resolve_workspace_policy
    from daecore.memory.consent import consent_state
    from daecore.memory.policy import consented_source_ids, indexed_memory_selection
    from daecore.storage.index.hygiene_review import matching_examples, workspace_review
    from daecore.storage.index.link_view import IndexLinkView
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import resolve_selector

    registry = load_registry()
    authority = load_authority_document()
    entries = registry.serving_workspaces()
    if workspace is not None:
        selected = resolve_selector(registry, workspace)
        entries = [entry for entry in entries if entry.workspace_id == selected.workspace_id]
    if lines is not None:
        return {'workspaces': [{
            'workspace_id': entry.workspace_id, 'name': entry.display_name,
            **preview_ignore_lines(Path(entry.root_path), resolve_workspace_policy(authority, entry.workspace_id), lines),
        } for entry in entries]}
    consent = consent_state()
    roots = {entry.workspace_id: entry.root_path for entry in registry.workspaces}
    selected = tuple(entry.workspace_id for entry in entries)
    imports = consented_source_ids(consent)
    reports = []
    with _snapshot(load_config()) as (conn, snapshot):
        view = IndexLinkView(conn, selected, roots=roots, imports=imports,
                             memory_selection=indexed_memory_selection(consent, current=True) if snapshot else
                             ('SELECT NULL AS id WHERE 0', ()))
        for entry in entries:
            ws = entry.workspace_id
            report = workspace_review(conn, ws, visibility=view.visibility(ws))
            policy = resolve_workspace_policy(authority, ws)
            _count_selections(report['groups'], Path(entry.root_path), policy)
            declarations = {s.name: s for s in policy.sources}
            for group in report['groups']:
                if name := group['declaration']:
                    source = declarations.get(name)
                    group['current_declaration'] = (
                        {'name': name, 'path': source.path, 'files': list(source.files)} if source else None
                    )
                for file in group['files']:
                    document = view.document(ws, file['path'])
                    if document is None:
                        raise RuntimeError('the workspace selection changed during its review')
                    for facts in file['signals'].values():
                        if 'shared_units' in facts:
                            facts['passages'] = matching_examples(conn, ws, file['path'], facts['path'])
                    file['memory_cites'], file['has_inbound_reference'] = _references(
                        conn, snapshot, view, (*selected, *imports), consent, document)
            reports.append({'workspace_id': ws, 'name': entry.display_name, **report})
    return {'workspaces': reports}
