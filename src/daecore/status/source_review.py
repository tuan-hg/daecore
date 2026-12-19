"""Operator review of workspace documents and a read-only test of candidate ignore lines."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path

from daecore.eligibility.survey_walk import survey_workspace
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
        return set(survey.files)

    previous = listing(policy.ignore_patterns)
    proposed = listing((*policy.ignore_patterns, *lines))
    return {'lines': list(lines), 'excluded': sorted(previous - proposed), 'kept': sorted(proposed),
            'newly_included': sorted(proposed - previous)}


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


def _references(conn, snapshot, view, citations, scopes, consent, document):
    from daecore.memory.citation_lookup import incoming_citations
    from daecore.memory.index_projection import link_revisions

    after = None
    while snapshot is not None:
        rows, after, _ = incoming_citations(snapshot, conn, document.id, visible_scopes=scopes, consent=consent,
                                            citations=citations, after=after, limit=1, examine=64)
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
    from daecore.server.reads.links import project_roots
    from daecore.storage.index.citation_reading import IndexCitationView
    from daecore.storage.index.hygiene_review import (
        group_selections,
        matching_examples,
        workspace_review,
    )
    from daecore.storage.index.link_view import IndexLinkView
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import resolve_selector

    registry = load_registry()
    authority = load_authority_document()
    entries = registry.workspaces if lines is not None else registry.serving_workspaces()
    if workspace is not None:
        selected = resolve_selector(registry, workspace)
        entries = [entry for entry in entries if entry.workspace_id == selected.workspace_id]
    if lines is not None:
        return {'workspaces': [{
            'workspace_id': entry.workspace_id, 'name': entry.display_name,
            **preview_ignore_lines(Path(entry.root_path), resolve_workspace_policy(authority, entry.workspace_id), lines),
        } for entry in entries]}
    consent = consent_state()
    selected = tuple(entry.workspace_id for entry in entries)
    imports = consented_source_ids(consent)
    reports = []
    with _snapshot(load_config()) as (conn, snapshot):
        roots = project_roots(snapshot.database if snapshot else None,
                              {'registry': asdict(registry), 'project_registry': registry})
        view = IndexLinkView(conn, selected, roots=roots, imports=imports,
                             memory_selection=indexed_memory_selection(consent, current=True) if snapshot else
                             ('SELECT NULL AS id WHERE 0', ()))
        scopes = (*selected, *imports)
        citations = IndexCitationView(conn, scopes, roots=roots, documents=view)
        for entry in entries:
            ws = entry.workspace_id
            report = workspace_review(conn, ws, visibility=view.visibility(ws))
            policy = resolve_workspace_policy(authority, ws)
            for group in report['groups']:
                for file in group['files']:
                    document = view.document(ws, file['path'])
                    if document is None:
                        raise RuntimeError('the workspace selection changed during its review')
                    for facts in file['signals'].values():
                        if 'shared_units' in facts:
                            facts['passages'] = matching_examples(conn, ws, file['path'], facts['path'])
                    file['memory_cites'], file['has_inbound_reference'] = _references(
                        conn, snapshot, view, citations, scopes, consent, document)
            if report['groups']:
                root = Path(entry.root_path)
                survey = _survey(root, policy, policy.ignore_patterns)
                report['groups'] = group_selections(report['groups'], survey, root, policy.ignore_patterns)
            declarations = {s.name: s for s in policy.sources}
            for group in report['groups']:
                if name := group['declaration']:
                    source = declarations.get(name)
                    group['current_declaration'] = (
                        {'name': name, 'path': source.path, 'files': list(source.files)} if source else None
                    )
            reports.append({'workspace_id': ws, 'name': entry.display_name, **report})
    return {'workspaces': reports}
