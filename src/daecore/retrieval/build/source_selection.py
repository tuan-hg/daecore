"""Resolve the source population shared by builds and recovery proofs: frozen for a build, or read live for a proof
that builds nothing. Also say which workspaces would stop a build."""
from __future__ import annotations

import dataclasses
import time
from collections.abc import Mapping
from contextlib import closing

from daecore.storage.index.document_reads import retained_document_texts

# The reason for a workspace the served generation holds and the build was not asked to include.
LEFT_OUT = 'not in this build'


class ProofIncomplete(ValueError):
    """Documents cannot prove a reference absent: a file the proof needs has no current read, or a name that could
    hold one could not be listed or examined."""


def sealed_document_texts(conn):
    """A candidate's complete document texts for a proof, as ``retained_document_texts`` gives them. A file the
    candidate selected that has no current read, because it waits for one or its read failed, refuses with
    ``ProofIncomplete``, as does a workspace whose last look could not list or examine everything, since a file
    there may hold no row: a dependency no one could read cannot prove a reference absent."""
    unread = [f'{workspace_id}: {key}' for workspace_id, key in conn.execute(
        "SELECT workspace_id, source_path FROM ledger_files WHERE verdict IS NULL OR attempt_cause IS NOT NULL "
        "OR pending = 'read' ORDER BY workspace_id, source_path")]
    if unread:
        more = f' (and {len(unread) - 5} more)' if len(unread) > 5 else ''
        raise ProofIncomplete(f'files with no current read: {", ".join(unread[:5])}{more}')
    unseen = [str(row[0]) for row in conn.execute(
        'SELECT workspace_id FROM ledger_workspaces WHERE NOT walk_complete ORDER BY workspace_id')]
    if unseen:
        raise ProofIncomplete('; '.join(f'{workspace_id}: its last look could not list or examine everything'
                                        for workspace_id in unseen))
    return retained_document_texts(conn)


@dataclasses.dataclass(frozen=True)
class LiveSources:
    """Enabled workspaces' eligible files as they are now, for a dependency proof that builds nothing."""

    workspaces: tuple

    def dependency_texts(self):
        """Read every eligible file once through the checked reader, under the owner a ledger build reads it under,
        and store nothing.

        An incomplete listing or a required read paused by the decoder level raises ``ProofIncomplete``.
        Other file read failures propagate to the caller.
        """
        from daecore.documents.record_units import document_dependency_texts
        from daecore.file_read import ReadFailed
        from daecore.retrieval import file_ingest
        from daecore.retrieval.corpus_date import GitState
        from daecore.retrieval.document_projection import CorpusPass
        from daecore.retrieval.survey_storage import runtime_survey_storage

        corpus = CorpusPass.without_history(at=time.time())
        with closing(GitState()) as dates:
            for workspace in self.workspaces:
                with runtime_survey_storage():
                    survey = workspace.survey()
                if not survey.complete:
                    unseen = [*survey.unlisted, *survey.unexamined] or [survey.error]
                    more = f' (and {len(unseen) - 5} more)' if len(unseen) > 5 else ''
                    raise ProofIncomplete(f'{workspace.workspace_id}: names it could not list or examine: '
                                          f'{", ".join(map(str, unseen[:5]))}{more}')
                owners = workspace.rules.sources
                date_cache: dict = {}
                with file_ingest.FileRun(workspace.workspace_id, git_state=dates) as run:
                    for key in sorted(survey.files):
                        try:
                            document = file_ingest.read_document(
                                workspace.config, owners[survey.files[key].source_name], workspace.root / key, corpus=corpus,
                                run=run, date_cache=date_cache, ignore_rules=survey.ignore_rules)
                        except ReadFailed as error:
                            if error.cause != 'decoder_level':
                                raise
                            raise ProofIncomplete(f'{workspace.workspace_id}: no current decoder read for {key}') from error
                        if document is not None:
                            yield from document_dependency_texts(document)

    def dependency_view(self):
        from daecore.memory.correction_dependencies import source_view

        return source_view(self.dependency_texts())


def live_sources(config, registry) -> LiveSources:
    """The registry's enabled workspaces as a ledger build would read them now, for a proof read from their files.

    Their availability is observed without being recorded, as a fenced publication must, and a workspace found
    unavailable is left out.
    """
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.retrieval.build.workspaces import CandidateWorkspace

    unavailable = {}
    if config.authority_geometry_hash is not None:
        from daecore.workspace.availability import prepare_refresh

        registry, unavailable = prepare_refresh(registry, persist=False)
    document = load_authority_document()
    # A read needs only the workspace's identity and root. Resolving its whole configuration would list and read its
    # files a second time.
    return LiveSources(tuple(
        CandidateWorkspace.from_policy(config, entry, resolve_workspace_policy(document, entry.workspace_id))
        for entry in registry.enabled_workspaces() if entry.workspace_id not in unavailable))


def build_blocker(config, *, copies: bool) -> tuple[str, str] | None:
    """What would make a build of every workspace refuse now, and how to fix it.

    Any build needs an enabled workspace. One that cannot start as a copy of the served index must also read every
    workspace that index holds, unless ``DAECORE_ALLOW_EMPTY_REBUILD`` lets it drop them. Availability is observed
    without being recorded, and no file is read.
    """
    from daecore import envconf, file_probe
    from daecore.retrieval.build.global_build import resolve_rebuild_source
    from daecore.retrieval.build.served_evidence import served_workspaces
    from daecore.retrieval.workspace_withdrawal import leftover_labels
    from daecore.storage.index import connections
    from daecore.workspace.availability import left_out_now
    from daecore.workspace.registry import load_registry
    from daecore.workspace.scope import selector_argument

    registry = load_registry()
    enabled = registry.enabled_workspaces()
    path, broken = resolve_rebuild_source(config.index_path)
    if not (copies or envconf.get('DAECORE_ALLOW_EMPTY_REBUILD') or broken) and file_probe.path_exists(path):
        with closing(connections.open_db_readonly(path, allow_wal=True, metadata_only=True)) as serving:
            held = served_workspaces(serving)
        unread = {entry.workspace_id: 'disabled' for entry in registry.workspaces
                  if entry.disabled and entry.workspace_id in held}
        unread |= left_out_now([entry for entry in enabled if entry.workspace_id in held])
        listed = {entry.workspace_id for entry in registry.workspaces}
        unread |= dict.fromkeys(held - listed, LEFT_OUT)
        if unread:
            return describe_unread(registry, unread, leftover_labels(registry, held - listed, config=config))
    if registry.workspaces and not enabled:
        one = selector_argument(registry.workspaces[0], registry) if len(registry.workspaces) == 1 else None
        return 'every workspace is disabled', (f'run `daecore enable {one}`' if one else
                                               'run `daecore enable <workspace>` for at least one of them')
    return None


def unread_refusal(unread: Mapping[str, str], labels: Mapping[str, str] | None = None) -> str:
    """Why a build that starts empty cannot go on without the workspaces in ``unread``, and what helps."""
    from daecore.workspace.registry import load_registry

    problem, fix = describe_unread(load_registry(), unread, labels)
    return f'{problem}; {fix}, then try again' if fix else problem


def describe_unread(registry, unread: Mapping[str, str], labels: Mapping[str, str] | None = None) -> tuple[str, str]:
    """Why a build that starts empty cannot read each workspace in ``unread``, and what the person can do about it.

    ``unread`` gives each workspace's ID with the reason found: one of ``left_out``'s, or the build's own. ``labels``
    names those the registry no longer does; one without a label goes by its ID.
    """
    from daecore.workspace.scope import command_argument, display_label

    problems, folders, replaced, disabled, removing, leftovers = [], [], [], [], [], []
    for key, why in sorted(unread.items()):
        entry = registry.get(key)
        name = (labels or {}).get(key, key) if entry is None else display_label(entry, registry)
        if entry is None:
            problems.append(f'{name} is not registered')
            leftovers.append(name)
        elif entry.disabled:
            problems.append(f'{name} is disabled')
            disabled.append(name)
        elif entry.availability == 'removing':
            problems.append(f'{name} is still being removed')
            removing.append(name)
        elif why == LEFT_OUT:
            problems.append(f'{name} is not part of this build')
        elif why == 'replaced':
            problems.append(f'the folder of {name} was replaced by another one ({entry.root_path})')
            replaced.append(entry.root_path)
        else:
            state = {'missing': 'is missing', 'moved': 'has moved'}.get(why, 'cannot be read')
            problems.append(f'the folder of {name} {state} ({entry.root_path})')
            folders.append(name)

    def command(names: list[str], several: str = '<workspace>') -> str:
        return command_argument(names[0]) if len(names) == 1 else several

    fixes = []
    if folders:
        fixes.append(f'reconnect {"the" if len(folders) == 1 else "each"} folder, or run `daecore add <new folder>` '
                     f'if it moved or `daecore remove {command(folders)}` if it is gone')
    if replaced:
        fixes.append(f'run `daecore add {command(replaced, "<folder>")}` to use the folder that is there now')
    if disabled:
        fixes.append(f'run `daecore enable {command(disabled)}`, or `daecore remove {command(disabled)}` '
                     'if you no longer need it')
    if removing:
        fixes.append(f'run `daecore remove {command(removing)}` to finish removing it')
    if leftovers:
        fixes.append(f'run `daecore remove {command(leftovers)}` to clear what is left of it')
    return f'a full rebuild reads every file again, but {"; ".join(problems)}', '; '.join(fixes)
