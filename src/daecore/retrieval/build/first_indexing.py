"""Read the rest of an added workspace whose first files are already searchable."""
from __future__ import annotations

import sys
from datetime import datetime

from daecore.retrieval import due_files, embedders
from daecore.retrieval.build import vectors
from daecore.retrieval.build.candidate_start import LedgerStart
from daecore.retrieval.build.counted_embedding import CountedEmbedding
from daecore.retrieval.build.workspace_progress import WorkspaceProgress
from daecore.retrieval.build.workspaces import (
    Approval,
    ApprovalStale,
    CandidateWorkspace,
    check_approval,
)
from daecore.retrieval.due_files import Reading
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.storage.index import file_ledger


@runtime_survey_storage()
def finish_initial_indexing(conn, workspace: CandidateWorkspace, approval: Approval, *, now: datetime,
                            validate, embed, result: dict, start: LedgerStart,
                            progress: WorkspaceProgress | None) -> None:
    """Read the files the approval still queues, under the lease the first publication took.

    Each file commits to the index that readers already use, and a stop between two files keeps the sweep the
    first publication asked for. ``progress`` counted the first files, unless an earlier run read them.
    """
    from daecore.retrieval import file_ingest, ingest_governor
    from daecore.retrieval.build import cancellation, results

    key = workspace.workspace_id
    validate()
    check_approval(workspace, approval)
    governor = ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE)
    counted = CountedEmbedding(embed, lender=None, governor=governor)
    # Recheck the bundle claimed by this build without competing for the
    # cache lock just as the first reader is trying to load its model.
    leased_model = (start.contract.embedder_model, start.bundle)
    watch = progress or WorkspaceProgress(workspace.entry.display_name, None, None, workspace.root, stream=sys.stderr,
                                          report=False)
    with cancellation.defer_first_sigint() as cancelled, watch:
        def checkpoint():
            if cancelled():
                raise vectors.BuildCancelled('indexing cancelled at a file boundary')

        reading = Reading(workspace.config, counted, now, checkpoint=checkpoint, watch=watch,
                          can_prepare=governor.can_prepare_next)
        with file_ingest.FileRun(key, before_publish=_approved_file_check(workspace, approval, validate),
                                 leased_model=leased_model) as run:
            due_files.drain(conn, approval.rules_for(workspace), workspace.ignore_rules(), reading, run=run)
        watch.unfinished = file_ledger.initial_indexing(conn, (key,))
    result.update(results.chunk_counts(conn))
    result['embedded'] += counted.count
    if 'metrics' in result:
        result['metrics']['vectors_embedded'] += counted.count
    validate()
    check_approval(workspace, approval)
    if watch.unfinished:
        result['publication_incomplete'] = 'some approved files are still waiting to be indexed'
        return
    if counted.count:
        _record_throughput(conn, workspace, result, counted)
    result['outcomes'][key] = 'approved'
    result['workspaces'] = 1


def _approved_file_check(workspace: CandidateWorkspace, approval: Approval, validate):
    """Return the check each file passes just before it is published: the approval must still cover it."""
    key = workspace.workspace_id
    expected = {path: digest for path, _, digest in approval.ignore_files}

    def before_publish(row):
        if row is None or row.source_path not in approval.files:
            raise ApprovalStale(f'file outside the approved list for {key}')
        validate()
        if row.lane == 'declared':
            return  # An explicit declaration bypasses discovery's ignore rules.
        # Re-evaluate this path after embedding. Removing a nested .gitignore
        # can remove an inclusion without leaving a digest to compare.
        path = row.source_path
        rules = workspace.ignore_rules()
        if (rules.excluded_ancestor(path) is not None or rules.excludes(path, is_dir=False)
                or any(name not in expected or expected[name] != digest for name, _, digest in rules.ignore_files())):
            raise ApprovalStale(f'the approval of {key} no longer describes it: an ignore file changed')

    return before_publish


def _record_throughput(conn, workspace: CandidateWorkspace, result: dict, counted: CountedEmbedding) -> None:
    """Add these files to the history the next build estimates from. The sealed candidate measured only the first."""
    from daecore.retrieval.build import residency

    perf = result.setdefault('ingest_perf_last', {'embed_ms': None, 'embed_n': 0})
    elapsed = (perf['embed_ms'] or 0) * perf['embed_n'] + counted.seconds * 1000
    perf['embed_n'] += counted.count
    perf['embed_ms'] = elapsed / perf['embed_n']
    residency.record_ingest_perf(conn, residency._ingest_perf_sig(workspace.config.embedder_model), **perf)
    if conn.in_transaction:
        conn.commit()


__all__ = ['finish_initial_indexing']
