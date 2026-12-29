"""A private candidate built on the file ledger, one file at a time.

The candidate starts as a copy of the served generation when that generation was cut and embedded under this
build's contracts, and empty otherwise, or when the build is cold. Each workspace the build brings up to date is
compared with its files by the sweep and read by the ingestion step, file by file; in a copy, every other workspace
keeps what the copy holds. Publication uses the receipt sealed with the finished candidate.
"""
from __future__ import annotations

import sys
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime
from functools import partial
from pathlib import Path
from uuid import uuid4

from daecore import file_probe, term
from daecore.chunk_identity import canonical_json
from daecore.config import Config
from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import candidate, pipeline, state, vectors
from daecore.retrieval.build.candidate_files import CandidateFiles, utc_text
from daecore.retrieval.build.candidate_start import (
    CandidateRequest,
    CannotContinue,
    LedgerStart,
    start_against,
)
from daecore.retrieval.build.counted_embedding import CountedEmbedding
from daecore.retrieval.build.metrics import BuildMetrics
from daecore.retrieval.build.served_evidence import (
    holds_ledger,
    ledger_digests,
    same_ledger,
    served_state,
)
from daecore.retrieval.build.workspaces import check_approval
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.storage.index import chunk_projection, document_writers, lexical, metadata


@runtime_survey_storage()
def build_ledger_candidate(root_config: Config, request: CandidateRequest, *, candidate_path: Path,
                           embed: Callable[[list[dict]], dict[str, bytes]], embedder, now: datetime,
                           adopted: bool = False, documents_sealed: Callable[[object], None] | None = None,
                           yield_to_manual_priority: bool = False, residency_decision=None,
                           quarantined_files: int = 0) -> dict:
    """Build a private candidate that brings the request's workspaces up to their files, then seal it unpublished.

    The candidate starts as a copy of the served generation when that generation was cut and embedded under this
    build's contracts, and every workspace outside the request keeps what the copy holds. Otherwise, and always in
    a cold build, it starts empty and holds only the request's workspaces, each read in full. An empty candidate has
    no rows of its own to keep, so it refuses with ``LossNotProven`` to drop what the generation before it serves
    without proof that it is gone: a workspace whose folder is unavailable or cannot be listed, before any file is
    read, and after reading, a file it could not read or examine and a loss a sweep's guard would hold.
    ``DAECORE_ALLOW_EMPTY_REBUILD=1`` drops them, and the result's ``dropped`` names them. The result's ``start`` says
    how the candidate started, with ``start_reason`` naming why a warm build could not copy.

    A workspace whose policy changed is brought under the new policy first, and a workspace new to the index takes
    the files it could list. In a copy, one whose folder is unavailable, or whose new policy cannot be applied yet
    because part of it could not be listed, keeps what the copy holds, with that policy still owed; the result's
    ``outcomes`` says which. ``embed`` gives the vectors of passages a file read adds, after the ingestion step has
    reused any vector the candidate holds for the same text and a warm build any the predecessor holds for it under
    the same embedding contract; ``embedder`` projects memories.

    ``adopted`` continues a candidate an earlier build of the same basis left unsealed, which the caller has
    assessed with ``assess_ledger_candidate``: each file transaction it committed stands, its sealed stages are
    checked before anything is written and then reopened, and it keeps the instant it took before reading any
    file. A cold build always starts new.

    An automatic build opts into manual priority. It yields between committed files so a compatible warm build
    can continue those commits. The caller owns the generation lease through this call.

    A workspace in ``approvals`` ends as a setup or ``add`` build: it is brought to exactly the files its approval
    listed, under the rules it was made with, and owes a sweep for the rest. An approval that no longer describes
    its workspace raises ``ApprovalStale`` before anything is read or written.

    ``documents_sealed`` is the proof of the request's ``restore``: it is called with the candidate,
    every file read and nothing written to it after, before memories are projected, so the memories it converges
    are the ones projected. It reads the documents through ``sealed_document_texts`` and writes nothing to the
    candidate; a change to them after it leaves the candidate unsealed. The restore is part of the basis, so only
    the same restore continues a candidate it left. ``ledger_start`` says how a build of this request starts.
    """
    _check_start(request, candidate_path, adopted=adopted, proves_restore=documents_sealed is not None)
    from daecore.retrieval import ingest_governor
    from daecore.storage.index.generations import lease

    with ExitStack() as stack:
        requested, checkpoint = _stop_requests(stack, yield_to_manual_priority=yield_to_manual_priority)
        serving, reusable = pipeline.open_serving(
            request.serving_path, reuse_inference_artifacts=request.reuse_inference_artifacts, connections=stack)
        begun = start_against(root_config, request, serving)
        if request.scope is not None and begun.start != 'copy':
            raise CannotContinue(f'a scoped build requires a compatible serving generation: {begun.reason or begun.start}')
        # A warm build reuses the predecessor's vector for a text it holds, when that vector is the one this build's
        # model would give; a cold build embeds every text.
        compatible = partial(pipeline.serving_vectors_compatible, serving, begun.contract, for_reuse=True)
        lends = reusable and compatible()
        governor = ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE)
        embedded = CountedEmbedding(embed, lender=serving if lends else None, governor=governor)
        approved = {workspace.workspace_id: check_approval(workspace, request.approvals[workspace.workspace_id])
                    for workspace in request.workspaces if workspace.workspace_id in request.approvals}
        conn, record, watermark = _open_candidate(candidate_path, request, begun, serving, adopted=adopted, connections=stack)
        projections = stack.enter_context(ExitStack())
        window = None
        if _takes_memories_saved_meanwhile(request, serving) and (lends or compatible()):
            window = projections.enter_context(lease.projection_window(root_config.index_path))
        files = CandidateFiles(conn, serving, request, approved, copied=begun.start == 'copy', continues=record, now=now,
                               checkpoint=checkpoint)
        files.apply_policies()
        files.settle(embedded)
        checkpoint()
        files.account_for_losses()
        files.seal()
        # The copy can hold a passage without a vector, as an older update could leave one: it is embedded here as
        # in a full build, and the stage then requires one vector per passage.
        checkpoint()
        repaired = vectors.embed_missing_vectors(
            conn, embedder, batch_size=embedders.EMBED_BATCH_SIZE, cancel_requested=requested, governor=governor,
            verify_only=request.scope is not None)
        proved = None
        if documents_sealed is not None:
            proved = state.corpus_payload_sha256(conn)
            documents_sealed(conn)
        count = embedded.count + repaired.embedded
        run = pipeline.CandidateRun(
            root_config=root_config,
            workspace_count=sum(outcome in ('settled', 'approved') for outcome in files.outcomes.values()),
            contract=begun.contract, metrics=BuildMetrics(vectors_reused_serving=embedded.lent, vectors_embedded=count,
                                                          candidate_adopted=adopted, quarantined_files=quarantined_files),
            conn=conn, serving=serving, watermark=watermark,
            reuse_inference_artifacts=request.reuse_inference_artifacts,
        )
        result = run.finish(embedder=embedder, count=count, seconds=embedded.seconds,
                            scoped=request.scope is not None, checkpoint=checkpoint, corpus_proof=proved,
                            decision=residency_decision, reader_rules=begun.start != 'copy',
                            close_projections=projections.close, window=window)
        return {**result, 'outcomes': files.outcomes,
                'start': begun.start, 'start_reason': begun.reason, 'dropped': files.dropped,
                'build_id': state.read_finalized_build_receipt(conn).build_id}


def _check_start(request: CandidateRequest, candidate_path: Path, *, adopted: bool, proves_restore: bool) -> None:
    """Refuse a call that contradicts itself about continuing a candidate, or about the restore it is for."""
    if adopted != file_probe.path_exists(candidate_path):
        raise ValueError('a ledger candidate continues only one that exists, and starts new only where none does')
    if adopted and not request.reuse_inference_artifacts:
        raise ValueError('a cold build starts new')
    if (request.restore is not None) != proves_restore:
        raise ValueError('a restore build names its restore and gives its proof together')


def _stop_requests(stack: ExitStack, *, yield_to_manual_priority: bool):
    """Return whether this build was asked to stop, and the checkpoint that stops it at a durable boundary. An
    interrupt waits for that boundary until ``stack`` closes."""
    from daecore.retrieval.build import cancellation

    cancelled = stack.enter_context(cancellation.defer_first_sigint())
    requested = cancellation.build_cancellation(cancelled, yield_to_manual_priority=yield_to_manual_priority)

    def checkpoint():
        if requested():
            if cancelled():
                raise vectors.BuildCancelled('build cancelled at a durable file boundary')
            raise vectors.BuildCancelled('automatic build yielded to manual priority at a candidate checkpoint')

    return requested, checkpoint


def _open_candidate(path: Path, request: CandidateRequest, begun: LedgerStart, serving, *, adopted: bool,
                    connections: ExitStack):
    """Open the candidate to write to, with its state set up. Returns it with the build record of the stopped candidate
    it continues, None for a new one, and the instant its build took before reading any file."""
    # An existing candidate is never copied over: a continued one opens as it stands.
    conn, _seeded = pipeline.open_candidate(path, serving, request.serving_path, may_seed=begun.start == 'copy',
                                             target_encryption_key=request.target_encryption_key, connections=connections)
    if adopted:
        record = _continued(conn, begun.basis, serving)
        return conn, record, metadata.IndexWatermark(record.watermark_epoch, record.watermark_micro)

    from daecore.testing.crashpoints import crashpoint

    crashpoint('build-pre-manifest')
    return conn, None, _begun(conn, begun, serving)


def _takes_memories_saved_meanwhile(request: CandidateRequest, serving) -> bool:
    """Whether memories saved while the build runs can go into the candidate too: only when it replaces the whole
    served index, and not for an approval, a restore or a new key."""
    return (serving is not None and request.scope is None and request.restore is None and not request.approvals
            and request.target_encryption_key is None and holds_ledger(serving))


def _begun(conn, begun: LedgerStart, serving) -> metadata.IndexWatermark:
    """Set up a new candidate's state and return the instant it takes before reading any file."""
    # Taken before any file is read, so an edit made while the build runs is newer than the candidate.
    watermark = metadata.IndexWatermark.now()
    contract = begun.contract
    chunk_projection.init_schema(conn, embed_dim=contract.embedder_dim)
    contracts = contract.serving_meta()
    if begun.start == 'copy':
        contracts = freshness.first_passage_sizing(conn, contracts)
        if lexical.word_rule_fault(conn):
            term.step('info', 'Updating keyword search', detail='splitting the stored text into words again',
                      stream=sys.stderr)
            lexical.recut(conn)
            document_writers.recut_loose_words(conn)
            # Before the build record exists: a candidate that has one can be continued, and must hold these words.
            conn.commit()
    # The reader stamp advances at the seal after files have been read.
    for key, value in contracts.items():
        if key != 'reader_contract_version':
            metadata.set_meta(conn, key, value)
    # The record keeps what the copy holds before the build writes to it: the served generation may change
    # meanwhile.
    copied = ledger_digests(conn) if begun.start == 'copy' else None
    state.initialize_ledger_build_state(
        conn, contract=contract, basis=begun.basis, build_id=uuid4().hex, started_at=utc_text(),
        watermark_epoch=watermark.epoch, watermark_micro=watermark.micro,
        copied=copied or {}, fork=served_state(serving, copied=copied))
    return watermark


def _continued(conn, basis: dict, serving) -> state.LedgerBuildRecord:
    """Check a stopped candidate before anything is written to it, reopen its sealed stages, and return its build
    record."""
    if state.read_finalized_build_receipt(conn) is not None:
        raise ValueError('a sealed candidate is published, not continued')
    record = state.read_ledger_build_record(conn)
    if record.basis_json != canonical_json(basis):
        raise CannotContinue('the candidate was started from another basis')
    # A file the served generation took in while the build was stopped, even one whose size and time did not
    # change, is not something a look at the folders can find again: the build starts new instead.
    now = served_state(serving)
    fork = state.read_ledger_handoff(conn).fork
    if not same_ledger(fork, now, rechecked={workspace_id for workspace_id, _ in basis['workspaces']}):
        raise CannotContinue('the served index took in changes to files while the build was stopped')
    candidate.verify_completed_stages(conn)
    state.reopen_stages(conn)
    # While it was stopped, the generation before it could change: its publication owes each workspace a sweep.
    # The continued run projects the memories saved meanwhile itself.
    # Only memory is reprojected across the stop. Keep the original ledger evidence until publication knows
    # which workspaces this run actually settled.
    state.record_ledger_resumed(conn, {**fork, 'search_revision': now['search_revision']})
    conn.commit()
    return record


__all__ = ['build_ledger_candidate']
