"""A private candidate built on the file ledger, one file at a time.

The candidate starts as a copy of the served generation when that generation was cut and embedded under this
build's contracts, and empty otherwise, or when the build is cold. Each workspace the build brings up to date is
compared with its files by the sweep and read by the ingestion step, file by file; in a copy, every other workspace
keeps what the copy holds. The candidate is then sealed with the build's receipt. Nothing here publishes: the
routes that switch to this candidate arrive with the cutover.
"""
from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from daecore import envconf, file_probe
from daecore.chunk_identity import canonical_json
from daecore.config import Config
from daecore.eligibility import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import embedders, freshness, sweep
from daecore.retrieval.build import candidate, identity, pipeline, precommit, state, vectors
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.metrics import BuildMetrics
from daecore.retrieval.corpus_date import GitState
from daecore.storage.index import chunk_projection, file_ledger, generations, metadata, search_atoms
from daecore.storage.index.document_reads import retained_document_texts


class LossNotProven(ValueError):
    """A candidate that started empty would drop content the generation before it serves, without proof that it is
    gone. ``DAECORE_ALLOW_EMPTY_REBUILD=1`` lets the build drop it."""


class ProofIncomplete(ValueError):
    """Documents cannot prove a reference absent: a file the proof needs has no current read, or a name that could
    hold one could not be listed or examined."""


class CannotContinue(ValueError):
    """A stopped candidate this build may not continue, though it is sound: the caller sets it aside and starts a
    new candidate."""


@dataclass(frozen=True)
class CandidateWorkspace:
    """A workspace a ledger build brings up to date: its registry entry, its resolved configuration (None while
    its folder is unavailable) and its policy."""

    entry: object
    config: Config | None
    policy: object

    @property
    def workspace_id(self) -> str:
        return str(self.entry.workspace_id)

    @property
    def root(self) -> Path:
        return Path(self.entry.root_path)

    def ignore_rules(self) -> WorkspaceIgnore:
        return WorkspaceIgnore(self.root, self.policy.ignore_patterns)

    def survey(self):
        return survey_workspace(self.root, declarations=self.policy.sources,
                                discovers=not self.policy.sources or self.policy.cascade,
                                ignore_rules=self.ignore_rules())


class ApprovalStale(ValueError):
    """A setup or ``add`` approval no longer describes the workspace: its rules, its ignore files or what its
    declarations select changed since. Nothing was read; the approval is asked for again."""


@dataclass(frozen=True)
class Approval:
    """What a setup or ``add`` approval binds for one workspace: the rules it was made under and the files it listed.

    ``policy_sha256`` and ``ignore_files`` are the composed rules and the ignore files the listing read. ``files``
    gives each listed file's lane, the declaration that owns it (None for discovery), the path its owner reached it
    by, and every declaration that selects it, owner first; ``declared_matches`` how many files each declaration
    selected. File contents are not bound: a file edited after the approval is read as it is.
    """

    policy_sha256: str
    ignore_files: tuple[tuple[str, bool, str | None], ...]
    files: dict[str, tuple[str, str | None, str | None, tuple[str, ...]]]
    declared_matches: dict[str, int]

    @classmethod
    def listed(cls, policy, survey) -> Approval:
        """The approval of what ``survey``, a look under ``policy``, lists."""
        return cls(policy.policy_hash, tuple(sorted(tuple(item) for item in survey.ignore_files)),
                   {key: (seen.lane, seen.source_name, seen.spelling, survey.selectors.get(key, ()))
                    for key, seen in survey.files.items()},
                   dict(survey.declared_matches))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(asdict(self)).encode('utf-8')).hexdigest()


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


def check_approval(workspace: CandidateWorkspace, approval: Approval):
    """Look at the workspace again, reading no file, and raise ``ApprovalStale`` unless the approval still describes
    it; return the look."""
    survey = workspace.survey()
    faults = []
    if '.' in survey.unlisted:
        faults.append('its folder cannot be listed')
    if approval.policy_sha256 != workspace.policy.policy_hash:
        faults.append('its rules changed')
    if tuple(sorted(tuple(item) for item in survey.ignore_files)) != approval.ignore_files:
        faults.append('an ignore file changed')
    # A file another declaration now owns is built under its owner now, as any build would build it.
    faults += [f'declaration {name!r} selects no file now' for name, count in approval.declared_matches.items()
               if count and not survey.declared_matches.get(name) and name not in survey.unlisted_declarations]
    if faults:
        more = f' (and {len(faults) - 5} more)' if len(faults) > 5 else ''
        raise ApprovalStale(f'the approval of {workspace.workspace_id} no longer describes it: '
                            f'{"; ".join(faults[:5])}{more}')
    return survey


def ledger_basis(serving_path: Path | None, contract: BuildSemanticContract,
                 workspaces: tuple[CandidateWorkspace, ...], *, start: str,
                 revision: precommit.ConfigRevision,
                 approvals: Mapping[str, Approval] | None = None, restore: str | None = None) -> dict:
    """What a ledger build starts from, all known before it walks a folder: the generation before it, how it
    starts (``copy``, ``fresh`` or ``cold``), the contract it builds under, each workspace it brings up to date
    with the policy it applies, the approval each approved workspace is published by, and the restore it builds
    for, if any. A candidate started from another basis cannot be continued."""
    return {
        'approved': {workspace_id: approval.sha256 for workspace_id, approval in sorted((approvals or {}).items())},
        'contract': contract.sha256,
        'config_revision': asdict(revision),
        'resolved_config_sha256': contract.resolved_config_sha256,
        'predecessor': None if serving_path is None else Path(serving_path).name,
        'restore': restore,
        'start': start,
        'workspaces': sorted([workspace.workspace_id, workspace.policy.policy_hash] for workspace in workspaces),
    }


@dataclass(frozen=True)
class LedgerStart:
    """How a ledger build starts, all known before it walks a folder: the contract it builds under with its passage
    geometry and model bundle, whether it copies the served generation (``copy``) or starts empty (``fresh``, when it
    cannot copy for ``reason``, or ``cold``), and the basis a candidate it leaves is continued only from."""

    contract: BuildSemanticContract
    geometry: object
    bundle: object
    start: str
    reason: str | None
    basis: dict

    @property
    def basis_sha256(self) -> str:
        return state.ledger_basis_sha256(self.basis)


def ledger_start(root_config: Config, *, workspaces: tuple[CandidateWorkspace, ...], serving_path: Path | None,
                 reuse_inference_artifacts: bool = True, target_encryption_key: bytes | None = None,
                 approvals: Mapping[str, Approval] | None = None, restore: str | None = None) -> LedgerStart:
    """How ``build_ledger_candidate`` would start now with these arguments: what a candidate an earlier build left is
    assessed against before it is continued."""
    with ExitStack() as stack:
        serving, _reusable = pipeline._open_serving(serving_path, reuse_inference_artifacts=reuse_inference_artifacts,
                                                    connections=stack)
        return _start(root_config, workspaces, serving, serving_path,
                      reuse_inference_artifacts=reuse_inference_artifacts,
                      target_encryption_key=target_encryption_key, approvals=approvals, restore=restore)


def _start(root_config: Config, workspaces: tuple[CandidateWorkspace, ...], serving, serving_path: Path | None, *,
           reuse_inference_artifacts: bool, target_encryption_key: bytes | None,
           approvals: Mapping[str, Approval] | None, restore: str | None) -> LedgerStart:
    bundle = identity.stage_embedder_bundle(root_config.embedder_model)
    geometry = identity.passage_geometry_for_config(root_config, embedder_bundle_path=bundle)
    contract = identity.semantic_contract_for_workspaces(
        root_config, (workspace.config for workspace in workspaces if workspace.config is not None),
        geometry=geometry, embedder_bundle_path=bundle)
    reason = (_copy_refusal(serving, serving_path, contract, geometry, target_encryption_key)
              if reuse_inference_artifacts else None)
    start = 'cold' if not reuse_inference_artifacts else 'copy' if reason is None else 'fresh'
    revision = precommit.ConfigRevision.from_ledger_workspaces(root_config, workspaces)
    return LedgerStart(contract, geometry, bundle, start, reason,
                       ledger_basis(serving_path, contract, workspaces, start=start, revision=revision,
                                    approvals=approvals, restore=restore))


def build_ledger_candidate(root_config: Config, *, workspaces: tuple[CandidateWorkspace, ...], candidate_path: Path,
                           serving_path: Path | None, embed: Callable[[list[dict]], dict[str, bytes]], embedder,
                           target_encryption_key: bytes | None, now: datetime,
                           reuse_inference_artifacts: bool = True, adopted: bool = False,
                           approvals: Mapping[str, Approval] | None = None, restore: str | None = None,
                           documents_sealed: Callable[[object], None] | None = None,
                           yield_to_manual_priority: bool = False) -> dict:
    """Build a private candidate that brings ``workspaces`` up to their files, then seal it unpublished.

    The candidate starts as a copy of the served generation when that generation was cut and embedded under this
    build's contracts, and every workspace outside ``workspaces`` keeps what the copy holds. Otherwise, and always
    when ``reuse_inference_artifacts`` is false (a cold build), it starts empty and holds only ``workspaces``, each
    read in full. An empty candidate has no rows of its own to keep, so it refuses with ``LossNotProven`` to drop what
    the generation before it serves without proof that it is gone: a workspace whose folder is unavailable or cannot
    be listed, before any file is read, and after reading, a file it could not read or examine and a loss a sweep's
    guard would hold. ``DAECORE_ALLOW_EMPTY_REBUILD=1`` drops them, and the result's ``dropped`` names them. The
    result's ``start`` says how the candidate started, with ``start_reason`` naming why a warm build could not copy.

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

    ``documents_sealed`` is the proof of ``restore``, the restore the build is for: it is called with the candidate,
    every file read and nothing written to it after, before memories are projected, so the memories it converges
    are the ones projected. It reads the documents through ``sealed_document_texts`` and writes nothing to the
    candidate; a change to them after it leaves the candidate unsealed. The restore is part of the basis, so only
    the same restore continues a candidate it left. ``ledger_start`` says how a build with these arguments starts.
    """
    if adopted != file_probe.path_exists(candidate_path):
        raise ValueError('a ledger candidate continues only one that exists, and starts new only where none does')
    if adopted and not reuse_inference_artifacts:
        raise ValueError('a cold build starts new')
    if (restore is None) != (documents_sealed is None):
        raise ValueError('a restore build names its restore and gives its proof together')
    requested = generations.manual_build_priority_requested_by_other if yield_to_manual_priority else None

    def checkpoint():
        if requested is not None and requested():
            raise vectors.BuildCancelled('automatic build yielded to manual priority at a candidate checkpoint')

    with ExitStack() as stack:
        git_state = stack.enter_context(closing(GitState()))
        serving, reusable = pipeline._open_serving(serving_path, reuse_inference_artifacts=reuse_inference_artifacts,
                                                   connections=stack)
        approvals = dict(approvals or {})
        begun = _start(root_config, workspaces, serving, serving_path,
                       reuse_inference_artifacts=reuse_inference_artifacts,
                       target_encryption_key=target_encryption_key, approvals=approvals, restore=restore)
        contract, geometry, start, reason = begun.contract, begun.geometry, begun.start, begun.reason
        basis = begun.basis
        # A warm build reuses the predecessor's vector for a text it holds, when that vector is the one this build's
        # model would give; a cold build embeds every text.
        lends = reusable and pipeline._serving_vectors_compatible(serving, contract, for_reuse=True)
        embedded = _Counted(embed, lender=serving if lends else None)
        looked = {workspace.workspace_id: check_approval(workspace, approvals[workspace.workspace_id])
                  for workspace in workspaces if workspace.workspace_id in approvals}
        # An existing candidate is never copied over: a continued one opens as it stands.
        conn, _seeded = pipeline._open_candidate(candidate_path, serving, serving_path, may_seed=start == 'copy',
                                                 target_encryption_key=target_encryption_key, connections=stack)
        if adopted:
            record = _continued(conn, basis, serving)
            watermark = metadata.IndexWatermark(record.watermark_epoch, record.watermark_micro)
        else:
            watermark = _begun(conn, contract, basis, start=start, serving=serving)
        allow_loss = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
        # The policy passes list folders and read no file, so a refusal comes before any file is read.
        # An approved workspace takes its policy from its approval when it settles.
        outcomes = {}
        for workspace in workspaces:
            checkpoint()
            outcomes[workspace.workspace_id] = ('ready' if workspace.workspace_id in looked
                                                else _policy_pass(conn, workspace, now=now))
        if adopted:
            _require_unchanged_since_it_began(conn, workspaces, outcomes, record.copied)
        dropped = [] if start == 'copy' else sorted(
            [f'{workspace_id} ({outcome})' for workspace_id, outcome in outcomes.items() if outcome != 'ready']
            + [f'{workspace_id} (not in this build)' for workspace_id in _served_workspaces(serving) - set(outcomes)])
        if dropped and not allow_loss:
            raise LossNotProven(f'an empty candidate must read every workspace it serves: {", ".join(dropped)}')
        # A file the candidate holds no history for, as in an empty candidate, inherits the predecessor's, as a full
        # build's files do.
        looks = {workspace.workspace_id: _settle_approved(conn, workspace, approvals[workspace.workspace_id],
                                                          looked[workspace.workspace_id], embed=embedded, now=now,
                                                          history=serving, checkpoint=checkpoint)
                 if workspace.workspace_id in looked else
                 _settle(conn, workspace, embed=embedded, now=now, history=serving, checkpoint=checkpoint)
                 for workspace in workspaces if outcomes[workspace.workspace_id] == 'ready'}
        checkpoint()
        outcomes.update({workspace_id: 'approved' if workspace_id in looked else 'settled' for workspace_id in looks})
        if start != 'copy':
            lost = _unproven_losses(conn, serving, workspaces, looks)
            if lost and not allow_loss:
                more = f' (and {len(lost) - 5} more)' if len(lost) > 5 else ''
                raise LossNotProven(f'an empty candidate would drop what it could not see: {"; ".join(lost[:5])}{more}')
            dropped += lost
        _verify_ledger(conn, state.read_ledger_build_record(conn).copied if start == 'copy' else None, workspaces,
                       outcomes, looks)
        # The rows and the file ledger are sealed together, so a resumed build checks both before it writes.
        completed_at = _utc_text()
        state.complete_stage(conn, stage='rows', item_ids=state.corpus_membership(conn), completed_at=completed_at,
                             ordered_unique=True)
        state.complete_stage(conn, stage='ledger', item_ids=file_ledger.membership(conn), completed_at=completed_at,
                             ordered_unique=True)
        # Publication asks for the operator's leave again before it drops what this run dropped.
        state.record_ledger_dropped(conn, dropped)
        conn.commit()
        # The copy can hold a passage without a vector, as an older update could leave one: it is embedded here as
        # in a full build, and the stage then requires one vector per passage.
        checkpoint()
        repaired = vectors.embed_missing_vectors(conn, embedder, batch_size=embedders.EMBED_BATCH_SIZE,
                                                cancel_requested=requested)
        proved = None
        if documents_sealed is not None:
            proved = state.corpus_payload_sha256(conn)
            documents_sealed(conn)
        run = pipeline._CandidateRun(
            root_config=root_config,
            # Only a workspace brought up to date changes the source metadata the copy holds for it.
            workspaces=tuple(pipeline.PreparedWorkspace(workspace.entry, workspace.config) for workspace in workspaces
                             if outcomes[workspace.workspace_id] in ('settled', 'approved')),
            contract=contract, geometry=geometry, metrics=BuildMetrics(vectors_reused_serving=embedded.lent),
            git_state=git_state, conn=conn,
            serving=serving, watermark=watermark, reuse_inference_artifacts=reuse_inference_artifacts,
            yield_to_manual_priority=yield_to_manual_priority,
        )
        checkpoint()
        memory = pipeline._project_candidate_memories(run, embedder)
        checkpoint()
        result = pipeline._Embedded(embedder, embedded.count + repaired.embedded, embedded.seconds)
        if proved is not None and state.corpus_payload_sha256(conn) != proved:
            raise state.BuildStateIntegrityError("the candidate's documents changed after its proof read them")
        # A copy keeps the parser rules stamp the files it did not read still carry; an empty candidate read them all.
        pipeline._seal_candidate(run, finalize=True, memory=memory, embedded=result, decision=None,
                                 parser_rules=start != 'copy')
        return {**pipeline._candidate_result(run, memory=memory, embedded=result), 'outcomes': outcomes,
                'start': start, 'start_reason': reason, 'dropped': dropped,
                'build_id': state.read_finalized_build_receipt(conn).build_id}


def _begun(conn, contract: BuildSemanticContract, basis: dict, *, start: str, serving) -> metadata.IndexWatermark:
    """Set up a new candidate's state and return the instant it takes before reading any file."""
    # Taken before any file is read, so an edit made while the build runs is newer than the candidate.
    watermark = metadata.IndexWatermark.now()
    chunk_projection.init_schema(conn, embed_dim=contract.embedder_dim)
    if start != 'copy':
        # The ingestion step writes only into an index cut and embedded under its contracts. The parser rules are
        # stamped by the seal, once every file has been read under them.
        for key, value in contract.serving_meta().items():
            if key != 'parser_contract_version':
                metadata.set_meta(conn, key, value)
    # The record keeps what the copy holds before the build writes to it: the served generation may change
    # meanwhile.
    state.initialize_ledger_build_state(
        conn, contract=contract, basis=basis, build_id=uuid4().hex, started_at=_utc_text(),
        watermark_epoch=watermark.epoch, watermark_micro=watermark.micro,
        copied=_copied(conn) if start == 'copy' else {}, fork=served_state(serving))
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
    if now['ledger'] != state.read_ledger_handoff(conn).fork['ledger']:
        raise CannotContinue('the served index took in changes to files while the build was stopped')
    candidate.verify_completed_stages(conn)
    state.reopen_stages(conn)
    # While it was stopped, the generation before it could change: its publication owes each workspace a sweep.
    # The continued run projects the memories saved meanwhile itself.
    state.record_ledger_resumed(conn, now)
    conn.commit()
    return record


def _require_unchanged_since_it_began(conn, workspaces: tuple[CandidateWorkspace, ...], outcomes: dict[str, str],
                                      copied: dict[str, tuple[str, str | None]]) -> None:
    """Refuse to continue when a workspace this run will not bring up to date no longer holds what the candidate held
    when its build began: the stopped run changed it, and nothing now proves those changes or takes them back."""
    by_id = {workspace.workspace_id: workspace for workspace in workspaces}
    changed = sorted(workspace_id for workspace_id, outcome in outcomes.items() if outcome != 'ready' and _kept_faults(
        conn, copied.get(workspace_id, (_NO_ROWS, None)), workspace_id,
        by_id[workspace_id].policy.policy_hash if outcome == 'policy deferred' else None))
    if changed:
        raise CannotContinue(f'the stopped build changed workspaces it can no longer bring up to date: '
                             f'{", ".join(changed)}')


class _Counted:
    """The build's ``embed``: a passage whose exact text ``lender``, the generation before the build, holds takes
    that text's vector, and the rest go to ``embed``. Only what ``embed`` is given counts as embedded, with the
    time it takes."""

    def __init__(self, embed: Callable[[list[dict]], dict[str, bytes]], *, lender):
        self.embed, self.lender = embed, lender
        self.count, self.seconds, self.lent = 0, 0.0, 0

    def __call__(self, chunks: list[dict]) -> dict[str, bytes]:
        held = {} if self.lender is None or not chunks else search_atoms.vectors_for_texts(
            self.lender, (chunk['content'] for chunk in chunks), lending=True)
        vectors = {chunk_projection.resolve_chunk_id(chunk, workspace_id=str(chunk['workspace_id'])):
                   held[chunk['content']] for chunk in chunks if chunk['content'] in held}
        rest = [chunk for chunk in chunks if chunk['content'] not in held]
        self.lent += len(chunks) - len(rest)
        if rest:
            started = time.perf_counter()
            vectors.update(self.embed(rest))
            self.seconds += time.perf_counter() - started
            self.count += len(rest)
        return vectors


def _copy_refusal(serving, serving_path: Path, contract: BuildSemanticContract, geometry,
                  encryption_key: bytes | None) -> str | None:
    """Why a copy of the served generation cannot start this candidate, or None when it can."""
    if serving is None:
        return 'there is no served generation to copy'
    if not pipeline._serving_can_seed(serving, serving_path, encryption_key):
        return 'the served generation has another layout or key'
    if not pipeline._serving_vectors_compatible(serving, contract):
        return 'the served generation holds vectors from another embedding contract'
    mismatched = sorted(key for key, value in freshness.build_contract_meta_values(geometry).items()
                        if metadata.get_meta(serving, key) != value)
    if mismatched:
        return f'the served generation was cut under other passage or document rules: {", ".join(mismatched)}'
    return None


def _available(workspace: CandidateWorkspace) -> bool:
    if workspace.config is None:
        return False
    try:
        return file_probe.path_is_dir(workspace.root)
    except OSError:
        return False


@dataclass(frozen=True)
class _Look:
    """The last look a settled workspace's build wrote, what its rows are checked against before the seal, or None
    when a look met rules its policy was not applied with before any was written; and whether its files met such
    rules, so it owes its policy pass."""

    survey: object | None
    result: sweep.SweepResult | None
    policy_owed: bool


def _policy_pass(conn, workspace: CandidateWorkspace, *, now: datetime) -> str:
    """Bring one workspace's rows under its policy, reading no file, and say whether its files can be brought up
    to date (``ready``) or why its rows are carried as the candidate holds them: ``unavailable`` or
    ``policy deferred``."""
    if not _available(workspace):
        return 'unavailable'
    policy_sha256 = workspace.policy.policy_hash
    if sweep.needs_policy_pass(conn, workspace.workspace_id, policy_sha256):
        passed = sweep.apply_policy(conn, workspace.workspace_id, workspace.root, workspace.survey,
                                    policy_sha256=policy_sha256, sources=sweep.workspace_sources(workspace.policy),
                                    now=now)
        if not passed.applied:
            # Its files wait for a policy pass, and the ingestion step reads none of them before it.
            return 'policy deferred'
    return 'ready'


def _settle(conn, workspace: CandidateWorkspace, *, embed, now: datetime, history, checkpoint) -> _Look:
    """Bring one workspace's rows in the candidate up to its files and return its last look; ``history`` is the
    generation before the candidate, for a file the candidate holds no history of."""
    settled = sweep.settle_candidate(workspace.config, conn, workspace.workspace_id, workspace.root,
                                     survey_for=workspace.survey, sources=sweep.workspace_sources(workspace.policy),
                                     policy_sha256=workspace.policy.policy_hash,
                                     ignore_rules_for=workspace.ignore_rules, embed=embed, now=now, history=history,
                                     checkpoint=checkpoint)
    return _Look(settled.survey, settled.last, settled.policy_owed)


def _settle_approved(conn, workspace: CandidateWorkspace, approval: Approval, survey, *, embed, now: datetime,
                     history, checkpoint) -> _Look:
    """Bring an approved workspace's rows in the candidate to exactly the files its approval listed, from
    ``survey``, the look that checked the approval, and return the look its rows are checked against."""
    workspace_id = workspace.workspace_id
    result = sweep.settle_approved(workspace.config, conn, workspace_id, workspace.root, survey, approval.files,
                                   sources=sweep.workspace_sources(workspace.policy),
                                   policy_sha256=approval.policy_sha256, ignore_rules=workspace.ignore_rules(),
                                   embed=embed, now=now, history=history, checkpoint=checkpoint)
    if result is None:
        raise ApprovalStale(f'the approval of {workspace_id} cannot be applied: part of the workspace could not be '
                            f'listed, or a loss could not be proven')
    return _Look(replace(survey, files={key: seen for key, seen in survey.files.items() if key in approval.files}),
                 result, False)


def _verify_ledger(conn, copied: dict[str, tuple[str, str | None]] | None, workspaces: tuple[CandidateWorkspace, ...],
                   outcomes: dict[str, str], looks: dict[str, _Look]) -> None:
    """Check the candidate's file ledger against what the build saw, before the seal binds it.

    A workspace brought up to date holds a row for every file its last look selected, under the owner that look
    chose, and no row the look does not account for. A workspace the build kept as the copy held it holds the
    rows and record ``copied`` says the copy held before the build wrote to it. In every workspace, each file's
    passages are as many as its row records.
    """
    by_id = {workspace.workspace_id: workspace for workspace in workspaces}
    faults = [fault for workspace_id, look in looks.items() for fault in _settled_faults(conn, by_id[workspace_id], look)]
    # Only a copy keeps workspaces as it held them; an empty candidate holds only what it read.
    kept = set() if copied is None else (set(copied) | set(outcomes)) - set(looks)
    for workspace_id in sorted(kept):
        owed = by_id[workspace_id].policy.policy_hash if outcomes.get(workspace_id) == 'policy deferred' else None
        faults += _kept_faults(conn, copied.get(workspace_id, (_NO_ROWS, None)), workspace_id, owed)
    faults += _passage_faults(conn)
    if faults:
        more = f' (and {len(faults) - 5} more)' if len(faults) > 5 else ''
        raise state.BuildStateIntegrityError(
            f'candidate file ledger disagrees with what the build saw: {"; ".join(faults[:5])}{more}')


def _settled_faults(conn, workspace: CandidateWorkspace, look: _Look) -> list[str]:
    workspace_id, survey = workspace.workspace_id, look.survey
    faults = []
    record = file_ledger.read_workspace(conn, workspace_id)
    # Rules the policy was not applied with, met while the files were read, leave the policy pass owed and the rows as
    # the last look written left them; with none written, as the policy pass or the copy left them.
    owed = workspace.policy.policy_hash if look.policy_owed else None
    if record is None or record.policy_sha256 != workspace.policy.policy_hash or record.policy_owed != owed:
        faults.append(f'{workspace_id} does not record the policy the build applied')
    if survey is None:
        return faults
    rows = file_ledger.read_files(conn, workspace_id)
    for key, seen in survey.files.items():
        row = rows.get(key)
        if row is None:
            faults.append(f'{workspace_id}: {key} is selected but has no row')
            continue
        held = (row.lane, row.source_name, row.selected_as)
        # An owner that rests on an earlier declaration the look could not list stays as it was.
        chosen = held if survey.provisional(seen) else (seen.lane, seen.source_name, seen.spelling)
        if held != chosen:
            faults.append(f'{workspace_id}: {key} is owned by {held[1] or held[0]}, not {chosen[1] or chosen[0]}')
    for key, row in rows.items():
        # A row the look did not select stays while a loss is owed for it, or where the look could not see.
        if key not in survey.files and row.pending not in file_ledger.LOSS_PENDING and key not in look.result.unexamined \
                and not sweep.within(key, survey.unlisted):
            faults.append(f'{workspace_id}: {key} has a row but is neither selected nor owed a loss')
    return faults


_NO_ROWS = hashlib.sha256().hexdigest()


def _copied(conn) -> dict[str, tuple[str, str | None]]:
    """What a copy holds of each workspace's file ledger before the build writes to it: a digest of its file rows,
    and its record as JSON."""
    return {workspace_id: (_rows_digest(conn, workspace_id), _record_json(conn, workspace_id))
            for workspace_id in _workspace_ids(conn)}


def _record_json(conn, workspace_id: str) -> str | None:
    record = file_ledger.read_workspace(conn, workspace_id)
    return None if record is None else canonical_json(asdict(record))


def _rows_digest(conn, workspace_id: str) -> str:
    digest = hashlib.sha256()
    for item in file_ledger.membership(conn, workspace_id):
        if item.startswith('file:'):
            digest.update(item.encode('utf-8') + b'\n')
    return digest.hexdigest()


def _kept_faults(conn, copied: tuple[str, str | None], workspace_id: str, owed: str | None) -> list[str]:
    faults = []
    rows_sha256, before = copied
    if _rows_digest(conn, workspace_id) != rows_sha256:
        faults.append(f'{workspace_id} was kept as the copy held it, but its rows changed')
    if owed is None:
        if _record_json(conn, workspace_id) != before:
            faults.append(f'{workspace_id} was kept as the copy held it, but its record changed')
        return faults
    after = file_ledger.read_workspace(conn, workspace_id)
    applied = None if before is None else json.loads(before)['policy_sha256']
    if after is None or after.policy_owed != owed or after.policy_sha256 != applied:
        faults.append(f'{workspace_id} does not record the policy it still owes')
    return faults


def _passage_faults(conn) -> list[str]:
    """Each file's passages against its row: as many as the row records, all built under the lane, and for a
    declared file the declaration, that the row records them built under. A discovered passage's source name
    differs between routes, so only its lane is compared."""
    stored: dict[tuple[str, str], tuple[int, set]] = {}
    for workspace_id, source_path, origin, source, count in conn.execute(
            'SELECT workspace_id, source_path, origin, source, COUNT(*) FROM chunks WHERE memory_id IS NULL '
            'GROUP BY workspace_id, source_path, origin, source'):
        total, built = stored.setdefault((str(workspace_id), str(source_path)), (0, set()))
        built.add((origin, str(source) if origin == 'declared' else None))
        stored[(str(workspace_id), str(source_path))] = (total + int(count), built)
    recorded = {(str(row[0]), str(row[1])): (int(row[2]), (row[3], row[4])) for row in conn.execute(
        'SELECT workspace_id, source_path, passage_count, stored_lane, stored_source_name FROM ledger_files '
        'WHERE passage_count > 0')}
    faults = []
    for key in sorted(stored.keys() | recorded.keys()):
        count, built = stored.get(key, (0, set()))
        records, owner = recorded.get(key, (0, None))
        if count != records:
            faults.append(f'{key[0]}: {key[1]} has {count} passages, its row records {records}')
        elif built != {owner}:
            faults.append(f'{key[0]}: {key[1]} has passages built under another owner than its row records')
    return faults


def _unproven_losses(conn, serving, workspaces: tuple[CandidateWorkspace, ...], looks: dict[str, _Look]) -> list[str]:
    """What an empty candidate would drop of the files the generation before it serves passages of, in the
    workspaces it read, without proof that they are gone, each as the workspace, the file and why. An approved
    workspace's look holds only its approved files, so it proves a file the approval did not list ineligible."""
    if serving is None:
        return []
    lost = []
    for workspace in workspaces:
        look = looks.get(workspace.workspace_id)
        if look is None:
            continue
        workspace_id = workspace.workspace_id
        held = {str(row[0]) for row in conn.execute(
            'SELECT DISTINCT source_path FROM chunks WHERE memory_id IS NULL AND workspace_id = ?', (workspace_id,))}
        # A file the build read and left out, such as one now empty, is proven to have no passages.
        held |= {key for key, row in file_ledger.read_files(conn, workspace_id).items() if row.verdict == 'left_out'}
        if look.survey is None:
            # No look under the rules the build applied was written, so nothing it does not hold is proven gone.
            served = _served(serving, workspace_id, tuple(source.name for source in workspace.policy.sources))
            lost += [f'{workspace_id}: {key} (not seen under the rules the build applied)'
                     for key in sorted(served) if key not in held]
            continue
        found = sweep.unproven_losses(serving, workspace_id, workspace.root, look.survey,
                                      _served(serving, workspace_id, look.survey.declarations), held)
        lost += [f'{workspace_id}: {key} ({why})' for key, why in sorted(found.items())]
    return lost


def _served(serving, workspace_id: str, declarations: tuple[str, ...]) -> dict[str, file_ledger.LedgerFile]:
    """The files a generation serves passages of in one workspace, each under a declaration that stored it, or
    discovered: its passages name the lane, in any layout, whether or not it holds a file ledger."""
    served: dict[str, file_ledger.LedgerFile] = {}
    for path, source in serving.execute('SELECT DISTINCT source_path, source FROM chunks WHERE memory_id IS NULL '
                                        'AND workspace_id = ? ORDER BY source_path, source', (workspace_id,)):
        declared = source in declarations
        if path not in served or (declared and served[path].lane == 'discovered'):
            served[str(path)] = file_ledger.LedgerFile(workspace_id, str(path), 'declared' if declared else 'discovered',
                                                       source if declared else None)
    return served


def _served_workspaces(serving) -> set[str]:
    """The workspaces a generation holds passages or file records of, in any layout: one can hold only files left
    out or waiting for a read, and the work it owes."""
    if serving is None:
        return set()
    served = {str(row[0]) for row in serving.execute('SELECT DISTINCT workspace_id FROM chunks WHERE memory_id IS NULL')}
    return served | _workspace_ids(serving) if _holds_ledger(serving) else served


def served_state(generation) -> dict:
    """The state of a generation a build starts from that its candidate relies on: its search revision, which
    every passage or memory written to it advances, and its file ledger: each file's owner, verdict and what it
    waits for, how many times it was marked, since a file marked again while it waits shows an event nothing else
    does, and each workspace's policy. A sweep that finds nothing changes neither."""
    if generation is None:
        return {'ledger': None, 'search_revision': None}
    return {'ledger': _ledger_sha256(generation) if _holds_ledger(generation) else None,
            'search_revision': metadata.get_meta(generation, 'search_revision')}


def _ledger_sha256(generation) -> str:
    digest = hashlib.sha256()
    for item in (*file_ledger.membership(generation), *file_ledger.mark_counts(generation)):
        digest.update(item.encode('utf-8') + b'\n')
    return digest.hexdigest()


def _holds_ledger(generation) -> bool:
    return generation.execute("SELECT count(*) FROM sqlite_master WHERE type = 'table' "
                              "AND name IN ('ledger_files', 'ledger_workspaces')").fetchone()[0] == 2


def _workspace_ids(conn) -> set[str]:
    return {str(row[0]) for row in conn.execute(
        'SELECT workspace_id FROM ledger_workspaces UNION SELECT workspace_id FROM ledger_files')}


def _utc_text() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


__all__ = ['Approval', 'ApprovalStale', 'CandidateWorkspace', 'CannotContinue', 'LedgerStart', 'LossNotProven',
           'ProofIncomplete', 'build_ledger_candidate', 'check_approval', 'ledger_basis', 'ledger_start',
           'sealed_document_texts', 'served_state']
