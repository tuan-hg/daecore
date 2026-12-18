"""A private candidate built on the file ledger, one file at a time.

The candidate starts as a copy of the served generation when that generation was cut and embedded under this
build's contracts, and empty otherwise, or when the build is cold. Each workspace the build brings up to date is
compared with its files by the sweep and read by the ingestion step, file by file; in a copy, every other workspace
keeps what the copy holds. Publication uses the receipt sealed with the finished candidate.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from functools import cache, partial
from itertools import islice, zip_longest
from pathlib import Path
from uuid import uuid4

from daecore import envconf, file_probe, term
from daecore.chunk_identity import canonical_json, sha256_text
from daecore.config import Config
from daecore.digests import is_sha256
from daecore.eligibility import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore
from daecore.inference import passage_geometry
from daecore.retrieval import embedders, freshness, sweep
from daecore.retrieval.build import (
    candidate,
    identity,
    pipeline,
    precommit,
    state,
    vectors,
)
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.metrics import BuildMetrics
from daecore.retrieval.build.workspace_progress import WorkspaceProgress
from daecore.retrieval.survey_storage import runtime_survey_storage
from daecore.schema_versions import INDEX_SCHEMA_VERSION
from daecore.storage.index import chunk_projection, file_ledger, metadata, search_atoms
from daecore.storage.index.document_reads import retained_document_texts
from daecore.time_utils import utc_now


class EmptyRebuildError(RuntimeError):
    """A build would remove indexed content without permission."""


def _guard_unmatched_sources(zero_names, prev_counts_by_source, *, workspace_id, allow_empty, other_chunk_count):
    """Warn on every unmatched declaration and refuse the loss of its published passages without authorization."""
    if not zero_names:
        return ()
    collapsed = sorted(
        (name, prev_counts_by_source.get(name, 0))
        for name in zero_names
        if prev_counts_by_source.get(name, 0) > 0
    )
    for name in sorted(zero_names):
        prev = prev_counts_by_source.get(name, 0)
        prev_note = (
            f' (previously contributed {term.count(prev, "indexed passage")})' if prev else ''
        )
        term.step(
            'warn',
            'Declared source matched no files',
            detail=(
                f'{name!r} in workspace {workspace_id!r}{prev_note}; '
                f'other sources still provide {term.count(other_chunk_count, "passage")}'
            ),
            stream=sys.stderr,
        )
    if not collapsed:
        return ()
    names = ", ".join(f"{n!r} ({term.count(c, 'passage')})" for n, c in collapsed)
    if allow_empty:
        term.step(
            'warn',
            'Source removal explicitly allowed',
            detail=(
                'DAECORE_ALLOW_EMPTY_REBUILD is set; dropping previously indexed '
                f'content for zero-matching source(s): {names}'
            ),
            stream=sys.stderr,
        )
        return tuple(name for name, _ in collapsed)
    raise EmptyRebuildError(
        f"declared source(s) in workspace {workspace_id!r} now match 0 files "
        f"but previously contributed indexed rows: {names}. Refusing to "
        f"silently drop that content — the discovery lane cannot re-admit "
        f"non-markdown suffixes, so the whole-index empty guard does not catch "
        f"this. Check the source path and files for a moved directory or a typo. "
        f"Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force the drop."
    )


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
    approved_identity: str | None = None

    @classmethod
    def from_policy(cls, installation: Config, entry, policy) -> CandidateWorkspace:
        """Bind the installation's reader settings to this workspace, without opening or enumerating its files."""
        config = replace(installation, repo_root=Path(entry.root_path), workspace_id=entry.workspace_id, is_global=False,
                         sources=policy.sources, ignore_patterns=policy.ignore_patterns, policy_hash=policy.policy_hash,
                         discovery=policy.discovery)
        return cls(entry, config, policy)

    @property
    def workspace_id(self) -> str:
        return str(self.entry.workspace_id)

    @property
    def root(self) -> Path:
        return Path(self.entry.root_path)

    @property
    def approval_root(self) -> list[str | None]:
        return [self.entry.root_path, self.approved_identity]

    def ignore_rules(self) -> WorkspaceIgnore:
        return WorkspaceIgnore(self.root, self.policy.ignore_patterns)

    def survey(self, found=None):
        return survey_workspace(self.root, declarations=self.policy.sources,
                                discovers=self.policy.discovery.enabled, ignore_rules=self.ignore_rules(), found=found)


class ApprovalStale(ValueError):
    """A setup or ``add`` approval no longer describes the workspace: its rules, its ignore files or what its
    declarations select changed since. No further file can be published under that approval."""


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
    anchors: dict[str, tuple[str, str]]

    @classmethod
    def listed(cls, policy, survey) -> Approval:
        """The approval of what ``survey``, a look under ``policy``, lists."""
        return cls(policy.policy_hash, tuple(sorted(tuple(item) for item in survey.ignore_files)),
                   {key: (seen.lane, seen.source_name, seen.spelling, survey.selectors.get(key, ()))
                    for key, seen in survey.files.items()},
                   dict(survey.declared_matches), dict(survey.anchors))

    def export(self) -> dict:
        """The exact selection and rules that travel with the approval, without file contents."""
        return asdict(self)

    @classmethod
    def from_export(cls, data: dict) -> Approval:
        """Restore an approval from its JSON representation; missing evidence cannot grant approval."""
        try:
            if set(data) != {'policy_sha256', 'ignore_files', 'files', 'declared_matches', 'anchors'}:
                raise ValueError('missing or unexpected fields')
            if not is_sha256(data['policy_sha256']) or not isinstance(data['ignore_files'], list):
                raise ValueError('invalid rule evidence')
            ignores = tuple((path, local, digest) for path, local, digest in data['ignore_files'])
            if any(not isinstance(path, str) or type(local) is not bool or digest is not None and not is_sha256(digest)
                   for path, local, digest in ignores):
                raise ValueError('invalid ignore file')
            matches = data['declared_matches']
            anchors = {name: (path, kind) for name, (path, kind) in data['anchors'].items()}
            if any(type(n) is not int or n < 0 or name not in anchors for name, n in matches.items()) or any(
                    not isinstance(path, str) or kind not in ('file', 'folder', 'missing', 'unlistable')
                    for path, kind in anchors.values()):
                raise ValueError('invalid declaration')
            files = {}
            for key, (lane, owner, spelling, selectors) in data['files'].items():
                if not isinstance(selectors, list) or any(name not in matches for name in selectors):
                    raise ValueError('invalid selecting declarations')
                if (not key or Path(key).is_absolute() or '..' in Path(key).parts or
                    not ((lane, owner, spelling, selectors) == ('discovered', None, None, []) or
                         lane == 'declared' and selectors and selectors[0] == owner and isinstance(spelling, str))):
                    raise ValueError('invalid file selection')
                files[key] = lane, owner, spelling, tuple(selectors)
            return cls(data['policy_sha256'], ignores, files, dict(matches), anchors)
        except (AttributeError, TypeError, ValueError, KeyError) as exc:
            raise ValueError(f'invalid workspace approval: {exc}') from exc

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.export()).encode('utf-8')).hexdigest()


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
    if '.' in survey.inaccessible:
        faults.append('its folder cannot be listed')
    if approval.policy_sha256 != workspace.policy.policy_hash:
        faults.append('its rules changed')
    if tuple(sorted(tuple(item) for item in survey.ignore_files)) != approval.ignore_files:
        faults.append('an ignore file changed')
    # A file another declaration now owns is built under its owner now, as any build would build it.
    faults += [f'declaration {name!r} selects no file now' for name, count in approval.declared_matches.items()
               if count and not survey.declared_matches.get(name) and name not in survey.unlisted_declarations
               and not survey.missing_file_anchor(name, approval.anchors)]
    if faults:
        more = f' (and {len(faults) - 5} more)' if len(faults) > 5 else ''
        raise ApprovalStale(f'the approval of {workspace.workspace_id} no longer describes it: '
                            f'{"; ".join(faults[:5])}{more}')
    return survey


@dataclass(frozen=True)
class CandidateRequest:
    """What a ledger build brings up to date, and from what. ``ledger_start`` and ``build_ledger_candidate`` take the
    same request, so a candidate an earlier build left is assessed against exactly the build that would continue it.

    ``serving_path`` is the generation before the build, if any. ``reuse_inference_artifacts`` is false for a cold
    build. ``approvals`` gives each approved workspace the setup or ``add`` approval it is published by, ``restore``
    names the restore the build is for, and ``scope`` the one workspace a scoped build takes. ``requested_workspace``
    is the workspace that was asked for, kept when its build had to widen to the whole index.
    """

    workspaces: tuple[CandidateWorkspace, ...]
    serving_path: Path | None
    target_encryption_key: bytes | None = field(default=None, repr=False)
    reuse_inference_artifacts: bool = True
    approvals: Mapping[str, Approval] = field(default_factory=dict)
    restore: str | None = None
    scope: str | None = None
    requested_workspace: str | None = None


def ledger_basis(request: CandidateRequest, contract: BuildSemanticContract, *, start: str,
                 revision: precommit.ConfigRevision) -> dict:
    """What a ledger build starts from, all known before it walks a folder: the generation before it, how it
    starts (``copy``, ``fresh`` or ``cold``), the contract it builds under, each workspace it brings up to date
    with the policy it applies, the approval each approved workspace is published by, and the restore it builds
    for, if any. A candidate started from another basis cannot be continued."""
    return {
        'approved': {workspace_id: approval.sha256 for workspace_id, approval in sorted(request.approvals.items())},
        'approved_roots': {ws.workspace_id: ws.approval_root for ws in request.workspaces
                           if ws.workspace_id in request.approvals},
        'contract': contract.sha256,
        'config_revision': asdict(revision),
        'resolved_config_sha256': contract.resolved_config_sha256,
        'predecessor': None if request.serving_path is None else Path(request.serving_path).name,
        'restore': request.restore,
        'scope': request.scope,
        'requested_workspace': request.requested_workspace or request.scope,
        'start': start,
        'workspaces': sorted([workspace.workspace_id, workspace.policy.policy_hash] for workspace in request.workspaces),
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


def ledger_start(root_config: Config, request: CandidateRequest) -> LedgerStart:
    """How ``build_ledger_candidate`` would start this request now: what a candidate an earlier build left is
    assessed against before it is continued."""
    with ExitStack() as stack:
        serving, _reusable = pipeline.open_serving(
            request.serving_path, reuse_inference_artifacts=request.reuse_inference_artifacts, connections=stack)
        return _start(root_config, request, serving)


def _geometry_and_contract(root_config, workspaces, bundle):
    geometry = passage_geometry.passage_geometry_for_config(root_config, embedder_bundle_path=bundle)
    contract = identity.semantic_contract_for_workspaces(
        root_config, (workspace.config for workspace in workspaces if workspace.config is not None),
        geometry=geometry, embedder_bundle_path=bundle)
    return geometry, contract


def can_copy_served_index(config: Config) -> bool:
    """Read-only scope estimate before refresh. The build repeats the copy decision under its lease."""
    from contextlib import closing

    from daecore.retrieval.build import global_build
    from daecore.storage.index import connections

    try:
        path, broken = global_build.resolve_rebuild_source(config.index_path)
        if broken or not file_probe.path_exists(path):
            return False
        bundle = passage_geometry.resolve_staged_embedder_bundle(config.embedder_model)
        if bundle is None:
            return False
        # Workspace membership does not affect copy eligibility. Only the build needs that part of the contract.
        geometry, contract = _geometry_and_contract(config, (), bundle)
        with closing(connections.open_db_readonly(path, allow_wal=True)) as serving:
            return _copy_refusal(serving, path, contract, geometry, None) is None
    except Exception:  # noqa: BLE001 - an uncertain estimate must allow for the full build
        return False


def _start(root_config: Config, request: CandidateRequest, serving) -> LedgerStart:
    if request.scope is not None and tuple(ws.workspace_id for ws in request.workspaces) != (request.scope,):
        raise ValueError('a scoped build must take exactly the named workspace')
    bundle = passage_geometry.stage_embedder_bundle(root_config.embedder_model)
    geometry, contract = _geometry_and_contract(root_config, request.workspaces, bundle)
    warm = request.reuse_inference_artifacts
    reason = (_copy_refusal(serving, request.serving_path, contract, geometry, request.target_encryption_key)
              if warm else None)
    start = 'cold' if not warm else 'copy' if reason is None else 'fresh'
    revision = precommit.ConfigRevision.from_ledger_workspaces(root_config, request.workspaces)
    return LedgerStart(contract, geometry, bundle, start, reason,
                       ledger_basis(request, contract, start=start, revision=revision))


@runtime_survey_storage()
def build_ledger_candidate(root_config: Config, request: CandidateRequest, *, candidate_path: Path,
                           embed: Callable[[list[dict]], dict[str, bytes]], embedder, now: datetime,
                           adopted: bool = False, documents_sealed: Callable[[object], None] | None = None,
                           yield_to_manual_priority: bool = False, residency_decision=None,
                           quarantined_files: int = 0) -> dict:
    """Build a private candidate that brings the request's workspaces up to their files, then seal it unpublished.

    The candidate starts as a copy of the served generation when that generation was cut and embedded under this
    build's contracts, and every workspace outside the request keeps what the copy holds. Otherwise, and always in
    a cold build, it starts empty and holds only the request's workspaces, each read in full. An empty candidate has no rows of its own to keep, so it refuses with ``LossNotProven`` to drop what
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

    ``documents_sealed`` is the proof of the request's ``restore``: it is called with the candidate,
    every file read and nothing written to it after, before memories are projected, so the memories it converges
    are the ones projected. It reads the documents through ``sealed_document_texts`` and writes nothing to the
    candidate; a change to them after it leaves the candidate unsealed. The restore is part of the basis, so only
    the same restore continues a candidate it left. ``ledger_start`` says how a build of this request starts.
    """
    if adopted != file_probe.path_exists(candidate_path):
        raise ValueError('a ledger candidate continues only one that exists, and starts new only where none does')
    if adopted and not request.reuse_inference_artifacts:
        raise ValueError('a cold build starts new')
    if (request.restore is None) != (documents_sealed is None):
        raise ValueError('a restore build names its restore and gives its proof together')
    from daecore.retrieval import ingest_governor
    from daecore.retrieval.build import cancellation
    from daecore.storage.index import generations

    with ExitStack() as stack:
        cancelled = stack.enter_context(cancellation.defer_first_sigint())

        requested = cancellation.build_cancellation(cancelled, yield_to_manual_priority=yield_to_manual_priority)

        def checkpoint():
            if requested():
                if cancelled():
                    raise vectors.BuildCancelled('build cancelled at a durable file boundary')
                raise vectors.BuildCancelled('automatic build yielded to manual priority at a candidate checkpoint')

        serving, reusable = pipeline.open_serving(
            request.serving_path, reuse_inference_artifacts=request.reuse_inference_artifacts, connections=stack)
        begun = _start(root_config, request, serving)
        contract, start, reason = begun.contract, begun.start, begun.reason
        if request.scope is not None and start != 'copy':
            raise CannotContinue(f'a scoped build requires a compatible serving generation: {reason or start}')
        # A warm build reuses the predecessor's vector for a text it holds, when that vector is the one this build's
        # model would give; a cold build embeds every text.
        lends = reusable and pipeline.serving_vectors_compatible(serving, contract, for_reuse=True)
        governor = ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE)
        embedded = _Counted(embed, lender=serving if lends else None, governor=governor)
        approved = {workspace.workspace_id: check_approval(workspace, request.approvals[workspace.workspace_id])
                    for workspace in request.workspaces if workspace.workspace_id in request.approvals}
        # An existing candidate is never copied over: a continued one opens as it stands.
        conn, _seeded = pipeline.open_candidate(candidate_path, serving, request.serving_path, may_seed=start == 'copy',
                                                 target_encryption_key=request.target_encryption_key, connections=stack)
        if adopted:
            record = _continued(conn, begun.basis, serving)
            watermark = metadata.IndexWatermark(record.watermark_epoch, record.watermark_micro)
        else:
            from daecore.testing.crashpoints import crashpoint

            record = None
            crashpoint('build-pre-manifest')
            watermark = _begun(conn, contract, begun.basis, start=start, serving=serving)
        projections = stack.enter_context(ExitStack())
        window = None
        if (_takes_memories_saved_meanwhile(request, serving)
                and (lends or pipeline.serving_vectors_compatible(serving, contract, for_reuse=True))):
            window = projections.enter_context(generations.projection_window(root_config.index_path))
        files = _CandidateFiles(conn, serving, request, approved, copied=start == 'copy', continues=record, now=now,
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
        run = pipeline.CandidateRun(
            root_config=root_config,
            workspace_count=sum(outcome in ('settled', 'approved') for outcome in files.outcomes.values()),
            contract=contract, metrics=BuildMetrics(vectors_reused_serving=embedded.lent,
                                                     vectors_embedded=embedded.count + repaired.embedded,
                                                     candidate_adopted=adopted, quarantined_files=quarantined_files),
            conn=conn, serving=serving, watermark=watermark,
            reuse_inference_artifacts=request.reuse_inference_artifacts,
        )
        result = run.finish(embedder=embedder, count=embedded.count + repaired.embedded, seconds=embedded.seconds,
                            scoped=request.scope is not None, checkpoint=checkpoint, corpus_proof=proved,
                            decision=residency_decision, reader_rules=start != 'copy',
                            close_projections=projections.close, window=window)
        return {**result, 'outcomes': files.outcomes,
                'start': start, 'start_reason': reason, 'dropped': files.dropped,
                'build_id': state.read_finalized_build_receipt(conn).build_id}


def _takes_memories_saved_meanwhile(request: CandidateRequest, serving) -> bool:
    """Whether memories saved while the build runs can go into the candidate too: only when it replaces the whole
    served index, and not for an approval, a restore or a new key."""
    return (serving is not None and request.scope is None and request.restore is None and not request.approvals
            and request.target_encryption_key is None and _holds_ledger(serving))


class _CandidateFiles:
    """The open candidate of one build while its workspaces are brought up to their files.

    The steps run once each, in this order: ``apply_policies``, ``settle``, ``account_for_losses`` and ``seal``. Every
    refusal comes before ``seal``, so a refused candidate stays unsealed. ``outcomes`` says what became of each
    workspace and ``dropped`` names what the operator allowed the candidate to lose.

    ``approved`` holds the look that checked each approved workspace, ``copied`` says the candidate started as a copy
    of the served generation, and ``continues`` is the build record of the stopped candidate this run continues.
    """

    def __init__(self, conn, serving, request: CandidateRequest, approved: dict, *, copied: bool,
                 continues: state.LedgerBuildRecord | None, now: datetime, checkpoint: Callable[[], None]):
        self._conn, self._serving, self._request = conn, serving, request
        self._approved, self._copied, self._continues = approved, copied, continues
        self._now, self._checkpoint = now, checkpoint
        self._allow_loss = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
        self._recorded = cache(partial(_served, serving))
        self._positions = {workspace.workspace_id: index for index, workspace in enumerate(request.workspaces, 1)}
        self.outcomes: dict[str, str] = {}
        self.dropped: list[str] = []
        self._looks: dict[str, _Look] = {}
        self._first_surveys: dict = {}
        self._partial_policies: dict = {}

    def apply_policies(self) -> None:
        """Bring each workspace under its policy, and refuse when an empty candidate could not read one it serves.

        The policy passes list folders and read no file, so a refusal comes before any file is read. An approved
        workspace takes its policy from its approval when it settles."""
        for workspace in self._request.workspaces:
            self._checkpoint()
            key = workspace.workspace_id
            if key in self._approved:
                self.outcomes[key] = 'ready'
                continue
            finding = self._progress(workspace)
            try:
                outcome, first, applied = _policy_pass(
                    self._conn, workspace, now=self._now, release_held=self._allow_loss,
                    predecessor=partial(self._previous, key), found=finding.found)
            finally:
                finding.close()
            self.outcomes[key] = outcome
            if applied and not first.complete:
                self._partial_policies[key] = first
            elif not applied and first is not None:
                self._first_surveys[key] = first
        if self._continues is not None:
            _require_unchanged_since_it_began(self._conn, self._request.workspaces, self.outcomes, self._continues.copied)
        if not self._copied:
            self.dropped = sorted(f'{key} ({self.outcomes.get(key, "not in this build")})'
                                  for key in _served_workspaces(self._serving) if self.outcomes.get(key) != 'ready')
        if self.dropped and not self._allow_loss:
            raise LossNotProven(f'an empty candidate must read every workspace it serves: {", ".join(self.dropped)}')

    def settle(self, embed: _Counted) -> None:
        """Bring every workspace that is ready up to its files, or to the files its approval listed."""
        # A file the candidate holds no history for, as in an empty candidate, inherits the predecessor's, as a full
        # build's files do.
        ready = [workspace for workspace in self._request.workspaces if self.outcomes[workspace.workspace_id] == 'ready']
        for workspace in ready:
            key = workspace.workspace_id
            with self._progress(workspace) as watch:
                if key in self._approved:
                    initial_add = self._can_publish_early(key)
                    self._looks[key] = _settle_approved(
                        self._conn, workspace, self._request.approvals[key], self._approved[key], embed=embed,
                        now=self._now, history=self._serving, checkpoint=self._checkpoint,
                        predecessor=partial(self._previous, key), watch=watch, initial_add=initial_add)
                else:
                    self._looks[key] = _settle(
                        self._conn, workspace, embed=embed, now=self._now, history=self._serving,
                        checkpoint=self._checkpoint, release_held=self._allow_loss,
                        first=self._first_surveys.pop(key, None), predecessor=partial(self._previous, key), watch=watch)

    def account_for_losses(self) -> None:
        """Record each settled workspace's outcome, then refuse a loss nothing proves and a ledger that disagrees
        with what the build saw."""
        self.outcomes.update({key: 'approved' if key in self._approved else 'settled' for key in self._looks})
        for key in self._approved:
            if file_ledger.initial_indexing(self._conn, (key,)):
                self.outcomes[key] = 'indexing'
        lost = _unproven_losses(self._conn, self._serving, self._request.workspaces, self._looks,
                                self._partial_policies, self._recorded, copied=self._copied)
        if lost and not self._allow_loss:
            kind = 'a copied' if self._copied else 'an empty'
            more = f' (and {len(lost) - 5} more)' if len(lost) > 5 else ''
            raise LossNotProven(f'{kind} candidate would drop what it could not see: {"; ".join(lost[:5])}{more}')
        self.dropped += lost
        _verify_ledger(self._conn, state.read_ledger_build_record(self._conn).copied if self._copied else None,
                       self._request.workspaces, self.outcomes, self._looks)
        surveys = {**self._first_surveys, **{key: look.survey for key, look in self._looks.items()}}
        for key, survey in surveys.items():
            if survey is not None:
                self.dropped.extend(_guard_declarations(self._conn, self._serving, key, survey,
                                                        allow_loss=self._allow_loss))

    def seal(self) -> None:
        """Seal the rows and the file ledger together, so a resumed build checks both before it writes."""
        completed_at = _utc_text()
        state.complete_stage(self._conn, stage='rows', item_ids=state.corpus_membership(self._conn),
                             completed_at=completed_at, ordered_unique=True)
        state.complete_stage(self._conn, stage='ledger', item_ids=file_ledger.membership(self._conn),
                             completed_at=completed_at, ordered_unique=True)
        # Publication asks for the operator's leave again before it drops what this run dropped.
        state.record_ledger_dropped(self._conn, self.dropped, outcomes=self.outcomes,
                                    emptied=_emptied_workspaces(self._conn, self._serving, self._looks))
        self._conn.commit()

    def _previous(self, key: str, survey):
        # A complete survey of a copy can use its own ledger. An empty start, or a later incomplete look
        # after private turns have run, needs the original evidence for the files the predecessor held.
        if self._serving is None or (self._copied and survey.complete):
            return None
        return self._recorded(key)

    def _progress(self, workspace: CandidateWorkspace) -> WorkspaceProgress:
        return WorkspaceProgress(workspace.entry.display_name, self._positions[workspace.workspace_id],
                                 len(self._positions), workspace.root, stream=sys.stderr)

    def _can_publish_early(self, key: str) -> bool:
        """Only an individually approved addition can publish early. A workspace with a previous complete version
        serves that version until the switch."""
        request = self._request
        return (key == request.requested_workspace and len(request.workspaces) == 1
                and self._continues is None and request.restore is None and request.reuse_inference_artifacts
                and (self._serving is None or self._copied)
                and (file_ledger.read_workspace(self._conn, key) is None
                     or file_ledger.initial_indexing(self._conn, (key,))))


def _begun(conn, contract: BuildSemanticContract, basis: dict, *, start: str, serving) -> metadata.IndexWatermark:
    """Set up a new candidate's state and return the instant it takes before reading any file."""
    # Taken before any file is read, so an edit made while the build runs is newer than the candidate.
    watermark = metadata.IndexWatermark.now()
    chunk_projection.init_schema(conn, embed_dim=contract.embedder_dim)
    contracts = contract.serving_meta()
    if start == 'copy':
        contracts = freshness.first_passage_sizing(conn, contracts)
    # The reader stamp advances at the seal after files have been read.
    for key, value in contracts.items():
        if key != 'reader_contract_version':
            metadata.set_meta(conn, key, value)
    # The record keeps what the copy holds before the build writes to it: the served generation may change
    # meanwhile.
    copied = _copied(conn) if start == 'copy' else None
    state.initialize_ledger_build_state(
        conn, contract=contract, basis=basis, build_id=uuid4().hex, started_at=_utc_text(),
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


def _require_unchanged_since_it_began(conn, workspaces: tuple[CandidateWorkspace, ...], outcomes: dict[str, str],
                                      copied: dict[str, tuple[str, str | None]]) -> None:
    """Refuse to continue when a workspace this run will not bring up to date no longer holds what the candidate held
    when its build began: the stopped run changed it, and nothing now proves those changes or takes them back."""
    by_id = {workspace.workspace_id: workspace for workspace in workspaces}
    changed = sorted(workspace_id for workspace_id, outcome in outcomes.items() if outcome != 'ready' and _kept_faults(
        conn, copied.get(workspace_id, (_NO_ROWS, None)), workspace_id,
        by_id[workspace_id].policy.policy_hash if outcome == 'root unlisted' else None))
    if changed:
        raise CannotContinue(f'the stopped build changed workspaces it can no longer bring up to date: '
                             f'{", ".join(changed)}')


@runtime_survey_storage()
def finish_initial_indexing(conn, workspace: CandidateWorkspace, approval: Approval, *, now: datetime,
                            validate, embed, result: dict, start: LedgerStart) -> None:
    """Drain only the first publication's approved queue under the same generation lease.

    Each file commits to the index readers already use. The first publication has
    completed its handoff. Its sweep request survives a stop between any two files.
    """
    from daecore.retrieval import file_ingest, ingest_governor
    from daecore.retrieval.build import cancellation, residency, results

    key = workspace.workspace_id
    validate()
    survey = check_approval(workspace, approval).restricted_to(approval.files)
    if not survey.complete:
        raise ApprovalStale(f'the approval of {key} cannot be applied: part of the workspace could not be listed')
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

    governor = ingest_governor.IngestRamGovernor(embedders.EMBED_BATCH_SIZE)
    counted = _Counted(embed, lender=None, governor=governor)
    # Recheck the bundle claimed by this build without competing for the
    # cache lock just as the first reader is trying to load its model.
    leased_model = (start.contract.embedder_model, start.bundle)
    with (cancellation.defer_first_sigint() as cancelled,
          WorkspaceProgress(workspace.entry.display_name, None, None, workspace.root, stream=sys.stderr,
                            report=False) as watch,
          file_ingest.FileRun(key, before_publish=before_publish, leased_model=leased_model) as run):
        def checkpoint():
            if cancelled():
                raise vectors.BuildCancelled('indexing cancelled at a file boundary')

        sweep.drain(workspace.config, conn, key, workspace.root, sources=sweep.workspace_sources(workspace.policy),
                    policy_sha256=approval.policy_sha256, ignore_rules=workspace.ignore_rules(), embed=counted,
                    now=now, checkpoint=checkpoint, run=run, watch=watch,
                    can_prepare=governor.can_prepare_next)
    result.update(results.chunk_counts(conn))
    result['embedded'] += counted.count
    if 'metrics' in result:
        result['metrics']['vectors_embedded'] += counted.count
    validate()
    check_approval(workspace, approval)
    if file_ledger.initial_indexing(conn, (key,)):
        result['publication_incomplete'] = 'some approved files are still waiting to be indexed'
        return
    if counted.count:
        # The sealed candidate measured only the first file. Include the rest
        # in the throughput history the next build consults.
        perf = result.setdefault('ingest_perf_last', {'embed_ms': None, 'embed_n': 0})
        elapsed = (perf['embed_ms'] or 0) * perf['embed_n'] + counted.seconds * 1000
        perf['embed_n'] += counted.count
        perf['embed_ms'] = elapsed / perf['embed_n']
        residency.record_ingest_perf(conn, residency._ingest_perf_sig(workspace.config.embedder_model), **perf)
        if conn.in_transaction:
            conn.commit()
    result['outcomes'][key] = 'approved'
    result['workspaces'] = 1


class _Counted:
    """The build's ``embed``: a passage whose exact text ``lender``, the generation before the build, holds takes
    that text's vector, and the rest go to ``embed``. Only what ``embed`` is given counts as embedded, with the
    time it takes."""

    def __init__(self, embed: Callable[[list[dict]], dict[str, bytes]], *, lender, governor):
        self.embed, self.lender, self.governor = embed, lender, governor
        self.count, self.seconds, self.lent = 0, 0.0, 0

    def __call__(self, chunks: list[dict]) -> dict[str, bytes]:
        vectors, rest = self.lend(chunks)
        vectors.update(self.compute(rest))
        return vectors

    def lend(self, chunks: list[dict]) -> tuple[dict[str, bytes], list[dict]]:
        """The vectors ``lender`` holds for these passages' exact texts, by passage id, and the passages left for the
        model. It reads the writer's connections, so it runs on the writer's thread."""
        held = {} if self.lender is None or not chunks else search_atoms.vectors_for_texts(
            self.lender, (chunk['content'] for chunk in chunks), lending=True)
        vectors = {chunk_projection.resolve_chunk_id(chunk, workspace_id=str(chunk['workspace_id'])):
                   held[chunk['content']] for chunk in chunks if chunk['content'] in held}
        rest = [chunk for chunk in chunks if chunk['content'] not in held]
        self.lent += len(chunks) - len(rest)
        return vectors, rest

    def compute(self, chunks: list[dict], *, between_batches: Callable[[], None] | None = None) -> dict[str, bytes]:
        """Embed ``chunks`` in batches the RAM governor sizes. ``between_batches`` runs before each batch and stops
        the loop by raising; work it stops counts as nothing."""
        vectors = {}
        if chunks:
            started = time.perf_counter()
            offset = 0
            while offset < len(chunks):
                if between_batches is not None:
                    between_batches()
                size = max(1, min(embedders.EMBED_BATCH_SIZE, self.governor.before_batch()))
                batch = chunks[offset:offset + size]
                vectors.update(self.embed(batch))
                offset += len(batch)
            self.seconds += time.perf_counter() - started
            self.count += len(chunks)
        return vectors


def _copy_refusal(serving, serving_path: Path, contract: BuildSemanticContract, geometry,
                  encryption_key: bytes | None) -> str | None:
    """Why a copy of the served generation cannot start this candidate, or None when it can."""
    if serving is None:
        return 'there is no served generation to copy'
    if serving.payloads is None:
        return 'the served generation lacks readable shared retrieval data'
    if not pipeline.serving_can_seed(serving, serving_path, encryption_key):
        return 'the served generation has another layout or key'
    if not pipeline.serving_vectors_compatible(serving, contract):
        return 'the served generation holds vectors from another embedding contract'
    mismatched = sorted(freshness.copy_contract_mismatches(serving, geometry))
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


def _policy_pass(conn, workspace: CandidateWorkspace, *, now: datetime, release_held: bool, predecessor,
                 found=None):
    """Bring one workspace's rows under its policy, reading no file, and say whether its files can be brought up
    to date (``ready``) or why its rows are carried as the candidate holds them: ``unavailable`` or
    ``root unlisted``. ``found`` receives each eligible file the look finds."""
    if not _available(workspace):
        return 'unavailable', None, False
    policy_sha256 = workspace.policy.policy_hash
    # Compare this root's current listing. Checking only the old absolute ignore paths misses a moved root.
    first = workspace.survey(found=found)
    if '.' in first.inaccessible or sweep.needs_policy_pass(conn, workspace.workspace_id, policy_sha256, survey=first):
        passed = sweep.apply_policy(conn, workspace.workspace_id, workspace.root, lambda: first,
                                    policy_sha256=policy_sha256, sources=sweep.workspace_sources(workspace.policy),
                                    now=now, release_held=release_held, predecessor=predecessor)
        if not passed.applied:
            # No concurrent writer operates on this private candidate.
            return 'root unlisted', first, False
        return 'ready', first, True
    return 'ready', first, False


def _settle(conn, workspace: CandidateWorkspace, *, embed, now: datetime, history, checkpoint, release_held, first,
            predecessor, watch: sweep.SettleWatch) -> _Look:
    """Bring one workspace's rows in the candidate up to its files and return its last look; ``history`` is the
    generation before the candidate, for a file the candidate holds no history of. ``watch`` shows the work."""
    def survey():
        nonlocal first
        if first is None:
            return workspace.survey(found=watch.found)
        current, first = first, None
        return current

    settled = sweep.settle_candidate(workspace.config, conn, workspace.workspace_id, workspace.root,
                                     survey_for=survey, sources=sweep.workspace_sources(workspace.policy),
                                     policy_sha256=workspace.policy.policy_hash,
                                     ignore_rules_for=workspace.ignore_rules, embed=embed, now=now, history=history,
                                     checkpoint=checkpoint, release_held=release_held, predecessor=predecessor,
                                     watch=watch, can_prepare=embed.governor.can_prepare_next)
    return _Look(settled.survey, settled.last, settled.policy_owed)


def _settle_approved(conn, workspace: CandidateWorkspace, approval: Approval, survey, *, embed, now: datetime,
                     history, checkpoint, predecessor, watch: sweep.SettleWatch, initial_add: bool) -> _Look:
    """Bring an approved workspace's rows in the candidate to exactly the files its approval listed, from
    ``survey``, the look that checked the approval, and return the look its rows are checked against.
    ``watch`` shows the work."""
    workspace_id = workspace.workspace_id
    result = sweep.settle_approved(workspace.config, conn, workspace_id, workspace.root, survey, approval.files,
                                   sources=sweep.workspace_sources(workspace.policy),
                                   policy_sha256=approval.policy_sha256, ignore_rules=workspace.ignore_rules(),
                                   embed=embed, now=now, history=history, checkpoint=checkpoint, predecessor=predecessor,
                                   watch=watch, initial_add=initial_add, can_prepare=embed.governor.can_prepare_next)
    if result is None:
        raise ApprovalStale(f'the approval of {workspace_id} cannot be applied: part of the workspace could not be '
                            f'listed, or a loss could not be proven')
    return _Look(survey.restricted_to(approval.files), result, False)


def _guard_declarations(conn, serving, workspace_id, survey, *, allow_loss):
    record = file_ledger.read_workspace(conn, workspace_id)
    anchors = json.loads(record.declared_anchors) if record else {}
    unmatched = {name for name, count in survey.declared_matches.items()
                 if not count and name not in survey.unlisted_declarations
                 and not survey.missing_file_anchor(name, anchors)}
    if unmatched:
        counts = dict(serving.execute(
            "SELECT source, count(*) FROM chunks WHERE workspace_id=? AND origin='declared' "
            "AND memory_id IS NULL GROUP BY source", (workspace_id,))) if serving is not None else {}
        # A warm build can publish the other files while carrying every passage of an emptied
        # declaration on held rows. The refusal still protects a build that would actually lose one.
        for name in unmatched & counts.keys():
            carried = conn.execute(
                """SELECT c.id FROM chunks c JOIN ledger_files f USING (workspace_id, source_path)
                   WHERE c.workspace_id=? AND c.source=? AND c.origin='declared' AND c.memory_id IS NULL
                   AND f.pending='held' ORDER BY c.id""", (workspace_id, name))
            previous = serving.execute("SELECT id FROM chunks WHERE workspace_id=? AND source=? AND origin='declared' "
                                       "AND memory_id IS NULL ORDER BY id", (workspace_id, name))
            if all(old == new for old, new in zip_longest(previous, carried)):
                del counts[name]  # Still report the unmatched declaration. None of its passages would be lost.
        by_owner = conn.execute('SELECT origin, source, count(*) FROM chunks WHERE workspace_id=? '
                                'AND memory_id IS NULL GROUP BY origin, source', (workspace_id,))
        total = sum(n for lane, name, n in by_owner if lane != 'declared' or name not in unmatched)
        collapsed = _guard_unmatched_sources(unmatched, counts, workspace_id=workspace_id,
                                                       allow_empty=allow_loss, other_chunk_count=total)
        return [f'No files matched declaration {name!r} in {workspace_id}' for name in collapsed]
    return []


def _emptied_workspaces(conn, serving, looks: dict[str, _Look]):
    """Bind an empty workspace only when every file it formerly served has evidence of its own."""
    if serving is None:
        return
    for workspace_id, look in looks.items():
        if look.survey is None or conn.execute(
                'SELECT 1 FROM chunks WHERE workspace_id = ? AND memory_id IS NULL LIMIT 1', (workspace_id,)).fetchone():
            continue
        previous = serving.execute('SELECT DISTINCT source_path FROM chunks WHERE memory_id IS NULL '
                                   'AND workspace_id = ?', (workspace_id,))
        saw_file = False
        for (key,) in previous:
            saw_file = True
            if key not in look.survey.empty_declared and not conn.execute(
                    "SELECT 1 FROM ledger_files WHERE workspace_id = ? AND source_path = ? AND verdict = 'left_out'",
                    (workspace_id, key)).fetchone():
                break
        else:
            if saw_file:
                yield workspace_id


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
        owed = by_id[workspace_id].policy.policy_hash if outcomes.get(workspace_id) == 'root unlisted' else None
        faults += _kept_faults(conn, copied.get(workspace_id, (_NO_ROWS, None)), workspace_id, owed)
    faults.extend(islice(file_ledger.passage_faults(conn), 5))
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
    anchors = json.loads(record.declared_anchors) if record is not None else {}
    for name, (path, kind) in survey.anchors.items():
        previous = anchors.get(name)
        if kind in ('folder', 'file') and previous != [path, kind]:
            faults.append(f'{workspace_id}: declaration {name!r} has different anchor evidence from its survey')
        if kind == 'missing' and previous == [path, 'folder']:
            raise EmptyRebuildError(f'{workspace_id}: declared folder {path!r} of {name!r} disappeared')
    rows = file_ledger.read_files(conn, workspace_id)
    for key, expected in look.result.membership_wait.items():
        if rows.get(key) != expected:
            faults.append(f'{workspace_id}: {key} changed while its membership was unresolved')
    for key, seen in survey.files.items():
        if key in look.result.membership_wait:
            continue  # The comparison withheld this observation; it authorized no row or owner change.
        row = rows.get(key)
        if row is None:
            faults.append(f'{workspace_id}: {key} is selected but has no row')
            continue
        held = (row.lane, row.source_name, row.selected_as)
        chosen = (seen.lane, seen.source_name, seen.spelling)
        if held != chosen:
            faults.append(f'{workspace_id}: {key} is owned by {held[1] or held[0]}, not {chosen[1] or chosen[0]}')
        if tuple(json.loads(row.selectors)) != survey.selectors.get(key, ()):
            faults.append(f'{workspace_id}: {key} has different selecting declarations from its survey')
    for key, row in rows.items():
        # A row the look did not select stays while a loss is owed for it, or where the look could not see.
        if key not in survey.files and row.pending not in file_ledger.LOSS_PENDING and key not in look.result.unexamined \
                and not sweep.within(key, survey.inaccessible):
            faults.append(f'{workspace_id}: {key} has a row but is neither selected nor owed a loss')
    return faults


_NO_ROWS = hashlib.sha256().hexdigest()


def _copied(conn) -> dict[str, tuple[str, str | None]]:
    """What a copy holds of each workspace's file ledger before the build writes to it: a digest of its file rows,
    and its record as JSON."""
    return {workspace_id: (file_ledger.file_rows_sha256(conn, workspace_id), _record_json(conn, workspace_id))
            for workspace_id in _workspace_ids(conn)}


def _record_json(conn, workspace_id: str) -> str | None:
    record = file_ledger.read_workspace(conn, workspace_id)
    return None if record is None else canonical_json(asdict(record))


def _kept_faults(conn, copied: tuple[str, str | None], workspace_id: str, owed: str | None) -> list[str]:
    faults = []
    rows_sha256, before = copied
    if file_ledger.file_rows_sha256(conn, workspace_id) != rows_sha256:
        faults.append(f'{workspace_id} was kept as the copy held it, but its rows changed')
    if owed is None:
        if _record_json(conn, workspace_id) != before:
            faults.append(f'{workspace_id} was kept as the copy held it, but its record changed')
        return faults
    after = file_ledger.read_workspace(conn, workspace_id)
    previous = (file_ledger.LedgerWorkspace(**json.loads(before)) if before is not None else
                file_ledger.LedgerWorkspace(workspace_id, None, '[]', False))
    if after is None or '.' not in after.listing.inaccessible:
        faults.append(f'{workspace_id} does not record its unlisted root')
    elif after != replace(previous, walk_complete=False, walk_error=after.walk_error, last_sweep_at=after.last_sweep_at,
                          unlisted_folders=after.unlisted_folders, membership_epoch=after.membership_epoch,
                          policy_owed=owed if previous.policy_sha256 != owed or previous.policy_owed else None):
        faults.append(f'{workspace_id} changed work beyond the failed root listing')
    return faults


def _unproven_losses(conn, serving, workspaces: tuple[CandidateWorkspace, ...], looks: dict[str, _Look],
                     partial_policies, recorded, *, copied: bool) -> list[str]:
    """A copy must keep an undecided predecessor file intact. An empty start must also prove every omission."""
    if serving is None:
        return []
    lost = []
    for workspace in workspaces:
        look = looks.get(workspace.workspace_id)
        if look is None:
            continue
        workspace_id = workspace.workspace_id
        # A rule change can interrupt the very first settling sweep. The policy pass already applied its holds.
        survey = look.survey if look.survey is not None else partial_policies.get(workspace_id)
        if copied and (survey is None or survey.complete):
            continue
        previous = recorded(workspace_id)
        uncertain = {}
        if survey is not None and not survey.complete:
            for key in previous.rows:
                if why := survey.ownership(key, previous).undecided:
                    uncertain[key] = why
        if copied:
            for key, why in uncertain.items():
                if (file_ledger.read_file(conn, workspace_id, key) != previous.rows[key]
                        or not _same_passages(conn, serving, workspace_id, key)):
                    lost.append(f'{workspace_id}: {key} ({why})')
            continue
        held = {str(row[0]) for row in conn.execute(
            'SELECT DISTINCT source_path FROM chunks WHERE memory_id IS NULL AND workspace_id = ?', (workspace_id,))}
        # A file the build read and left out, such as one now empty, is proven to have no passages.
        served = previous.rows
        held.update(key for key, row in file_ledger.read_files(conn, workspace_id).items()
                    if row.verdict == 'left_out' or (key in served and served[key].passage_count is None))
        if look.survey is None:
            # No look under the rules the build applied was written, so nothing it does not hold is proven gone.
            for key in sorted(served.keys() - held | uncertain.keys()):
                why = uncertain.get(key, 'not seen under the rules the build applied')
                lost.append(f'{workspace_id}: {key} ({why})')
            continue
        # A private turn before the last look may already have written this key. That is no proof of a carry.
        held.difference_update(uncertain)
        found = sweep.unproven_losses(serving, workspace_id, workspace.root, look.survey, previous, held,
                                      anchors=json.loads(file_ledger.read_workspace(conn, workspace_id).declared_anchors))
        lost += [f'{workspace_id}: {key} ({why})' for key, why in sorted(found.items())]
    return lost


def _same_passages(conn, serving, workspace_id: str, key: str) -> bool:
    """Compare the file's indexed passages, including their immutable payload references, while it is held."""
    query = 'SELECT * FROM chunks WHERE workspace_id=? AND source_path=? AND memory_id IS NULL ORDER BY id'
    before = serving.execute(query, (workspace_id, key))
    after = conn.execute(query, (workspace_id, key))
    return not any(old != new for old, new in zip_longest(before, after))


def _served(serving, workspace_id: str) -> file_ledger.RecordedMembership:
    """Prior membership from the generation the build protects. Passage owners survive layouts without a ledger."""
    current = _holds_ledger(serving)
    served = file_ledger.read_files(serving, workspace_id) if current else {}
    # A current ledger supplies every field. Also protect passage keys that an incomplete ledger omitted.
    missing_row = ('AND NOT EXISTS (SELECT 1 FROM ledger_files f WHERE f.workspace_id = c.workspace_id '
                   'AND f.source_path = c.source_path)' if current else '')
    other = {}
    for path, source, lane, count in serving.execute(
            'SELECT source_path, source, origin, COUNT(*) FROM chunks c WHERE memory_id IS NULL '
            f'AND workspace_id = ? {missing_row} GROUP BY source_path, source, origin ORDER BY source_path, source',
            (workspace_id,)):
        declared = lane == 'declared'
        if declared and path in served and served[path].lane == 'declared':
            other.setdefault(path, set()).add(source)
        if path not in served or (declared and served[path].lane == 'discovered'):
            served[str(path)] = file_ledger.LedgerFile(workspace_id, str(path), 'declared' if declared else 'discovered',
                                                       source if declared else None, passage_count=count)
    workspace = file_ledger.read_workspace(serving, workspace_id) if current else None
    return file_ledger.RecordedMembership(served, workspace, other)


def _served_workspaces(serving) -> set[str]:
    """The workspaces a generation holds passages or file records of, in any layout: one can hold only files left
    out or waiting for a read, and the work it owes."""
    if serving is None:
        return set()
    served = {str(row[0]) for row in serving.execute('SELECT DISTINCT workspace_id FROM chunks WHERE memory_id IS NULL')}
    return served | _workspace_ids(serving) if _holds_ledger(serving) else served


def served_state(generation, *, copied=None) -> dict:
    """The predecessor's search revision and complete ledger evidence, bounded to one digest and two
    ordinary-sweep fields per workspace."""
    if generation is None:
        return {'ledger': None, 'search_revision': None}
    if copied is None and _holds_ledger(generation):
        copied = _copied(generation)
    ledger = None if copied is None else {key: _workspace_fork(rows, record) for key, (rows, record) in copied.items()}
    return {'ledger': ledger,
            'search_revision': metadata.get_meta(generation, 'search_revision')}


def _workspace_fork(rows_sha256: str, record_json: str | None) -> dict:
    record = json.loads(record_json) if record_json is not None else None
    last_sweep = None if record is None else [record.pop('last_sweep_at'), record.pop('membership_epoch')]
    return {'contents': sha256_text(canonical_json([rows_sha256, record])), 'last_sweep': last_sweep}


def same_ledger(fork: dict, present: dict, *, rechecked: set[str]) -> bool:
    """Carried workspaces must still match in full. A workspace checked again by this build may have had
    an ordinary sweep that found nothing while the build was stopped."""
    old, new = fork['ledger'], present['ledger']
    if not isinstance(old, dict) or not isinstance(new, dict):
        return old == new  # No ledger, or a candidate made with the earlier digest.
    if old.keys() != new.keys():
        return False
    return all(before == new[key] or (key in rechecked and before['contents'] == new[key]['contents'])
               for key, before in old.items())


def _holds_ledger(generation) -> bool:
    return metadata.get_meta(generation, 'schema_version') == str(INDEX_SCHEMA_VERSION)


def _workspace_ids(conn) -> set[str]:
    return {str(row[0]) for row in conn.execute(
        'SELECT workspace_id FROM ledger_workspaces UNION SELECT workspace_id FROM ledger_files')}


def _utc_text() -> str:
    return utc_now().strftime('%Y-%m-%dT%H:%M:%SZ')


__all__ = ['Approval', 'ApprovalStale', 'CandidateRequest', 'CandidateWorkspace', 'CannotContinue', 'LedgerStart',
           'LossNotProven', 'ProofIncomplete', 'build_ledger_candidate', 'check_approval', 'finish_initial_indexing', 'ledger_basis', 'ledger_start',
           'same_ledger', 'sealed_document_texts', 'served_state']
