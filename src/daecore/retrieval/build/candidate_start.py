"""What a candidate is built from, and whether it starts as a copy of the served generation or empty."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path

from daecore import file_probe
from daecore.config import Config
from daecore.inference import passage_geometry
from daecore.retrieval import freshness
from daecore.retrieval.build import identity, pipeline, precommit, state
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.workspaces import Approval, CandidateWorkspace


class CannotContinue(ValueError):
    """A stopped candidate this build may not continue, though it is sound: the caller sets it aside and starts a
    new candidate."""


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
        return start_against(root_config, request, serving)


def start_against(root_config: Config, request: CandidateRequest, serving) -> LedgerStart:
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


def _geometry_and_contract(root_config, workspaces, bundle):
    geometry = passage_geometry.passage_geometry_for_config(root_config, embedder_bundle_path=bundle)
    contract = identity.semantic_contract_for_workspaces(
        root_config, (workspace.config for workspace in workspaces if workspace.config is not None),
        geometry=geometry, embedder_bundle_path=bundle)
    return geometry, contract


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


class ModelNotPrepared(RuntimeError):
    """The embedding model is not on this device yet, so whether its vectors fit the index cannot be read."""


def served_copy_refusal(config: Config) -> str | None:
    """Why a whole build could not start as a copy of the served index now, or None when it could. It only reads, and
    the build repeats the decision under its lease."""
    from contextlib import closing

    from daecore.retrieval.build import global_build
    from daecore.storage.index import connections

    path, broken = global_build.resolve_rebuild_source(config.index_path)
    if broken or not file_probe.path_exists(path):
        return 'there is no served generation to copy'
    bundle = passage_geometry.resolve_staged_embedder_bundle(config.embedder_model)
    if bundle is None:
        raise ModelNotPrepared(f'{config.embedder_model} is not prepared on this device')
    # Workspace membership does not affect copy eligibility. Only the build needs that part of the contract.
    geometry, contract = _geometry_and_contract(config, (), bundle)
    with closing(connections.open_db_readonly(path, allow_wal=True)) as serving:
        return _copy_refusal(serving, path, contract, geometry, None)


def can_copy_served_index(config: Config) -> bool:
    """Whether it could, as an estimate before a refresh: an uncertain answer allows for the full build."""
    try:
        return served_copy_refusal(config) is None
    except Exception:  # noqa: BLE001 - only a certain answer promises a copy
        return False


__all__ = ['CandidateRequest', 'CannotContinue', 'LedgerStart', 'ModelNotPrepared', 'can_copy_served_index',
           'ledger_basis', 'ledger_start', 'served_copy_refusal', 'start_against']
