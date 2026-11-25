"""A private candidate built on the file ledger, one file at a time.

The candidate starts as a copy of the served generation. Each workspace the build brings up to date is compared
with its files by the sweep and read by the ingestion step, file by file; every other workspace keeps what the
copy holds. The candidate is then sealed with the build's receipt. Nothing here publishes: the routes that switch
to this candidate arrive with the cutover.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from daecore import file_probe
from daecore.chunk_identity import canonical_json, sha256_text
from daecore.config import Config
from daecore.eligibility import survey_workspace
from daecore.ignore_policy import WorkspaceIgnore
from daecore.retrieval import embedders, freshness, sweep
from daecore.retrieval.build import identity, pipeline, state, vectors
from daecore.retrieval.build.contract import BuildSemanticContract
from daecore.retrieval.build.metrics import BuildMetrics
from daecore.retrieval.corpus_date import GitState
from daecore.storage.index import chunk_projection, file_ledger, metadata


class NotSameLayout(ValueError):
    """The served generation cannot start this candidate as a copy."""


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


def ledger_basis(serving_path: Path, contract: BuildSemanticContract,
                 workspaces: tuple[CandidateWorkspace, ...]) -> str:
    """The digest of what a ledger build starts from, all known before it walks a folder: the generation it
    copies, the contract it builds under, and each workspace it brings up to date with the policy it applies."""
    return sha256_text(canonical_json({
        'contract': contract.sha256,
        'predecessor': Path(serving_path).name,
        'workspaces': sorted([workspace.workspace_id, workspace.policy.policy_hash] for workspace in workspaces),
    }))


def build_ledger_candidate(root_config: Config, *, workspaces: tuple[CandidateWorkspace, ...], candidate_path: Path,
                           serving_path: Path, embed: Callable[[list[dict]], dict[str, bytes]], embedder,
                           target_encryption_key: bytes | None, now: datetime) -> dict:
    """Build a private candidate that brings ``workspaces`` up to their files and keeps every other workspace as
    the served generation holds it, then seal it unpublished.

    The candidate is a copy of the served generation, so that generation must be cut and embedded under this
    build's contracts; otherwise the build is refused with ``NotSameLayout``. A workspace whose policy changed is
    brought under the new policy first, and a workspace new to the index takes the files it could list. One whose
    folder is unavailable, or whose new policy cannot be applied yet because part of it could not be listed, keeps
    what the copy holds, with that policy still owed; the result's ``outcomes`` says which. ``embed`` gives the
    vectors of passages a file read adds, after the ingestion step has reused any vector the index holds for the
    same text; ``embedder`` projects memories.
    """
    if file_probe.path_exists(candidate_path):
        raise ValueError('a ledger candidate starts as a fresh copy, and this candidate already exists')
    bundle = identity.stage_embedder_bundle(root_config.embedder_model)
    geometry = identity.passage_geometry_for_config(root_config, embedder_bundle_path=bundle)
    contract = identity.semantic_contract_for_workspaces(
        root_config, (workspace.config for workspace in workspaces if workspace.config is not None),
        geometry=geometry, embedder_bundle_path=bundle)
    embedded = _Counted(embed)
    with ExitStack() as stack:
        git_state = stack.enter_context(closing(GitState()))
        serving, _reusable = pipeline._open_serving(serving_path, reuse_inference_artifacts=True, connections=stack)
        refusal = _copy_refusal(serving, serving_path, contract, geometry, target_encryption_key)
        if refusal is not None:
            raise NotSameLayout(refusal)
        # Taken before any file is read, so an edit made while the build runs is newer than the candidate.
        watermark = metadata.IndexWatermark.now()
        conn, _seeded = pipeline._open_candidate(candidate_path, serving, serving_path, may_seed=True,
                                                 target_encryption_key=target_encryption_key, connections=stack)
        chunk_projection.init_schema(conn, embed_dim=contract.embedder_dim)
        state.initialize_ledger_build_state(conn, contract=contract,
                                            basis_sha256=ledger_basis(serving_path, contract, workspaces),
                                            build_id=uuid4().hex, started_at=_utc_text())
        outcomes, looks = {}, {}
        for workspace in workspaces:
            outcomes[workspace.workspace_id], look = _bring_up_to_date(conn, workspace, embed=embedded, now=now)
            if look is not None:
                looks[workspace.workspace_id] = look
        _verify_ledger(conn, serving, workspaces, outcomes, looks)
        state.complete_stage(conn, stage='rows', item_ids=state.corpus_membership(conn), completed_at=_utc_text(),
                             ordered_unique=True)
        conn.commit()
        # The copy can hold a passage without a vector, as an older update could leave one: it is embedded here as
        # in a full build, and the stage then requires one vector per passage.
        repaired = vectors.embed_missing_vectors(conn, embedder, batch_size=embedders.EMBED_BATCH_SIZE)
        run = pipeline._CandidateRun(
            root_config=root_config,
            # Only a workspace brought up to date changes the source metadata the copy holds for it.
            workspaces=tuple(pipeline.PreparedWorkspace(workspace.entry, workspace.config) for workspace in workspaces
                             if outcomes[workspace.workspace_id] == 'settled'),
            contract=contract, geometry=geometry, metrics=BuildMetrics(), git_state=git_state, conn=conn,
            serving=serving, watermark=watermark, reuse_inference_artifacts=True, yield_to_manual_priority=False,
        )
        memory = pipeline._project_candidate_memories(run, embedder)
        result = pipeline._Embedded(embedder, embedded.count + repaired.embedded, embedded.seconds)
        pipeline._seal_candidate(run, finalize=True, memory=memory, embedded=result, decision=None, parser_rules=False)
        return {**pipeline._candidate_result(run, memory=memory, embedded=result), 'outcomes': outcomes}


class _Counted:
    """The build's ``embed``, counting the passages it embeds and the time it takes."""

    def __init__(self, embed: Callable[[list[dict]], dict[str, bytes]]):
        self.embed, self.count, self.seconds = embed, 0, 0.0

    def __call__(self, chunks: list[dict]) -> dict[str, bytes]:
        started = time.perf_counter()
        vectors = self.embed(chunks)
        self.seconds += time.perf_counter() - started
        self.count += len(chunks)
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
    """The last look a settled workspace's build took: what its rows are checked against before the seal."""

    survey: object
    result: sweep.SweepResult


def _bring_up_to_date(conn, workspace: CandidateWorkspace, *, embed, now: datetime) -> tuple[str, _Look | None]:
    """Bring one workspace's rows in the candidate up to its files and return its last look, or say why they are
    carried as the copy holds them: ``settled``, ``unavailable`` or ``policy deferred``."""
    if not _available(workspace):
        return 'unavailable', None
    sources = sweep.workspace_sources(workspace.policy)
    policy_sha256 = workspace.policy.policy_hash
    surveys = []

    def survey():
        surveys[:] = [workspace.survey()]
        return surveys[0]

    if sweep.needs_policy_pass(conn, workspace.workspace_id, policy_sha256):
        passed = sweep.apply_policy(conn, workspace.workspace_id, workspace.root, survey,
                                    policy_sha256=policy_sha256, sources=sources, now=now)
        if not passed.applied:
            # Its files wait for a policy pass, and the ingestion step reads none of them before it.
            return 'policy deferred', None
    result = sweep.settle_candidate(workspace.config, conn, workspace.workspace_id, workspace.root,
                                    survey_for=survey, sources=sources, policy_sha256=policy_sha256,
                                    ignore_rules=workspace.ignore_rules(), embed=embed, now=now)
    return 'settled', _Look(surveys[0], result)


def _verify_ledger(conn, serving, workspaces: tuple[CandidateWorkspace, ...], outcomes: dict[str, str],
                   looks: dict[str, _Look]) -> None:
    """Check the candidate's file ledger against what the build saw, before the seal binds it.

    A workspace brought up to date holds a row for every file its last look selected, under the owner that look
    chose, and no row the look does not account for. A workspace the build kept as the copy held it holds the
    predecessor's rows unchanged. In every workspace, each file's passages are as many as its row records.
    """
    by_id = {workspace.workspace_id: workspace for workspace in workspaces}
    faults = [fault for workspace_id, look in looks.items() for fault in _settled_faults(conn, by_id[workspace_id], look)]
    kept = (_workspace_ids(serving) | set(outcomes)) - set(looks)
    for workspace_id in sorted(kept):
        owed = by_id[workspace_id].policy.policy_hash if outcomes.get(workspace_id) == 'policy deferred' else None
        faults += _kept_faults(conn, serving, workspace_id, owed)
    faults += _passage_faults(conn)
    if faults:
        more = f' (and {len(faults) - 5} more)' if len(faults) > 5 else ''
        raise state.BuildStateIntegrityError(
            f'candidate file ledger disagrees with what the build saw: {"; ".join(faults[:5])}{more}')


def _settled_faults(conn, workspace: CandidateWorkspace, look: _Look) -> list[str]:
    workspace_id, survey = workspace.workspace_id, look.survey
    faults = []
    record = file_ledger.read_workspace(conn, workspace_id)
    if record is None or record.policy_sha256 != workspace.policy.policy_hash or record.policy_owed is not None:
        faults.append(f'{workspace_id} does not record the policy the build applied')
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
                and not _under(key, survey.unlisted):
            faults.append(f'{workspace_id}: {key} has a row but is neither selected nor owed a loss')
    return faults


def _under(key: str, folders) -> bool:
    return any(folder == '.' or key == folder or key.startswith(f'{folder}/') for folder in folders)


def _kept_faults(conn, serving, workspace_id: str, owed: str | None) -> list[str]:
    faults = []
    rows_before = [item for item in file_ledger.membership(serving, workspace_id) if item.startswith('file:')]
    rows_after = [item for item in file_ledger.membership(conn, workspace_id) if item.startswith('file:')]
    if rows_before != rows_after:
        faults.append(f'{workspace_id} was kept as the copy held it, but its rows changed')
    before, after = file_ledger.read_workspace(serving, workspace_id), file_ledger.read_workspace(conn, workspace_id)
    if owed is None:
        if after != before:
            faults.append(f'{workspace_id} was kept as the copy held it, but its record changed')
    elif after is None or after.policy_owed != owed or after.policy_sha256 != (before and before.policy_sha256):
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


def _workspace_ids(conn) -> set[str]:
    return {str(row[0]) for row in conn.execute(
        'SELECT workspace_id FROM ledger_workspaces UNION SELECT workspace_id FROM ledger_files')}


def _utc_text() -> str:
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


__all__ = ['CandidateWorkspace', 'NotSameLayout', 'build_ledger_candidate', 'ledger_basis']
