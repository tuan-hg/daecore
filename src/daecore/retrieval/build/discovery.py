"""Which files each declared source matches: the discovery inventory, the frozen source
plan, collection and preimage checks, and the declared-source data-loss guard."""
from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

from daecore import file_probe, term
from daecore.config import Config
from daecore.parsers import expand_paths


class DiscoveryInputsChangedError(RuntimeError):
    """Discovery inputs changed after admission and before publication."""


class DiscoveryInputsDriftedError(DiscoveryInputsChangedError):
    """Admitted inputs drifted on disk while the build ran.

    Pure drift, distinct from an integrity failure: the built artifact was
    parsed exclusively from the frozen admission snapshot, so it contains only
    vetted content and is safe to publish — the changed files are merely
    absent from it. Publication-time callers may treat this as a note rather
    than a discard; a snapshot that is unavailable, incomplete, or
    unrevalidatable stays the base class and remains fail-closed.
    """


class DiscoveryPolicyDriftError(DiscoveryInputsChangedError):
    """A workspace's admission receipt was decided under another admission policy.

    Its prototype, embedder or student identity differs from the runtime's, as
    after an update that brings other inference libraries. Admitting one file
    again cannot repair that; the whole workspace needs admission under the
    current policy. ``drifted`` maps each differing identity to its receipt and
    current values.
    """

    def __init__(self, drifted: dict[str, tuple[str | None, str | None]]):
        self.drifted = dict(drifted)
        changes = '; '.join(
            f'{name} {_identity_change(receipt, current)}'
            for name, (receipt, current) in self.drifted.items()
        )
        super().__init__(
            f'discovery admission policy differs from the workspace receipt ({changes}); '
            'the workspace needs admission again'
        )


def current_admission_identities(embedder_model: str) -> dict[str, str | None]:
    """This runtime's prototype, embedder and student identities, as single-file admission stamps them.

    No model loads: the identities come from package metadata and shipped artifacts.
    """
    from daecore.admission.identity import admission_embedder_fingerprint
    from daecore.admission.prototypes import prototype_fingerprint
    from daecore.admission.student import load_student_model

    embedder = admission_embedder_fingerprint(embedder_model)
    try:
        student = str(load_student_model().fingerprint)
    except Exception:  # noqa: BLE001 - admission stamps no student when it cannot load one
        student = None
    return {'prototype': prototype_fingerprint(embedder), 'embedder': embedder, 'student': student}


def admission_identity_drift(report, embedder_model: str) -> dict[str, tuple[str | None, str | None]]:
    """The admission identities in which ``report`` differs from this runtime's, as (receipt, current).

    Empty when the receipt was decided under the current policy.
    """
    drifted = {}
    for name, current in current_admission_identities(embedder_model).items():
        receipt = getattr(report, f'{name}_fingerprint')
        if receipt != current:
            drifted[name] = (receipt, current)
    return drifted


def _identity_change(receipt: str | None, current: str | None) -> str:
    """The first ``|`` component that differs between two identities, shortened for a log line."""
    def shorten(text: str) -> str:
        return text if len(text) <= 40 else text[:37] + '...'

    receipt_parts = str(receipt).split('|')
    current_parts = str(current).split('|')
    for old, new in zip(receipt_parts, current_parts, strict=False):
        if old != new:
            return f'{shorten(old)} -> {shorten(new)}'
    return f'{len(receipt_parts)} -> {len(current_parts)} components'


def ws_discovery_inventory_key(workspace_id: str) -> str:
    return f'workspace_discovery_inventory:{workspace_id}'


def discovery_candidate_inventory(config: Config) -> dict:
    """Return a fresh content-addressed candidate inventory."""
    from daecore.admission.discovery import capture_discovery_inventory
    from daecore.ignore_policy import WorkspaceIgnore

    return _discovery_inventory_payload(
        capture_discovery_inventory(
            Path(config.repo_root),
            ignore_rules=WorkspaceIgnore(
                Path(config.repo_root), tuple(getattr(config, 'ignore_patterns', ())),
            ),
            policy_hash=getattr(config, 'policy_hash', None),
        ),
    )


def discovery_inventory_drift(config: Config, stored_inventory: str | None) -> str | None:
    """Why the live discovery candidates differ from a generation's stored inventory, or None.

    The stored inventory is the exact candidate set build-time admission saw.
    Content hashes decide, so added, removed and edited candidates count
    whatever their modification times. The candidates are captured before
    admission's model stage, so stable rejected inputs stay current and no
    model loads. A workspace without discovery cascade has nothing to compare.
    """
    if not bool(getattr(getattr(config, 'discovery', None), 'cascade', False)):
        return None
    try:
        stored = json.loads(stored_inventory) if stored_inventory else None
    except (TypeError, ValueError):
        stored = None
    if (
        not isinstance(stored, dict)
        or stored.get('complete') is not True
        or not isinstance(stored.get('candidates'), list)
    ):
        return 'workspace discovery candidate inventory is unavailable'
    try:
        current = discovery_candidate_inventory(config)
    except Exception as exc:  # noqa: BLE001 - uncertainty requires refresh
        return (
            'workspace discovery candidate inventory could not be revalidated: '
            f'{term.reason(exc)}'
        )
    if current.get('ignore_sha256') != stored.get('ignore_sha256'):
        return 'workspace ignore policy changed after indexing'
    if current.get('ignore_files') != stored.get('ignore_files'):
        return 'workspace ignore files changed after indexing'
    if (
        current.get('complete') is not True
        or not isinstance(current.get('candidates'), list)
    ):
        return 'workspace discovery candidate inventory could not be proven complete'
    try:
        stored_candidates = {
            str(item['path']): str(item['sha256'])
            for item in stored['candidates']
        }
        current_candidates = {
            str(item['path']): str(item['sha256'])
            for item in current['candidates']
        }
    except (KeyError, TypeError, ValueError):
        return 'workspace discovery candidate inventory is unavailable'
    added = current_candidates.keys() - stored_candidates.keys()
    removed = stored_candidates.keys() - current_candidates.keys()
    content_changed = sum(
        stored_candidates[path] != current_candidates[path]
        for path in stored_candidates.keys() & current_candidates.keys()
    )
    if added or removed or content_changed:
        detail = f'added={len(added)}, removed={len(removed)}'
        if content_changed:
            detail += f', content={content_changed}'
        return f'workspace discovery candidate inventory changed ({detail})'
    return None


def _discovery_inventory_payload(snapshot) -> dict:
    """Serialize an immutable admission snapshot for index metadata."""
    return {
        'complete': bool(snapshot.complete),
        'candidates': [
            {'path': item.rel_path, 'sha256': item.sha256}
            for item in snapshot.candidates
        ],
        'ignore_sha256': snapshot.ignore_sha256,
        'ignore_files': _ignore_files_payload(snapshot),
        'directories_seen': int(snapshot.directories_seen),
        'files_seen': int(snapshot.files_seen),
        **({'error': snapshot.error} if snapshot.error else {}),
    }


def _ignore_files_payload(snapshot) -> list[list]:
    return [[path, in_tree, digest] for path, in_tree, digest in snapshot.ignore_files]


def ignore_files_drift(inventory) -> dict[str, tuple[str | None, str | None]]:
    """The recorded ignore files whose content differs now, as (receipt, current) digests.

    Only files the receipt lists are read, so the check stays cheap; a
    `.gitignore` added to a folder that had none is found by the next full
    discovery walk instead.
    """
    from daecore.ignore_policy import ignore_file_digest

    drifted = {}
    for path, in_tree, recorded in getattr(inventory, 'ignore_files', ()):
        current = ignore_file_digest(Path(path), in_tree=in_tree)
        if current != recorded:
            drifted[f'ignore file {path}'] = (recorded, current)
    return drifted


def discovery_inventory_identity_payload(snapshot) -> dict:
    """Serialize only facts that identify admission's candidate snapshot."""

    return {
        'complete': bool(snapshot.complete),
        'candidates': [
            {'path': item.rel_path, 'sha256': item.sha256}
            for item in snapshot.candidates
        ],
        'ignore_sha256': snapshot.ignore_sha256,
        'ignore_files': _ignore_files_payload(snapshot),
        **({'error': snapshot.error} if snapshot.error else {}),
    }


def _frozen_discovery_inventory(config: Config) -> dict:
    """Return admission's frozen snapshot, or an explicit incomplete receipt."""
    frozen = getattr(config, 'discovery_inventory', None)
    if frozen is None:
        return {
            'complete': False,
            'candidates': [],
            'ignore_sha256': None,
            'ignore_files': [],
            'directories_seen': 0,
            'files_seen': 0,
            'error': 'AdmissionSnapshotUnavailable',
        }
    return _discovery_inventory_payload(frozen)


def _workspace_declared_present(config: Config) -> bool:
    """True when the workspace's stanza declares sovereign sources.

    Declared presence is a property of the resolved config (source origin),
    never of any repository-local file: a `daecore.toml` in the workspace
    root is inert under the single configuration authority.
    """
    return any(source.origin != 'discovered' for source in config.sources)


def _workspace_discovery_eligible(config: Config) -> bool:
    """True when the discovery lane participates in this workspace's corpus."""
    return (not _workspace_declared_present(config)) or config.discovery.cascade


def require_complete_discovery_snapshot(config: Config):
    """Reject an authoritative admission receipt before expensive build work."""
    frozen = getattr(config, 'discovery_inventory', None)
    if frozen is None:
        if getattr(config, 'discovery_snapshot_required', False):
            raise DiscoveryInputsChangedError(
                'workspace discovery admission snapshot is unavailable; retry the build'
            )
        return None
    if not frozen.complete:
        cause = f' ({frozen.error})' if frozen.error else ''
        raise DiscoveryInputsChangedError(
            'workspace discovery admission snapshot is incomplete'
            f'{cause}; retry the build'
        )
    return frozen


def validated_discovery_inventory(config: Config) -> dict:
    """Revalidate and return the exact snapshot admission evaluated.

    The fresh walk is only a publication guard.  Its result is never persisted
    in place of the admission snapshot: if any path, content hash, ignore file,
    or completeness state differs, the build is discarded.
    """
    frozen = require_complete_discovery_snapshot(config)
    if frozen is None:
        return _frozen_discovery_inventory(config)
    from daecore.admission.discovery import capture_discovery_inventory
    from daecore.ignore_policy import WorkspaceIgnore

    current = capture_discovery_inventory(
        Path(config.repo_root),
        ignore_rules=WorkspaceIgnore(
            Path(config.repo_root), tuple(getattr(config, 'ignore_patterns', ())),
        ),
        policy_hash=getattr(config, 'policy_hash', None),
    )
    if current != frozen:
        raise DiscoveryInputsDriftedError(
            'workspace discovery inputs changed after admission; retry the build'
        )
    return _discovery_inventory_payload(frozen)


def _pin_build_authority_revision(config: Config, registry) -> Config:
    """Pin the corpus plane represented by the build's registry snapshot.

    Intake may commit a registry+authority transaction after a caller loaded
    its process config but before it enters the build core.  Re-resolving the
    corpus plane here makes that already-committed snapshot the build preimage
    while preserving the caller's process-stable and hard-geometry settings.
    Synthetic configs carry no configuration geometry identity and stay untouched.
    """
    if getattr(config, 'authority_geometry_hash', None) is None:
        return config

    from daecore.config import (
        config_from_authority,
        load_authority,
        project_corpus_plane,
        validate_authority_document,
    )

    doc = load_authority('exact')
    validate_authority_document(doc, registry)
    requested = config_from_authority(doc, registry=registry)
    return project_corpus_plane(config, requested)


def config_revision_gate(
    resolved_configs,
    *,
    root_config=None,
    registry=None,
) -> str | None:
    """Pre-flip recheck of the configuration-authority revision.

    Every build pins the corpus-policy hash each workspace resolved under.
    Immediately before the pointer flip the live authority document must
    still be valid and still produce the same hash for every built
    workspace; otherwise the candidate is withheld (its reusable work stays
    on disk exactly like a pre-flip interruption) and the daemon's observer
    converges on the newest revision. Serving continues on the prior
    generation throughout. Returns the neutral withhold reason, or ``None``
    to publish. A synthetic root config contributes no full authority
    signature, but resolved workspace policy hashes and the supplied registry
    snapshot still participate.
    """
    from daecore.config import (
        AuthorityConfigError,
        config_from_authority,
        load_authority,
        validate_authority_document,
        workspace_policy_hash,
    )
    from daecore.observability.event_log import append_reindex_event

    resolved_configs = tuple(resolved_configs)
    participating = [
        cfg for cfg in resolved_configs
        if getattr(cfg, 'policy_hash', None) is not None
        and getattr(cfg, 'workspace_id', None)
    ]
    pinned_geometry = getattr(root_config, 'authority_geometry_hash', None)
    if not participating and pinned_geometry is None:
        return None
    try:
        doc = load_authority('exact')
        from daecore.workspace.registry import load_registry

        current_registry = load_registry()
        validate_authority_document(doc, current_registry)
        current_config = config_from_authority(doc, registry=current_registry)
    except (AuthorityConfigError, OSError, ValueError):
        append_reindex_event(
            'config_publication_withheld', 'warn',
            scope='*',
            reason='global-config-invalid',
        )
        return 'global-config-invalid'
    if (
        registry is not None
        and current_registry.signature() != registry.signature()
    ):
        append_reindex_event(
            'config_publication_withheld', 'warn',
            scope='*',
            reason='config-revision-advanced',
        )
        return 'config-revision-advanced'
    pinned_signature = getattr(root_config, 'registry_signature', None)
    if (
        pinned_geometry is not None
        and pinned_signature is not None
        and current_config.registry_signature != pinned_signature
    ):
        append_reindex_event(
            'config_publication_withheld', 'warn',
            scope='*',
            reason='config-revision-advanced',
        )
        return 'config-revision-advanced'
    if registry is not None:
        for cfg in resolved_configs:
            if not getattr(cfg, 'workspace_id', None):
                continue
            sampled = registry.get(cfg.workspace_id)
            current_entry = current_registry.get(cfg.workspace_id)
            if (sampled != current_entry or current_entry is None
                    or current_entry.disabled
                    or current_entry.availability not in {'available', 'catchup'}):
                append_reindex_event('config_publication_withheld', 'warn',
                                     scope=cfg.workspace_id, reason='workspace-availability-changed')
                return 'workspace-availability-changed'
    for cfg in participating:
        workspace_id = str(cfg.workspace_id)
        try:
            current = workspace_policy_hash(doc, workspace_id)
        except AuthorityConfigError:
            current = None
        if current != cfg.policy_hash:
            append_reindex_event(
                'config_publication_withheld', 'warn',
                scope=workspace_id,
                reason='config-revision-advanced',
            )
            return 'config-revision-advanced'
    return None


def paths_for_source(config: Config, source) -> Iterable[Path]:
    """Expand a declared source or the exact admitted members of discovery."""
    from daecore.filesystem_walk import logical_relative_path

    paths = expand_paths(getattr(source, 'path', None), getattr(source, 'path_glob', None),
                         getattr(source, 'glob', None), bool(getattr(source, 'recursive', False)),
                         config.repo_root, exclude_globs=getattr(source, 'exclude_globs', ()))
    if getattr(source, 'origin', 'declared') != 'discovered':
        return paths
    report = getattr(config, 'admission_report', None)
    if report is None:
        raise DiscoveryInputsChangedError('discovered source has no admission receipt')
    admitted = {os.path.normcase(path) for path in report.admitted_paths}
    return [path for path in paths
            if os.path.normcase(logical_relative_path(path, config.repo_root)) in admitted]


def freeze_build_source_plan(config: Config) -> Config:
    """Freeze exact per-source path membership and any non-walker bytes."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None or snapshot_store.has_source_plan:
        return config
    paths_by_source = {
        source.name: tuple(paths_for_source(config, source))
        for source in config.sources
    }
    snapshot_store.freeze_source_plan(config.repo_root, paths_by_source)
    return config


def validated_source_snapshots(config: Config) -> None:
    """Refuse a build whose frozen copies changed; later edits to the live files are drift."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None:
        return
    try:
        snapshot_store.validate_snapshots()
    except OSError as exc:
        raise DiscoveryInputsChangedError('workspace source snapshot changed; retry the build') from exc


def validated_build_source_plan(config: Config) -> None:
    """Refuse when current source membership or bytes differ from resolution."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None:
        return
    from daecore.admission.discovery import CandidateFingerprint
    from daecore.file_read import FileChangedError
    from daecore.input_budget import CaptureBudget
    from daecore.source_capture import capture_source

    validated_source_snapshots(config)
    budget = CaptureBudget()
    try:
        current_paths = tuple(sorted(set(collect_source_files(config))))
        current = tuple(sorted(
            (
                CandidateFingerprint(
                    rel_path=snapshot_store.source_key(config.repo_root, path),
                    sha256=capture_source(path, root=config.repo_root, budget=budget).sha256,
                )
                for path in current_paths
            ),
            key=lambda item: item.rel_path,
        ))
    except (FileChangedError, FileNotFoundError):
        current = None  # A source still changing, or removed, has drifted.
    except (OSError, ValueError) as exc:
        raise DiscoveryInputsChangedError(
            'workspace source plan could not be revalidated; retry the build'
        ) from exc
    if current != snapshot_store.source_inventory:
        raise DiscoveryInputsDriftedError(
            'workspace source membership or content changed after resolution; '
            'retry the build'
        )


def release_discovery_content_snapshot(config: Config) -> Config:
    """Delete transient candidate copies while retaining one-shot metadata."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None:
        return config
    snapshot_store.close()
    return config


def collect_source_files(config: Config) -> list[Path]:
    """All resolved file paths backing the configured sources."""
    out: list[Path] = []
    for source in config.sources:
        for src in paths_for_source(config, source):
            if file_probe.path_is_file(src):
                out.append(src.resolve())
    return out


class EmptyRebuildError(RuntimeError):
    """Raised when a rebuild would produce zero chunks against an existing
    non-empty index. The atomic-rebuild restore path will reinstate the
    prior index from the snapshot. Set `DAECORE_ALLOW_EMPTY_REBUILD=1` to
    explicitly proceed (e.g. when intentionally clearing an index).
    """


def _read_source_counts(conn) -> dict[str, dict[str, int]]:
    """Per-workspace, per-source CORPUS chunk counts from an open index conn.

    `{workspace_id: {source_name: count}}`, restricted to corpus rows
    (`memory_id IS NULL`) so a memory projection carrying an origin
    `workspace_id` never inflates a source's count. Read BEFORE a rebuild's
    reset/delete so the per-source data-loss guard can compare "rows this
    source previously contributed" against "files it resolves to now".
    Returns {} on any read failure — the guard then simply cannot fire
    (a missing prior signal must never itself block a build).
    """
    try:
        rows = conn.execute(
            'SELECT workspace_id, source, COUNT(*) AS n FROM chunks '
            'WHERE memory_id IS NULL GROUP BY workspace_id, source'
        ).fetchall()
    except Exception:  # noqa: BLE001 — a prior-count read failure disables the
        # guard, never blocks the build.
        return {}
    out: dict[str, dict[str, int]] = {}
    for row in rows:
        wsid = (row['workspace_id'] if hasattr(row, 'keys') else row[0]) or ''
        name = (row['source'] if hasattr(row, 'keys') else row[1]) or ''
        count = int(row['n'] if hasattr(row, 'keys') else row[2])
        out.setdefault(wsid, {})[name] = count
    return out


def _sources_matching_zero_files(cfg: Config) -> set[str]:
    """Names of `cfg.sources` whose path/glob currently resolves to NO files.

    A moved directory, a typo'd glob, or a renamed file extension makes
    `expand_paths` return empty WITHOUT raising — the exact silent collapse a
    declared `[[sources]]` entry suffers when its content uses a suffix the
    discovery lane cannot re-admit (`.txt`, logs, code, YAML; discovery sweeps
    only `CONVENTION_DOCUMENT_SUFFIXES`). Surfaced so the
    per-source data-loss guard can refuse to delete a previously-indexed
    source's rows when its glob has silently gone empty.

    A resolution ERROR (not an empty match) is treated as NON-zero: the real
    chunk-collection pass surfaces it, and the guard must not false-trip on a
    transiently unreadable path.
    """
    zero: set[str] = set()
    snapshot_store = getattr(cfg, 'discovery_content_snapshot_store', None)
    for source in cfg.sources:
        try:
            if snapshot_store is not None and snapshot_store.has_source_plan:
                # The data-loss gate belongs to the admitted build revision.
                # A source removed after admission is publication drift, not a
                # retroactive zero-match that may void hours of frozen work.
                has_file = bool(
                    snapshot_store.planned_source_paths(
                        cfg.repo_root,
                        source.name,
                    )
                )
            else:
                has_file = any(
                    file_probe.path_is_file(p) for p in paths_for_source(cfg, source)
                )
        except Exception:  # noqa: BLE001 — a resolution error is not a zero-match.
            has_file = True
        if not has_file:
            zero.add(source.name)
    return zero


def _guard_declared_source_data_loss(
    cfg: Config,
    prev_counts_by_source: dict[str, int],
    *,
    workspace_id: str,
    allow_empty: bool,
    other_chunk_count: int,
) -> None:
    """Fail-CLOSED per-source data-loss guard (finer-grained sibling of the
    whole-index empty-rebuild guard).

    THE GAP THIS CLOSES: under two-lane hybrid discovery, a declared source
    over content discovery does not sweep (`docs/**/*.txt`, code, YAML) can silently
    collapse to zero matches (dir rename / glob typo) while a stray README
    keeps the discovery lane — and therefore the WHOLE workspace — non-empty.
    The whole-index empty guard keys off total-zero, so it never fires; the
    rebuild's delete-before-reinsert then wipes every row that source
    contributed, and the discovery lane cannot re-admit those suffixes
    (it sweeps only `CONVENTION_DOCUMENT_SUFFIXES`). Result: indexed knowledge gone,
    no error, no warning.

    Polarity note: the admission cascade fails OPEN (uncertain → admit + flag)
    to avoid MISSING new knowledge; this rebuild guard fails CLOSED to avoid
    DESTROYING already-indexed knowledge. Both protect knowledge — keep them
    distinct. The operator override is the SAME `DAECORE_ALLOW_EMPTY_REBUILD`
    the whole-index guard already uses.

    ALWAYS warns (stderr) for every zero-matching source — even on a first
    build with nothing yet to lose — so the operator SEES a source that
    silently matched nothing (the Lane-B declared-source-zero review control).
    REFUSES (raises `EmptyRebuildError`) only when a zero-matching source
    PREVIOUSLY contributed indexed rows, unless `allow_empty` is set (then it
    warns that the drop is proceeding). `other_chunk_count` is how many chunks
    the workspace still resolves from OTHER sources — surfaced so the operator
    sees exactly how the collapse stayed masked.
    """
    zero_names = _sources_matching_zero_files(cfg)
    if not zero_names:
        return
    collapsed = sorted(
        (name, prev_counts_by_source.get(name, 0))
        for name in zero_names
        if prev_counts_by_source.get(name, 0) > 0
    )
    for name in sorted(zero_names):
        prev = prev_counts_by_source.get(name, 0)
        prev_note = (
            f' (previously contributed {term.count(prev, "indexed chunk")})' if prev else ''
        )
        term.step(
            'warn',
            'Declared source matched no files',
            detail=(
                f'{name!r} in workspace {workspace_id!r}{prev_note}; '
                f'other sources still provide {term.count(other_chunk_count, "chunk")}'
            ),
            stream=sys.stderr,
        )
    if not collapsed:
        return
    names = ", ".join(f"{n!r} ({term.count(c, 'chunk')})" for n, c in collapsed)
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
        return
    raise EmptyRebuildError(
        f"declared source(s) in workspace {workspace_id!r} now match 0 files "
        f"but previously contributed indexed rows: {names}. Refusing to "
        f"silently drop that content — the discovery lane cannot re-admit "
        f"non-markdown suffixes, so the whole-index empty guard does not catch "
        f"this. Check the source path/glob for a moved directory or a typo. "
        f"Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force the drop."
    )
