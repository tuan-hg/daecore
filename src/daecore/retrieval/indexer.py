"""Daecore indexer — build/refresh the SQLite + sqlite-vec index from a Config.

Resolves workspace sources from the installation configuration authority,
dispatches each to the universal parser,
embeds with the release-managed fastembed bundle, and writes to SQLite via
storage.py.
Content-hash caching: chunks whose id (sha256(content + path + section))
already produced an embedding under the current model are reused verbatim.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import stat
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from daecore import envconf, storage, term
from daecore.config import Config
from daecore.filesystem_walk import logical_relative_path, resolved_logical_path
from daecore.inference import residency
from daecore.inference.accelerator import probe_memory_snapshot
from daecore.inference.providers import (
    _embedder_providers,
)
from daecore.inference.providers import (
    query_path_providers as query_path_providers,
)
from daecore.inference.providers import (
    rerank_providers as rerank_providers,
)
from daecore.observability import profile_io as _profile_io
from daecore.parsers import expand_paths
from daecore.retrieval.ingest_governor import (
    _default_ram_pct_fn,  # noqa: F401 — patched via indexer
    _ingest_ram_cap_pct,  # noqa: F401 — resolved via indexer
    _IngestRamGovernor,
)
from daecore.retrieval.recall_policy import (
    FACET_SOURCE_CONTENT_TYPE as _FACET_SOURCE_CONTENT_TYPE,
)
from daecore.retrieval.recall_policy import (
    TRAP_BASE_SHAPES as _TRAP_BASE_SHAPES,
)
from daecore.retrieval.workspace_resolution import (
    _autodetect_workspace_config,  # noqa: F401 — patched/called via indexer
    _discovery_lane_report,  # noqa: F401 — resolved via indexer
    _merge_discovery_lane,  # noqa: F401 — resolved via indexer
    _resolve_workspace_config,
    _sources_from_admission_report,
    _sources_to_manifest_data,
    _workspace_config_from_manifest,  # noqa: F401 — called via indexer
    _workspace_manifest_payload,
    _ws_source_manifest_key,
)
from daecore.storage.schema import canonical_json
from daecore.term import Progress
from daecore.term import task as _term_task

# Reverses `parsers.builtin._build_section_chunks`'s `(part N/M)` split so the
# facet classifier can operate on a whole logical section instead of a fragment.
_PART_SUFFIX_RE = re.compile(r'\s*\(part \d+/\d+\)\s*$')
_BARE_PART_RE = re.compile(r'^part \d+/\d+$')

_DISCOVERY_INVENTORY_SCHEMA = 2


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


def _ws_discovery_inventory_key(workspace_id: str) -> str:
    return f'workspace_discovery_inventory:{workspace_id}'


def _discovery_candidate_inventory(config: Config) -> dict:
    """Return a fresh content-addressed candidate inventory."""
    from daecore.admission.ignore_policy import compiled_patterns_cached
    from daecore.auto_init.walker import capture_discovery_inventory

    return _discovery_inventory_payload(
        capture_discovery_inventory(
            Path(config.repo_root),
            ignore_rules=compiled_patterns_cached(
                tuple(getattr(config, 'ignore_patterns', ()))
            ),
            policy_hash=getattr(config, 'policy_hash', None),
        ),
    )


def _discovery_inventory_payload(snapshot) -> dict:
    """Serialize an immutable admission snapshot for index metadata."""
    return {
        'schema_version': _DISCOVERY_INVENTORY_SCHEMA,
        'complete': bool(snapshot.complete),
        'candidates': [
            {'path': item.rel_path, 'sha256': item.sha256}
            for item in snapshot.candidates
        ],
        'ignore_sha256': snapshot.ignore_sha256,
        'directories_seen': int(snapshot.directories_seen),
        'files_seen': int(snapshot.files_seen),
        **({'error': snapshot.error} if snapshot.error else {}),
    }


def _discovery_inventory_identity_payload(snapshot) -> dict:
    """Serialize only facts that identify admission's candidate snapshot."""

    return {
        'schema_version': _DISCOVERY_INVENTORY_SCHEMA,
        'complete': bool(snapshot.complete),
        'candidates': [
            {'path': item.rel_path, 'sha256': item.sha256}
            for item in snapshot.candidates
        ],
        'ignore_sha256': snapshot.ignore_sha256,
        **({'error': snapshot.error} if snapshot.error else {}),
    }


def _frozen_discovery_inventory(config: Config) -> dict:
    """Return admission's frozen snapshot, or an explicit incomplete receipt."""
    frozen = getattr(config, 'discovery_inventory', None)
    if frozen is None:
        return {
            'schema_version': _DISCOVERY_INVENTORY_SCHEMA,
            'complete': False,
            'candidates': [],
            'ignore_sha256': None,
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


def _persist_workspace_source_metadata(
    conn,
    *,
    workspace_id: str,
    config: Config,
) -> None:
    """Replace one workspace's generation-pinned source metadata atomically."""

    manifest_key = _ws_source_manifest_key(workspace_id)
    inventory_key = _ws_discovery_inventory_key(workspace_id)
    storage.delete_meta(conn, manifest_key)
    storage.delete_meta(conn, inventory_key)
    report = config.admission_report
    storage.set_meta(
        conn,
        manifest_key,
        json.dumps(
            _workspace_manifest_payload(config.sources, report),
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    discovery_eligible = _workspace_discovery_eligible(config)
    if not discovery_eligible or report is None:
        return
    storage.set_meta(
        conn,
        inventory_key,
        json.dumps(
            _frozen_discovery_inventory(config),
            sort_keys=True,
            separators=(",", ":"),
        ),
    )


def _require_complete_discovery_snapshot(config: Config):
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


def _validated_discovery_inventory(config: Config) -> dict:
    """Revalidate and return the exact snapshot admission evaluated.

    The fresh walk is only a publication guard.  Its result is never persisted
    in place of the admission snapshot: if any path, content hash, ignore file,
    or completeness state differs, the build is discarded.
    """
    frozen = _require_complete_discovery_snapshot(config)
    if frozen is None:
        return _frozen_discovery_inventory(config)
    from daecore.admission.ignore_policy import compiled_patterns_cached
    from daecore.auto_init.walker import capture_discovery_inventory

    current = capture_discovery_inventory(
        Path(config.repo_root),
        ignore_rules=compiled_patterns_cached(
            tuple(getattr(config, 'ignore_patterns', ()))
        ),
        policy_hash=getattr(config, 'policy_hash', None),
    )
    if current != frozen:
        raise DiscoveryInputsDriftedError(
            'workspace discovery inputs changed after admission; retry the build'
        )
    return _discovery_inventory_payload(frozen)


def _publication_drift_notes(
    config: Config,
    *,
    inventory: bool = True,
) -> list[str]:
    """Publication-time census revalidation that treats pure drift as a note.

    The built generation was parsed only from the frozen admission snapshot,
    so drifted disk state never taints it; discarding here would keep serving
    a generation even further behind disk, and on a long build over active
    workspaces some file always changes. Drift therefore publishes with a
    note — the changed files belong to the next sync. Integrity failures
    (snapshot unavailable, incomplete, or unrevalidatable) still raise, and
    the caller discards the candidate generation.
    """
    notes: list[str] = []
    try:
        _validated_build_source_plan(config)
    except DiscoveryInputsDriftedError as exc:
        notes.append(str(exc))
    if inventory:
        try:
            _validated_discovery_inventory(config)
        except DiscoveryInputsDriftedError as exc:
            notes.append(str(exc))
    return notes


def _report_publication_drift(notes: list[str]) -> None:
    if not notes:
        return
    term.step(
        'warn',
        'workspace sources changed during refresh',
        detail=(
            f'{len(notes)} census change(s); publishing the admitted snapshot; '
            'changed files are picked up by the next sync'
        ),
        stream=sys.stderr,
    )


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

    from daecore.config.application import project_corpus_plane
    from daecore.config.authority import validate_authority_document
    from daecore.config.loader import (
        _config_from_authority,
        _load_authority_or_template,
    )

    doc = _load_authority_or_template()
    validate_authority_document(doc, registry)
    requested = _config_from_authority(doc, registry=registry)
    return project_corpus_plane(config, requested)


def _config_revision_gate(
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
    from daecore.config.authority import (
        AuthorityConfigError,
        validate_authority_document,
        workspace_policy_hash,
    )
    from daecore.config.loader import (
        _config_from_authority,
        _load_authority_or_template,
    )
    from daecore.observability.event_log import append_reindex_event

    participating = [
        cfg for cfg in resolved_configs
        if getattr(cfg, 'policy_hash', None) is not None
        and getattr(cfg, 'workspace_id', None)
    ]
    pinned_geometry = getattr(root_config, 'authority_geometry_hash', None)
    if not participating and pinned_geometry is None:
        return None
    try:
        doc = _load_authority_or_template()
        from daecore.workspace.registry import load_registry

        current_registry = load_registry()
        validate_authority_document(doc, current_registry)
        current_config = _config_from_authority(doc, registry=current_registry)
        current_geometry = current_config.authority_geometry_hash
    except (AuthorityConfigError, OSError, ValueError):
        append_reindex_event(
            'config_publication_withheld', 'warn',
            scope='*',
            reason='global-config-invalid',
        )
        return 'global-config-invalid'
    if (
        pinned_geometry is not None
        and current_geometry != pinned_geometry
    ):
        append_reindex_event(
            'config_publication_withheld', 'warn',
            scope='*',
            reason='hard-config-revision-advanced',
        )
        return 'hard-config-revision-advanced'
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


def group_logical_sections(chunks: list[dict]) -> list[list[dict]]:
    """Regroup `(part N/M)` chunk fragments of one section into a logical unit.

    `_build_section_chunks` splits a section body longer than MAX_SECTION_CHARS
    into `(part N/M)` fragment chunks that share one heading. The facet
    classifier should see the whole section, not each fragment, so this
    regroups the fragments; the caller classifies the concatenated group once
    and propagates the facet to every fragment.

    Each group's fragments are ordered by their `(part N/M)` number, NOT by
    input order. A full rebuild feeds chunks in parser order (already part
    order, so the sort is a no-op there), but a caller reading chunks back
    from the index gets rowid order — which diverges from part order after a
    partial-part delta re-insert (the changed part gets a new, higher rowid
    while the unchanged part keeps its old, lower one). Sorting here keeps
    reassembled section text identical regardless of how chunks were fed in.

    ONLY genuine multi-part splits reassemble. A chunk with no `section_path`
    (bullet entries, JSONL records, an unsplit preamble) is its own logical
    unit, keyed uniquely so distinct bullets are never merged — the
    `dated_entries` shape emits no section_path, so empty-base grouping would
    otherwise collapse a whole lessons.md into one unit. Returns groups in first-encounter order;
    each group is a non-empty list.
    """
    groups: dict[object, list[dict]] = {}
    order: list[object] = []
    for i, chunk in enumerate(chunks):
        sp = (chunk.get('section_path') or '').strip()
        if not sp:
            key: object = ('\x00solo', i)                       # no section → own unit
        elif _BARE_PART_RE.match(sp):
            key = (chunk.get('source_path'), '\x00preamble')    # no-heading split fragments
        else:
            key = (chunk.get('source_path'), _PART_SUFFIX_RE.sub('', sp))
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(chunk)
    return [
        sorted(groups[k], key=lambda c: _part_order_key(c.get('section_path')))
        for k in order
    ]


def _emit_embed_init(stage: str, dt_ms: float | None = None) -> None:
    """Embedder-init profile line; same dual-sink shape as `server._profile`.

    File sink always (durable trace for the next cold-start hang
    reproduction); stderr gated on `DAECORE_PROFILE_WARMUP=1`. Prefix
    `embed_init.` mirrors `rerank_init.` so traces grep apart cleanly.
    """
    if dt_ms is None:
        line = f"daecore profile: embed_init.{stage}"
    else:
        line = f"daecore profile: embed_init.{stage} {dt_ms:.1f}ms"
    _profile_io.profile_write(line)
    if bool(envconf.get('DAECORE_PROFILE_WARMUP')):
        from daecore.term import emit_line
        emit_line(line, stream=sys.stderr)

# Tunable for memory pressure. fastembed default is 256 — far too large for
# bge-large on 8-16GB Windows boxes. 32 fits comfortably in <2GB peak.
EMBED_BATCH_SIZE = int(envconf.get('DAECORE_EMBED_BATCH_SIZE'))
LAST_INDEX_DURATION_MS_META = 'last_index_duration_ms'

# Per-chunk ingest throughput telemetry (`daecore_meta.ingest_perf`), read by
# the doctor's `ingest-perf` check to catch silent throughput regressions
# (DirectML spilling to CPU, provider/driver fallback, governor throttling).
INGEST_PERF_META = 'ingest_perf'
# Segments smaller than this are dropped: ms/chunk over a handful of chunks is
# model-warmup noise, not throughput signal.
_INGEST_PERF_MIN_CHUNKS = 64


def _ingest_perf_sig(embedder_model: str, classifier=None) -> str:
    """Identity of the perf-relevant stack for `ingest_perf` telemetry:
    embedder, its sequence window, execution-provider kind, classifier
    artifact. The regression baseline resets whenever any of these change —
    slower ms/chunk under a NEW stack is a new baseline, not a regression."""
    # Filtered through the registry exclusions so the recorded stack matches
    # what embedding actually runs on — a sig that says 'cuda' while the int8
    # graph runs CPU would baseline the wrong stack.
    provs = _embed_providers_for_model(embedder_model) or []
    kind = 'dml' if 'DmlExecutionProvider' in provs else (
        'cuda' if 'CUDAExecutionProvider' in provs else 'cpu')
    clf_ver = str(getattr(classifier, 'version', None) or '-')
    return f'{embedder_model}|seq{_embedder_seq_len(embedder_model)}|{kind}|{clf_ver}'


def _record_ingest_perf(
    conn, sig: str, *,
    embed_ms: float | None = None, embed_n: int = 0,
    classify_ms: float | None = None, classify_n: int = 0,
) -> None:
    """Record per-chunk ingest throughput into `daecore_meta.ingest_perf` and
    fold the best-known values forward under the current stack signature. The
    doctor's `ingest-perf` check compares the last run against the best under
    the SAME signature; a changed signature resets the baseline. `*_ms` are
    per-chunk milliseconds; segments under `_INGEST_PERF_MIN_CHUNKS` chunks
    are dropped as warmup noise. Telemetry only: never raises into ingest."""
    try:
        rec_embed = embed_ms is not None and embed_n >= _INGEST_PERF_MIN_CHUNKS
        rec_cls = classify_ms is not None and classify_n >= _INGEST_PERF_MIN_CHUNKS
        if not (rec_embed or rec_cls):
            return
        try:
            prev = json.loads(storage.get_meta(conn, INGEST_PERF_META) or '{}')
        except ValueError:
            prev = {}
        if not isinstance(prev, dict) or prev.get('sig') != sig:
            prev = {'sig': sig}
        best = dict(prev.get('best') or {})
        last: dict = {}
        if rec_embed:
            last.update(embed_ms=round(embed_ms, 2), embed_n=embed_n)
            best['embed_ms'] = round(min(best.get('embed_ms', embed_ms), embed_ms), 2)
        if rec_cls:
            last.update(classify_ms=round(classify_ms, 2), classify_n=classify_n)
            best['classify_ms'] = round(
                min(best.get('classify_ms', classify_ms), classify_ms), 2,
            )
        prev.update(last=last, best=best, ts=int(time.time()))
        storage.set_meta(conn, INGEST_PERF_META, json.dumps(prev))
    except Exception:  # noqa: BLE001 — telemetry must never break an ingest
        pass


# A measured per-chunk ingest time is a regression when it runs this many times
# slower than the best under the same stack — the same factor the doctor's
# `ingest-perf` watchdog uses, so a coresident build only counts as "proven"
# when its throughput is within the range the operator would not be warned about.
_RESIDENCY_PERF_REGRESS_FACTOR = 3.0


def _coresident_perf_not_degraded(
    last_ms: float | None,
    best_ms: float | None,
    *,
    factor: float = _RESIDENCY_PERF_REGRESS_FACTOR,
) -> bool:
    """True when this build's measured per-chunk time is not a regression.

    A missing measurement (`last_ms is None`) cannot prove health, so it is
    never "not degraded"; a missing prior baseline (`best_ms is None`) means a
    real measurement is itself the proof. Otherwise health mirrors the doctor's
    ingest-perf watchdog: within `factor` x the recorded best."""
    if last_ms is None:
        return False
    if best_ms is None:
        return True
    return last_ms <= factor * best_ms


def _indexed_at_threshold(conn) -> float | None:
    """Return the most precise indexed-at timestamp available."""

    indexed_at_micro = storage.get_meta(conn, 'indexed_at_micro')
    indexed_at = storage.get_meta(conn, 'indexed_at')
    for raw in (indexed_at_micro, indexed_at):
        if not raw:
            continue
        try:
            return float(raw)
        except ValueError:
            continue
    return None


def _index_is_stale(config: Config) -> bool:
    """True if the on-disk index is older than its sources or its config.

    Two notions of staleness:
      1. Source file mtime newer than `indexed_at` → re-embed those.
      2. `Config.index_signature()` differs from the stored
         `daecore_meta.config_hash` → the index was built under a
         different config (different embedder, different sources,
         different parser_options) and is now structurally wrong.

    Returns False when the index file is missing — the caller (CLI or
    server) should treat that as a separate "first-build" case rather
    than a stale rebuild. Returns True conservatively on any read error
    so a corrupt index can't masquerade as fresh.

    A live WAL is not a read error. The served generation carries one for as
    long as a daemon runs, so the read takes the committed WAL snapshot; the
    forensic default would refuse it and every healthy index would report
    stale until the daemon stopped.
    """
    from daecore.storage.index_generations import resolve_index_path

    p = resolve_index_path(Path(config.index_path))
    if not p.exists():
        return False
    # Wrap the connection lifecycle in try/finally so an exception
    # between `open_db` and the `close` call doesn't leak the SQLite
    # handle. On Windows a leaked handle blocks the next index rebuild
    # because the file stays locked.
    conn = None
    try:
        conn = storage.open_db_readonly(str(config.index_path), allow_wal=True)
        index_epoch = _indexed_at_threshold(conn)
        stored_config_hash = storage.get_meta(conn, 'config_hash')
    except Exception:
        return True
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    if index_epoch is None:
        return True
    # Global multi-workspace indexes are keyed by the registry signature
    # (membership + embedder); single-repo indexes by the per-repo
    # index_signature(). The single-repo branch is unchanged.
    expected_hash = (
        config.registry_signature if config.is_global
        else config.index_signature()
    )
    if stored_config_hash != expected_hash:
        # Either an older index that pre-dates the config-hash field, or
        # genuine drift. Either way, rebuild — the cache layer reuses
        # embeddings for unchanged chunks, so the cost is bounded.
        if stored_config_hash is not None:
            term.step(
                'info',
                'index configuration changed',
                detail=(
                    f'{stored_config_hash} -> {expected_hash}; index marked stale'
                ),
                stream=sys.stderr,
            )
        return True
    for source in config.sources:
        for src in expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ):
            try:
                if src.is_file() and src.stat().st_mtime > index_epoch:
                    return True
            except OSError:
                continue
    return False


# Adaptive DML mode re-orders texts by length within a bounded window before
# batching: the inner tokenizer pads to the LONGEST-IN-BATCH (not the model
# window), so a batch of short texts pays attention cost for its own length
# only — but only if short texts actually land together. The window bounds
# result buffering (results scatter back to input order) and keeps caller
# progress bars live on huge inputs.
_DML_ADAPT_WINDOW = 256
# Conservative chars->tokens estimate for grouping/cap decisions. English BPE
# runs ~4 chars/token; dividing by 3 OVERESTIMATES token counts, which shrinks
# the batch — the safe direction (a group that underestimates its true longest
# sequence can spill to CPU; overestimating only costs a slightly smaller batch).
_DML_EST_CHARS_PER_TOKEN = 3.0


class _DmlBatchCapEmbedder:
    """Caps `.embed()` batch on DirectML so the attention FusedMatMul
    (batch x seq x seq) can't OOM the GPU. A DML OOM kills the ONNX session with
    no recovery, so the cap AVOIDS the OOM rather than retrying through a dead
    session. The cliff is sharp AND sequence-dependent: on an 8GB card at seq-512
    batch 16 runs clean while batch 24 spills nodes to CPU ~7x slower; the
    attention buffer grows with sequence length, so at seq-1024 the same card's
    clean ceiling drops to ~14 (batch 16 spills, measured ~3-8x slower). The cap
    is therefore set per VRAM tier AND scaled per sequence length (see
    `_auto_dml_embed_cap`).

    Two modes:
    - fixed (`cap_for_seq=None`): clamp the batch size to `cap` and delegate.
      The explicit `DAECORE_DML_EMBED_BATCH` pin, and the fallback when the
      inner tokenizer's padding could not be shape-quantized.
    - adaptive (`cap_for_seq` given): length-group texts within a bounded
      window and size each batch from ITS OWN estimated longest sequence, so
      short texts run at the seq-512 base cap instead of the model-window
      worst case AND pad only to their own length. Results scatter back to
      input order — callers zip positionally. Requires quantized padding
      (`_quantize_embedder_padding`): without it every group would present a
      new (batch, seq) shape and DirectML JIT-compiles kernels per shape,
      eating the win.

    Transparent — every other attribute delegates to the wrapped embedder;
    CPU/CUDA paths are never wrapped."""

    def __init__(self, inner, cap: int, *, seq_len: int | None = None,
                 cap_for_seq=None):
        self._inner = inner
        self._cap = cap
        self._seq_len = seq_len
        self._cap_for_seq = cap_for_seq

    def _est_seq(self, text: str) -> int:
        est = int(len(text or '') / _DML_EST_CHARS_PER_TOKEN) + 2
        hi = self._seq_len or est
        return max(8, min(hi, est))

    def embed(self, texts, batch_size: int = 64, parallel=None, *, input_role='passage'):
        if self._cap_for_seq is None:
            yield from self._inner.embed(
                texts, batch_size=min(batch_size, self._cap), parallel=parallel, input_role=input_role,
            )
            return
        if not isinstance(texts, list | tuple):
            texts = list(texts)
        for w0 in range(0, len(texts), _DML_ADAPT_WINDOW):
            window = texts[w0:w0 + _DML_ADAPT_WINDOW]
            order = sorted(
                range(len(window)), key=lambda i: len(window[i] or ''),
                reverse=True,
            )
            out: list = [None] * len(window)
            pos = 0
            while pos < len(order):
                # Descending order -> the group's first text is its longest,
                # so it alone determines the group's safe batch size.
                cap = self._cap_for_seq(self._est_seq(window[order[pos]]))
                take = max(1, min(cap, batch_size))
                group = order[pos:pos + take]
                embs = self._inner.embed(
                    [window[i] for i in group],
                    batch_size=len(group), parallel=parallel, input_role=input_role,
                )
                for off, emb in enumerate(embs):
                    out[group[off]] = emb
                pos += len(group)
            yield from out

    def __getattr__(self, name):
        return getattr(self._inner, name)


# Conservative VRAM tiers for the DirectML embed batch cap, MEASURED at the
# seq-512 calibration point (`_DML_CAP_CALIB_SEQ`). The 8GB -> 16 anchor is
# measured (batch 16 clean; batch 24 spills ~7x slower; the attention buffer is
# the binding cost). Larger tiers are deliberately conservative EXTRAPOLATIONS —
# a too-high cap OOMs fatally on hardware that can't be tested here, and the
# cliff is sharp — so they sit well below the linear projection. For windows
# longer than the calibration, `_auto_dml_embed_cap` scales these DOWN (attention
# grows with seq). Power users pin the exact ceiling with DAECORE_DML_EMBED_BATCH
# (absolute — not seq-scaled).
_DML_CAP_CALIB_SEQ = 512
_DML_EMBED_CAP_FLOOR = 16
_DML_EMBED_CAP_TIERS: tuple[tuple[float, int], ...] = (
    (24.0, 48),   # >=24GB (3090/4090-class)
    (16.0, 32),   # >=16GB
    (12.0, 24),   # >=12GB
)


def _auto_dml_embed_cap(vram_gb: float | None, seq_len: int | None = None) -> int:
    """The DirectML embed-batch cap for `vram_gb` of VRAM at `seq_len` tokens.

    The VRAM tiers are calibrated at seq-512 (`_DML_CAP_CALIB_SEQ`). The attention
    buffer grows with sequence length, so a longer window needs a SMALLER batch to
    stay off the OOM cliff — empirically ~linear on tested hardware (8GB: cap 16
    clean at seq-512; cap 8 clean, cap 16 spills at seq-1024). The base cap is
    scaled by `calib_seq / seq_len` for windows longer than the calibration,
    floored at 1, and NEVER inflated above the base for shorter windows (keep the
    measured-safe ceiling). Unknown VRAM (None) falls to the seq-512 floor (16)
    first, then scales — fail toward the value proven not to OOM.
    """
    base = _DML_EMBED_CAP_FLOOR
    if vram_gb is not None:
        for min_gb, cap in _DML_EMBED_CAP_TIERS:
            if vram_gb >= min_gb:
                base = cap
                break
    if seq_len and seq_len > _DML_CAP_CALIB_SEQ:
        return max(1, (base * _DML_CAP_CALIB_SEQ) // seq_len)
    return base


# Free-derived cap calibration. The total-VRAM tiers above answer "how big can a
# batch be on a card this SIZE"; a live FREE reading answers "how big can it be
# with THIS MUCH left right now". The per-batch-item working cost (MiB at the
# seq-512 calibration) is fixed by the anchor: a fully idle 8 GiB card must
# reproduce the measured cap 16 out of its usable headroom (free minus the VRAM
# reserve minus the resident embedder idle set). Derived symbolically so the
# anchor is exact by construction, and imported from residency rather than
# re-stating the footprint numbers.
_FREE_CAP_ANCHOR_TOTAL_MB = 8.0 * 1024.0
_FREE_CAP_K_CALIB = (
    _FREE_CAP_ANCHOR_TOTAL_MB
    - residency.DEFAULT_VRAM_RESERVE_MB
    - residency.EMBEDDER_IDLE_MB
) / _DML_EMBED_CAP_FLOOR


def _auto_dml_embed_cap_free(
    free_mb: float, reserve_mb: float, seq_len: int | None = None,
) -> int:
    """The DirectML embed-batch cap derived from a live FREE-VRAM reading.

    A free-derived cap only ever SHRINKS the tier cap, never raises it: it is
    bounded above by the tier the free amount itself qualifies for (free is a
    lower bound on total, and the tiers are monotone, so the free tier never
    exceeds the total tier), and by a per-item division of the usable headroom
    (`free - reserve - embedder idle`) scaled up with the sequence window
    (attention memory grows with it). Floored at 1 so a nearly-exhausted card
    still returns a runnable batch, never 0 ('no cap'). At the idle 8 GiB seq-512
    anchor this reproduces the measured cap 16 exactly."""
    tier_cap = _auto_dml_embed_cap(free_mb / 1024.0, seq_len=seq_len)
    seq = seq_len if (seq_len and seq_len > _DML_CAP_CALIB_SEQ) else _DML_CAP_CALIB_SEQ
    k_seq = _FREE_CAP_K_CALIB * (seq / _DML_CAP_CALIB_SEQ)
    headroom = free_mb - reserve_mb - residency.EMBEDDER_IDLE_MB
    free_cap = int(headroom // k_seq) if headroom > 0 else 1
    return max(1, min(tier_cap, free_cap))


def _resolve_dml_embed_cap(seq_len: int | None = None) -> int:
    """The effective DirectML embed-batch cap from `DAECORE_DML_EMBED_BATCH`:
    0 (default) -> auto (VRAM tier, scaled for `seq_len`, then shrunk by a live
    free reading when one is available); >0 -> that explicit cap (absolute — a
    power user's pin is not seq-scaled); <0 -> 0 meaning 'disabled, no cap'. The
    VRAM probes (memoized, shell out) are reached ONLY in auto mode, so an
    explicit or disabled setting pays nothing."""
    raw = int(envconf.get('DAECORE_DML_EMBED_BATCH'))
    if raw > 0:
        return raw
    if raw < 0:
        return 0
    from daecore.inference.accelerator import detect_gpu_vram_gb
    tier_cap = _auto_dml_embed_cap(detect_gpu_vram_gb(), seq_len=seq_len)
    snapshot = probe_memory_snapshot()
    if snapshot.vram_free_mb is None:
        return tier_cap
    vram_reserve, _ram_reserve = residency.resolve_reserves(snapshot)
    free_cap = _auto_dml_embed_cap_free(
        snapshot.vram_free_mb, vram_reserve, seq_len=seq_len,
    )
    return min(tier_cap, free_cap)


def _embedder_seq_len(model_id: str | None) -> int:
    """The sequence window `model_id`'s embedder actually runs at — the driver of
    the DirectML batch cap (attention memory scales with it). Delegates to the
    single source of truth (`config.schema._effective_embedder_max_seq`), which
    reads the model spec's `max_seq_len` or falls back to DENSE_SEQUENCE_BUDGET."""
    from daecore.config.schema import _effective_embedder_max_seq
    return _effective_embedder_max_seq(model_id or storage.EMBED_MODEL)


# Progress is cost-weighted, not item-count-weighted. The embed pass runs
# longest chunks first for DML batching; a raw chunk counter samples the most
# expensive bucket first and badly overstates ETA. These constants are rough
# steady-state timing weights, not telemetry: they only need to preserve the
# order of magnitude between short embeds, full-window embeds, and classifier
# texts so ETA extrapolates from comparable work units.
_INGEST_PROGRESS_UNIT_SCALE = 10
_INGEST_PROGRESS_EMBED_MIN_MS = 16.0
_INGEST_PROGRESS_EMBED_MAX_MS = 120.0
_INGEST_PROGRESS_CLASSIFY_MS = 90.0


def _estimate_embed_progress_units(
    text: str, model_id: str | None = None,
) -> int:
    """Estimated progress cost for embedding one text.

    The tokenizer is intentionally not invoked here: this runs during planning,
    before models load. The char/token estimate is the same conservative one
    used by the adaptive DML wrapper. Units are proportional to expected
    steady-state milliseconds, scaled to integers for :class:`term.Progress`.
    """
    return _estimate_embed_progress_units_from_len(len(text or ''), model_id)


def _estimate_embed_progress_units_from_len(
    n_chars: int, model_id: str | None = None,
) -> int:
    """`_estimate_embed_progress_units` from a character count alone — for
    callers sizing a bar from `LENGTH(content)` without hydrating the text."""
    window = max(1, _embedder_seq_len(model_id))
    est_seq = int(max(0, n_chars) / _DML_EST_CHARS_PER_TOKEN) + 2
    est_seq = max(8, min(window, est_seq))
    # Interpolate from a short-text floor to full-window cost. This is not a
    # benchmark; it prevents the first longest-first slice from representing the
    # whole job and keeps short-chunk-heavy tails from looking cost-free.
    frac = min(1.0, max(0.0, est_seq / window))
    ms = _INGEST_PROGRESS_EMBED_MIN_MS + (
        (_INGEST_PROGRESS_EMBED_MAX_MS - _INGEST_PROGRESS_EMBED_MIN_MS) * frac
    )
    return max(1, int(round(ms * _INGEST_PROGRESS_UNIT_SCALE)))


def _estimate_classify_progress_units(n_texts: int) -> int:
    """Estimated progress cost for classifying ``n_texts`` logical sections."""
    return max(0, int(n_texts)) * int(
        round(_INGEST_PROGRESS_CLASSIFY_MS * _INGEST_PROGRESS_UNIT_SCALE)
    )


def _quantize_embedder_padding(inner) -> bool:
    """Snap the inner embedder tokenizer's longest-in-batch padding to
    multiples of 64 tokens. Length-grouped batches otherwise present a nearly
    continuous run of distinct (batch, seq) input shapes, and DirectML
    JIT-compiles kernels PER SHAPE — seconds each, which would eat the grouping
    win. Quantized, at most seq_max/64 sequence shapes exist. Padding stays
    longest-in-batch (length=None) so short batches keep their savings; a True
    return is the precondition for the wrapper's adaptive mode. Best-effort:
    the tokenizer attribute path is embedder-internal (fastembed's
    OnnxTextModel exposes `model.tokenizer`), so any unexpected shape returns
    False and the caller falls back to the fixed cap."""
    remote = getattr(inner, '_daecore_quantize_padding', None)
    if callable(remote):
        return bool(remote())
    from daecore.inference.directml_worker import quantize_embedder_padding

    return quantize_embedder_padding(inner)


def _maybe_cap_dml_batch(result, providers, model_id=None):
    """Wrap `result` with the DirectML embed-batch cap when on DML; a no-op on
    CPU/CUDA (the VRAM probe never fires there) or when the cap is disabled
    (`DAECORE_DML_EMBED_BATCH` < 0). Auto mode (the default) is ADAPTIVE: the
    worst-case cap comes from the VRAM tier scaled for the embedder's full
    sequence window, and batches are then length-grouped and re-sized for
    their own content (see `_DmlBatchCapEmbedder`), so an 8GB card at seq-1024
    runs its long chunks at the measured-safe ~8 and its short chunks at the
    seq-512 ceiling of 16. An explicit `DAECORE_DML_EMBED_BATCH` pin stays
    absolute: fixed clamp, no re-ordering, no seq scaling."""
    if not (providers and 'DmlExecutionProvider' in providers):
        return result
    cap = _resolve_dml_embed_cap(_embedder_seq_len(model_id))
    if cap <= 0:
        return result
    raw = int(envconf.get('DAECORE_DML_EMBED_BATCH'))
    if raw > 0 or not _quantize_embedder_padding(result):
        return _DmlBatchCapEmbedder(result, cap)
    return _DmlBatchCapEmbedder(
        result, cap, seq_len=_embedder_seq_len(model_id),
        cap_for_seq=lambda s: _resolve_dml_embed_cap(seq_len=s),
    )


_CPU_EMBED_CAP_CALIB_SEQ = 512
_CPU_EMBED_CAP_AT_CALIB = 8


def _auto_cpu_embed_cap(seq_len: int | None = None) -> int:
    """Conservative CPU batch cap, scaled down for longer attention windows."""
    if seq_len and seq_len > _CPU_EMBED_CAP_CALIB_SEQ:
        return max(
            1,
            (_CPU_EMBED_CAP_AT_CALIB * _CPU_EMBED_CAP_CALIB_SEQ) // seq_len,
        )
    return _CPU_EMBED_CAP_AT_CALIB


class _CpuBatchCapEmbedder:
    """Clamp the first CPU forward before ONNX can allocate an oversized arena."""

    def __init__(self, inner, cap: int):
        self._inner = inner
        self._cap = cap

    def embed(self, texts, batch_size: int = EMBED_BATCH_SIZE, parallel=None, *, input_role='passage'):
        yield from self._inner.embed(
            texts,
            batch_size=min(batch_size, self._cap),
            parallel=parallel,
            input_role=input_role,
        )

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _maybe_cap_cpu_batch(result, providers, model_id=None, *, cap: int | None = None):
    """Apply the host-memory safety cap only when no accelerator is requested."""
    from daecore.inference.residency import embedder_target_for_providers

    if embedder_target_for_providers(providers) != "cpu":
        return result
    if cap is not None and cap < 1:
        raise ValueError("CPU batch cap must be positive")
    effective_cap = (
        cap
        if cap is not None
        else _auto_cpu_embed_cap(_embedder_seq_len(model_id))
    )
    return _CpuBatchCapEmbedder(result, effective_cap)


# One demotion notice per process: the filter runs on every embedder
# construction (builds, warm passes, memory projection), and the operator
# needs the fact once, not once per stage.
_provider_filter_noticed = False


def _embed_providers_for_model(model_id: str, providers=None) -> list[str]:
    """Execution providers for serving `model_id`'s registered embed graph.

    Resolves the bulk-path providers when none are given, then removes any
    provider the registered spec excludes (`EmbedModelSpec.unsupported_providers`).
    ONNX Runtime does not refuse a graph its provider cannot execute natively —
    it silently partitions execution across CPU and the accelerator with a
    boundary copy per split, which for a quantized graph on CUDA means
    CPU-bound throughput plus arena-exhaustion build failures. The spec that
    pins the graph therefore also pins its exclusions; the reranker keeps its
    own selection. Demoting the lead provider is announced — an accelerator
    downgrade that only shows up as a slow build is how the CUDA pairing
    shipped unnoticed.
    """
    global _provider_filter_noticed
    resolved = (
        list(providers) if providers is not None else _embedder_providers()
    )
    from daecore.inference.model.registry import filter_embed_providers

    filtered = filter_embed_providers(model_id, resolved)
    if resolved and filtered and filtered[0] != resolved[0]:
        hint = (
            ' — `daecore update --accelerator dml` serves the supported GPU '
            'embed profile'
            if sys.platform == 'win32'
            else ''
        )
        if not _provider_filter_noticed:
            _provider_filter_noticed = True
            term.step(
                'warn',
                'embedder provider demoted',
                detail=(
                    f'{model_id} does not serve on {resolved[0]}; bulk '
                    f'embedding runs on {filtered[0]}{hint}'
                ),
                stream=sys.stderr,
            )
        _profile_io.profile_write(
            'daecore profile: embed_init.provider_filter '
            f'{resolved[0]}->{filtered[0]}'
        )
    return filtered


# CUDA arena-allocation failures poison only the failed Run(): the session
# object stays valid and smaller batches usually succeed, unlike DirectML
# where an OOM kills the session outright (see `_DmlBatchCapEmbedder`, which
# AVOIDS the OOM instead). Backoff therefore retries through the SAME session
# with a halved batch and keeps the shrunken size for the rest of the pass —
# the failure proved the ceiling; re-growing would rediscover it.
_CUDA_ALLOC_FAILURE_MARKERS = (
    'failed to allocate memory',
    'bfc_arena',
    'bfcarena',
    'cuda out of memory',
    'cudaerrormemoryallocation',
    'cuda_error_out_of_memory',
)


def _is_cuda_alloc_failure(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in _CUDA_ALLOC_FAILURE_MARKERS)


class _CudaOomBackoffEmbedder:
    """Retry a failed CUDA embed batch at half size instead of failing the build."""

    def __init__(self, inner):
        self._inner = inner

    def embed(self, texts, batch_size: int = EMBED_BATCH_SIZE, parallel=None, *, input_role='passage'):
        if not isinstance(texts, list | tuple):
            texts = list(texts)
        size = max(1, int(batch_size))
        pos = 0
        while pos < len(texts):
            group = list(texts[pos:pos + size])
            try:
                # Materialize before yielding: a mid-group failure after
                # partial yields would re-embed the group and emit duplicate
                # vectors positionally.
                out = list(self._inner.embed(
                    group, batch_size=len(group), parallel=parallel, input_role=input_role,
                ))
            except Exception as exc:  # noqa: BLE001 — matcher below re-raises foreign errors
                if not _is_cuda_alloc_failure(exc):
                    raise
                if size <= 1:
                    raise RuntimeError(
                        'CUDA embed failed at batch size 1 — GPU memory is '
                        'exhausted; free GPU memory or switch accelerators '
                        '(`daecore update --accelerator dml` on Windows, '
                        '`--accelerator cpu` anywhere)'
                    ) from exc
                size = max(1, size // 2)
                term.step(
                    'warn',
                    'embed batch reduced',
                    detail=f'CUDA allocation failed; retrying at batch {size}',
                    stream=sys.stderr,
                )
                continue
            yield from out
            pos += len(group)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _maybe_wrap_cuda_oom_backoff(result, providers):
    """Outermost embed wrapper on CUDA; a no-op for every other provider."""
    if providers and providers[0] == 'CUDAExecutionProvider':
        return _CudaOomBackoffEmbedder(result)
    return result


def make_embedder(
    providers=None,
    model_id: str | None = None,
    *,
    intra_op_threads: int | None = None,
    cpu_batch_cap: int | None = None,
):
    """Return the release-fixed managed embedder.

    ``model_id`` remains explicit so stored-index identity and every serving
    call meet at one validator; any value other than this release's pinned
    model is refused before network or model construction.

    Per-stage `_emit_embed_init` instrumentation captures where cold-start
    cost lives: provider resolution / model id check / module import /
    constructor call (the opaque part inside fastembed).
    The `factory_call` stage is the one to watch on cold disk
    — observed 1234s on Win11 reconnect 2026-05-09, even with CPU-only
    `query_path_providers()` (DirectML JIT not in play).
    """
    t_total = time.perf_counter()
    _emit_embed_init('entry')
    if providers is None:
        t = time.perf_counter()
        providers = _embedder_providers()
        _emit_embed_init('provider_resolve', (time.perf_counter() - t) * 1000)
    effective = model_id or storage.EMBED_MODEL
    t = time.perf_counter()
    # Release-model check before any download.
    storage._check_model_allowed(effective, storage.ALLOWED_EMBEDDER_MODELS, 'embedder')
    _emit_embed_init('allow_list_check', (time.perf_counter() - t) * 1000)
    # Registry exclusions apply to explicit provider lists too: an explicit
    # CUDA request for a graph with no CUDA realization is the same broken
    # session either way.
    providers = _embed_providers_for_model(effective, providers)
    _profile_io.profile_write(
        f"daecore profile: embed_init.state branch=managed "
        f"model={effective} providers={providers}"
    )
    t = time.perf_counter()
    from daecore.inference.directml_worker import create_embedder
    _emit_embed_init('fastembed_import', (time.perf_counter() - t) * 1000)
    # Register + stage non-native ONNX encoders (e.g. gte-modernbert-base);
    # returns the exact local directory the release manifest stages.
    from daecore.inference.model.registry import register_embed_model
    specific_path = register_embed_model(effective)
    t = time.perf_counter()
    # threads caps fastembed's ORT intra-op pool. fastembed exposes no
    # sess_options seam, so its sessions cannot get the allow_spinning=0
    # treatment resident_session_options gives its own sessions — the cap
    # bounds the worst-case spin burn instead (see providers module).
    from daecore.inference.providers import resident_intra_op_threads
    threads = (
        intra_op_threads
        if intra_op_threads is not None
        else resident_intra_op_threads()
    )
    if threads < 1:
        raise ValueError("intra-op thread count must be positive")

    def _load_fastembed():
        return create_embedder(
            effective,
            providers=providers,
            threads=threads,
            specific_model_path=specific_path,
        )

    result = _load_fastembed()
    _emit_embed_init('factory_call', (time.perf_counter() - t) * 1000)
    _emit_embed_init('total', (time.perf_counter() - t_total) * 1000)
    result = _maybe_cap_dml_batch(result, providers, model_id=effective)
    result = _maybe_cap_cpu_batch(
        result,
        providers,
        model_id=effective,
        cap=cpu_batch_cap,
    )
    return _maybe_wrap_cuda_oom_backoff(result, providers)


def make_admission_embedder(*, model_id: str):
    """Build the deterministic CPU embedder at the exact admission budget.

    The registered dense model permits 1,024 tokens. Stage-3 admission is a
    separate 512-token contract, so its dedicated session narrows the mutable
    tokenizer after construction. The dense session is built independently and
    retains its full passage window.
    """

    from daecore.admission.prototypes import ADMISSION_SAMPLE_MAX_TOKENS
    from daecore.inference.model.registry import ADMISSION_CPU_BATCH_CAP
    from daecore.inference.providers import admission_intra_op_threads

    result = make_embedder(
        providers=query_path_providers(),
        model_id=model_id,
        intra_op_threads=admission_intra_op_threads(),
        cpu_batch_cap=ADMISSION_CPU_BATCH_CAP,
    )
    engine = getattr(result, "model", None)
    tokenizer = getattr(engine, "tokenizer", None)
    if tokenizer is None:
        tokenizer = getattr(result, "tokenizer", None)
    serialize_tokenizer = getattr(tokenizer, "to_str", None)
    clone_tokenizer = getattr(type(tokenizer), "from_str", None)
    if not callable(serialize_tokenizer) or not callable(clone_tokenizer):
        raise RuntimeError(
            "admission embedder does not expose a cloneable tokenizer"
        )
    analysis_tokenizer = clone_tokenizer(serialize_tokenizer())
    no_truncation = getattr(analysis_tokenizer, "no_truncation", None)
    no_padding = getattr(analysis_tokenizer, "no_padding", None)
    if not callable(no_truncation) or not callable(no_padding):
        raise RuntimeError(
            "admission embedder does not expose tokenizer geometry controls"
        )
    no_truncation()
    no_padding()
    if getattr(analysis_tokenizer, "truncation", None) is not None:
        raise RuntimeError("admission analysis tokenizer remained truncated")
    enable_truncation = getattr(tokenizer, "enable_truncation", None)
    if not callable(enable_truncation):
        raise RuntimeError(
            "admission embedder does not expose a configurable tokenizer"
        )
    enable_truncation(max_length=ADMISSION_SAMPLE_MAX_TOKENS)
    truncation = getattr(tokenizer, "truncation", None)
    if (
        not isinstance(truncation, dict)
        or truncation.get("max_length") != ADMISSION_SAMPLE_MAX_TOKENS
    ):
        raise RuntimeError("admission tokenizer did not accept the 512-token limit")
    from daecore.inference.admission_teacher import AdmissionTeacherEmbedder
    from daecore.inference.model.registry import get_embed_spec

    spec = get_embed_spec(model_id)
    return AdmissionTeacherEmbedder(
        result,
        tokenizer=analysis_tokenizer,
        max_tokens=ADMISSION_SAMPLE_MAX_TOKENS,
        input_prefix=spec.document_prefix if spec is not None else '',
    )


class _BuildEmbedderLease:
    """Build-local deterministic-admission and dense embedder sessions.

    Stage-3 admission is CPU-only because the registered int8 graph is not
    numerically repeatable on DirectML near a hard decision boundary. Dense
    corpus embedding retains the configured GPU-first provider list. Both are
    lazy and build-local; callers release the admission session before dense
    embedding, so the two sessions need not coexist.
    """

    def __init__(self, *, model_id: str, providers=None, cpu_batch_cap: int | None = None):
        self._model_id = model_id
        self._providers = tuple(providers) if providers is not None else None
        self._cpu_batch_cap = cpu_batch_cap
        self._session = None
        self._admission_session = None
        self.constructions = 0
        self.admission_constructions = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def live(self) -> bool:
        return self._session is not None

    @property
    def admission_live(self) -> bool:
        return self._admission_session is not None

    def session(self):
        if self._session is None:
            providers = (
                list(self._providers) if self._providers is not None else None
            )
            if self._cpu_batch_cap is None:
                self._session = make_embedder(
                    providers=providers,
                    model_id=self._model_id,
                )
            else:
                self._session = make_embedder(
                    providers=providers,
                    model_id=self._model_id,
                    cpu_batch_cap=self._cpu_batch_cap,
                )
            self.constructions += 1
        return self._session

    def embed(self, texts, batch_size: int = EMBED_BATCH_SIZE, parallel=None):
        return self.session().embed(texts, batch_size=batch_size, parallel=parallel)

    def admission_session(self):
        if self._admission_session is None:
            self._admission_session = make_admission_embedder(
                model_id=self._model_id,
            )
            self.admission_constructions += 1
        return self._admission_session

    def embed_admission(
        self,
        texts,
        batch_size: int = EMBED_BATCH_SIZE,
        parallel=None,
    ):
        return self.admission_session().embed(
            texts,
            batch_size=batch_size,
            parallel=parallel,
        )

    def release_admission(self) -> None:
        if self._admission_session is not None:
            self._admission_session = None
            import gc

            gc.collect()

    def release(self) -> None:
        if self._session is not None or self._admission_session is not None:
            self._session = None
            self._admission_session = None
            import gc

            gc.collect()


def _collect_chunks(config: Config, *, on_parsed=None) -> list[dict]:
    """Walk every [[sources]] entry and return the flat chunk list."""
    from daecore.parsers import source_text_overrides

    raw: list[dict] = []
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if (
        getattr(config, 'discovery_snapshot_required', False)
        or getattr(config, 'discovery_inventory', None) is not None
    ) and (
        snapshot_store is None or snapshot_store.closed
    ):
        raise DiscoveryInputsChangedError(
            'workspace discovery content snapshot is unavailable or already consumed; '
            'resolve a new build plan'
        )
    if snapshot_store is not None and not snapshot_store.has_source_plan:
        raise DiscoveryInputsChangedError(
            'workspace discovery source plan is unavailable; resolve a new build plan'
        )
    _validated_build_source_plan(config)
    source_overrides = (
        snapshot_store.source_mapping(config.repo_root)
        if snapshot_store is not None
        else {}
    )
    with source_text_overrides(source_overrides):
        for source in config.sources:
            chunks = (
                _collect_source_chunks(config, source)
                if on_parsed is None
                else _collect_source_chunks(
                    config,
                    source,
                    on_parsed=on_parsed,
                )
            )
            raw.extend(chunks)
    return raw


def _parse_source_path(source, path: Path, repo_root: Path):
    """Parse one path and consume any evidence-bearing parser outcome."""
    from daecore.parsers import get as get_parser
    from daecore.parsers import get_outcome

    outcome_parser = get_outcome(source.parser)
    if outcome_parser is None:
        parser = get_parser(source.parser)
        return list(parser(
            path,
            source.name,
            source.parser_options,
            repo_root,
        )), None

    outcome = outcome_parser(
        path,
        source.name,
        source.parser_options,
        repo_root,
    )
    if (
        outcome.disposition != 'parsed'
        or not outcome.chunks
        or outcome.malformed_records
        or outcome.skipped_records
    ):
        logging.getLogger(__name__).warning(
            'parser-outcome path=%s disposition=%s reason=%s shape=%s '
            'records=%d emitted=%d skipped=%d malformed=%d hash=%s',
            path,
            outcome.disposition,
            outcome.reason,
            outcome.verdict.shape,
            outcome.records_seen,
            outcome.records_emitted,
            outcome.skipped_records,
            outcome.malformed_records,
            outcome.input_content_hash or '-',
            # One warning per non-clean file: under an active live region the
            # term log bridge collapses these to a single count line; non-TTY
            # runs keep every line for machine logs.
            extra={
                'live_aggregate': 'non-clean parser outcomes',
                'live_aggregate_hint': 'per-file detail via `daecore reports sources`',
            },
        )
    return list(outcome.chunks), outcome


def _ingestion_report_header(config: Config) -> dict[str, object]:
    """Build the content-free header for one workspace ingestion report."""

    manifest = _sources_to_manifest_data(config.sources)
    source_manifest_sha256 = hashlib.sha256(
        canonical_json(manifest).encode("utf-8")
    ).hexdigest()
    report = getattr(config, "admission_report", None)
    inventory = getattr(config, "discovery_inventory", None) or getattr(
        report,
        "discovery_inventory",
        None,
    )
    if inventory is None:
        admission_snapshot_sha256 = None
        ignore_sha256 = None
        snapshot_required = bool(
            getattr(config, "discovery_snapshot_required", False)
            or report is not None
            or any(source.origin == "discovered" for source in config.sources)
        )
        enumeration_complete = not snapshot_required
        enumeration_error = (
            "AdmissionSnapshotUnavailable" if snapshot_required else None
        )
        directories_seen = 0
        files_seen = 0
    else:
        payload = _discovery_inventory_identity_payload(inventory)
        admission_snapshot_sha256 = hashlib.sha256(
            canonical_json(payload).encode("utf-8")
        ).hexdigest()
        ignore_sha256 = inventory.ignore_sha256
        enumeration_complete = bool(inventory.complete)
        enumeration_error = inventory.error
        directories_seen = int(inventory.directories_seen)
        files_seen = int(inventory.files_seen)
    return {
        "workspace_id": config.workspace_id or "",
        "admission_snapshot_sha256": admission_snapshot_sha256,
        "ignore_sha256": ignore_sha256,
        "source_manifest_sha256": source_manifest_sha256,
        "enumeration_complete": enumeration_complete,
        "enumeration_error": enumeration_error,
        "directories_seen": directories_seen,
        "files_seen": files_seen,
        "prototype_fingerprint": getattr(report, "prototype_fingerprint", None),
        "student_fingerprint": getattr(report, "student_fingerprint", None),
        "embedder_fingerprint": getattr(
            report,
            "embedder_fingerprint",
            config.embedder_model,
        ),
    }


def _ingestion_report_seed_entries(config: Config):
    """Return every discovery decision before parser traversal begins."""

    from daecore.storage.ingestion_reports import IngestionReportEntry

    report = getattr(config, "admission_report", None)
    if report is None:
        return []
    inventory = getattr(report, "discovery_inventory", None)
    content_hashes = {
        item.rel_path: item.sha256
        for item in getattr(inventory, "candidates", ())
    }
    discovered_subtypes = {
        source.origin_subtype
        for source in config.sources
        if source.origin == "discovered" and source.origin_subtype is not None
    }
    origin_subtype = (
        next(iter(discovered_subtypes))
        if len(discovered_subtypes) == 1
        else ("cascade" if config.discovery.cascade else "convention")
    )
    workspace_id = config.workspace_id or ""
    flagged = {item.rel_path for item in report.unsure}
    entries = [
        IngestionReportEntry(
            workspace_id=workspace_id,
            entry_kind="admission",
            source_name="",
            source_path=verdict.rel_path,
            origin="discovered",
            origin_subtype=origin_subtype,
            verdict=verdict.verdict,
            stage=verdict.stage,
            reason=verdict.reason,
            flagged=verdict.rel_path in flagged,
            margin=verdict.confidence,
            input_content_sha256=content_hashes.get(verdict.rel_path),
        )
        for verdict in tuple(report.admitted) + tuple(report.rejected)
    ]
    entries.extend(
        IngestionReportEntry(
            workspace_id=workspace_id,
            entry_kind="walker",
            source_name="",
            source_path=item.rel_path,
            origin="discovered",
            origin_subtype=origin_subtype,
            stage="walker",
            reason=item.reason,
        )
        for item in report.walker_excluded
    )
    return sorted(
        entries,
        key=lambda item: (item.entry_kind, item.source_name, item.source_path),
    )


def _reconcile_discovered_admission(
    config: Config,
    source_path: str,
    *,
    present: bool,
) -> Config:
    """Re-admit one discovery-owned path without enumerating its workspace."""

    import daecore.admission.cascade as admission

    previous_report = getattr(config, "admission_report", None)
    previous_inventory = getattr(previous_report, "discovery_inventory", None)
    if previous_report is None or previous_inventory is None:
        raise DiscoveryInputsChangedError(
            "discovery-owned bytes have no admission receipt; retry the build"
        )

    model_holder: list = []

    def _embed_fn(texts: list[str]):
        if not model_holder:
            model_holder.append(make_admission_embedder(
                model_id=config.embedder_model,
            ))
        return list(model_holder[0].embed(
            texts,
            batch_size=EMBED_BATCH_SIZE,
            parallel=None,
        ))

    try:
        from daecore.admission.ignore_policy import compiled_patterns_cached
        from daecore.inference.model.registry import admission_embedder_fingerprint

        # Re-admission must run under the SAME carried corpus policy the
        # build pinned; the fallback rules would stamp a different inventory
        # identity and read as spurious policy drift.
        current_report = admission.classify_discovery_file(
            Path(config.repo_root),
            Path(config.repo_root) / source_path,
            embed_fn=_embed_fn,
            embedder_fingerprint=admission_embedder_fingerprint(
                config.embedder_model
            ),
            ignore_rules=compiled_patterns_cached(
                tuple(getattr(config, 'ignore_patterns', ()))
            ),
            policy_hash=getattr(config, 'policy_hash', None),
        )
    except Exception as exc:
        raise DiscoveryInputsChangedError(
            f"discovery-owned file {source_path!r} could not be re-admitted; "
            "retry the build"
        ) from exc
    finally:
        model_holder.clear()

    current_inventory = current_report.discovery_inventory
    if current_inventory is None or not current_inventory.complete:
        raise DiscoveryInputsChangedError(
            "discovery enumeration was incomplete during publication "
            "re-admission; retry the build"
        )
    if any(
        item.rel_path != source_path for item in current_inventory.candidates
    ):
        raise DiscoveryInputsChangedError(
            "single-file admission returned unrelated candidate evidence"
        )
    if previous_inventory.ignore_sha256 != current_inventory.ignore_sha256:
        raise DiscoveryInputsChangedError(
            "discovery ignore rules changed during publication; retry the build"
        )
    if (
        previous_report.prototype_fingerprint
        != current_report.prototype_fingerprint
        or previous_report.embedder_fingerprint
        != current_report.embedder_fingerprint
    ):
        raise DiscoveryInputsChangedError(
            "discovery admission policy changed during publication; retry the build"
        )
    if previous_report.student_fingerprint != current_report.student_fingerprint:
        raise DiscoveryInputsChangedError(
            "discovery admission policy changed during publication; retry the build"
        )

    current_verdict = next((
        verdict
        for verdict in (*current_report.admitted, *current_report.rejected)
        if verdict.rel_path == source_path
    ), None)
    current_exclusion = next((
        item
        for item in current_report.walker_excluded
        if item.rel_path == source_path
    ), None)
    current_fingerprint = next(iter(current_inventory.candidates), None)
    if present and current_verdict is None and current_exclusion is None:
        raise DiscoveryInputsChangedError(
            f"discovery-owned file {source_path!r} produced no admission evidence"
        )

    patched_candidates = [
        item
        for item in previous_inventory.candidates
        if item.rel_path != source_path
    ]
    if present and current_fingerprint is not None:
        patched_candidates.append(current_fingerprint)
    patched_inventory = dataclasses.replace(
        previous_inventory,
        candidates=tuple(sorted(patched_candidates, key=lambda item: item.rel_path)),
    )
    admitted = [
        verdict
        for verdict in previous_report.admitted
        if verdict.rel_path != source_path
    ]
    rejected = [
        verdict
        for verdict in previous_report.rejected
        if verdict.rel_path != source_path
    ]
    if current_verdict is not None:
        target = admitted if current_verdict.verdict == "admit" else rejected
        target.append(current_verdict)
    unsure_paths = {verdict.rel_path for verdict in current_report.unsure}
    unsure = [
        verdict
        for verdict in previous_report.unsure
        if verdict.rel_path != source_path
    ]
    if current_verdict is not None and source_path in unsure_paths:
        unsure.append(current_verdict)
    walker_excluded = [
        item
        for item in previous_report.walker_excluded
        if item.rel_path != source_path
    ]
    if present and current_exclusion is not None:
        walker_excluded.append(current_exclusion)
    patched_report = dataclasses.replace(
        previous_report,
        admitted=tuple(sorted(admitted, key=lambda item: item.rel_path)),
        rejected=tuple(sorted(rejected, key=lambda item: item.rel_path)),
        unsure=tuple(sorted(unsure, key=lambda item: item.rel_path)),
        walker_excluded=tuple(sorted(
            walker_excluded,
            key=lambda item: (item.rel_path, item.reason),
        )),
        discovery_inventory=patched_inventory,
        content_snapshot_store=None,
    )
    return dataclasses.replace(
        config,
        discovery_inventory=patched_inventory,
        admission_report=patched_report,
    )


def _ingestion_entries_for_parse(config, source, path, outcome, chunks):
    """Project one parsed source occurrence into admission and parser rows."""

    from daecore.storage.ingestion_reports import IngestionReportEntry

    workspace_id = config.workspace_id or ""
    try:
        source_path = logical_relative_path(path, config.repo_root)
    except ValueError:
        source_path = resolved_logical_path(path).as_posix()
    input_hash = outcome.input_content_hash if outcome is not None else None
    input_bytes = outcome.input_bytes if outcome is not None else None
    if outcome is None:
        from daecore.parsers import resolve_source_path

        try:
            parser_input = resolve_source_path(path).read_bytes()
        except OSError:
            pass
        else:
            input_hash = hashlib.sha256(parser_input).hexdigest()
            input_bytes = len(parser_input)
    if source.origin == "declared":
        admission = IngestionReportEntry(
            workspace_id=workspace_id,
            entry_kind="admission",
            source_name=source.name,
            source_path=source_path,
            origin=source.origin,
            origin_subtype=source.origin_subtype,
            verdict="admit",
            stage="declared",
            reason="declared source",
            input_content_sha256=input_hash,
        )
    else:
        # Discovery decisions are seeded once per candidate with an empty
        # source name. Parser rows remain source-occurrence-specific so source
        # overlap is visible without duplicating or inventing admission votes.
        admission = None

    parser_reason = outcome.reason if outcome is not None else "parser was not run"
    parser_disposition = outcome.disposition if outcome is not None else "unsupported"
    if (
        outcome is not None
        and outcome.disposition == "parsed"
        and outcome.chunks
        and not chunks
    ):
        parser_reason = "all_chunks_removed_by_security_filter"
        parser_disposition = "empty"
    parser = IngestionReportEntry(
        workspace_id=workspace_id,
        entry_kind="parser",
        source_name=source.name,
        source_path=source_path,
        origin=source.origin,
        origin_subtype=source.origin_subtype,
        reason=parser_reason,
        parser_name=source.parser,
        parser_shape=outcome.verdict.shape if outcome is not None else None,
        parser_band=outcome.verdict.band if outcome is not None else None,
        parser_disposition=parser_disposition,
        input_content_sha256=input_hash,
        input_bytes=input_bytes,
        records_seen=outcome.records_seen if outcome is not None else 0,
        records_emitted=outcome.records_emitted if outcome is not None else 0,
        skipped_records=outcome.skipped_records if outcome is not None else 0,
        malformed_records=outcome.malformed_records if outcome is not None else 0,
        chunk_count=len(chunks),
    )
    return [entry for entry in (admission, parser) if entry is not None]


def _collect_source_chunks(config: Config, source, *, on_parsed=None) -> list[dict]:
    """Parse one source from its frozen membership when a build plan exists."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    paths = (
        snapshot_store.planned_source_paths(config.repo_root, source.name)
        if snapshot_store is not None
        else expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        )
    )
    chunks: list[dict] = []
    for path in paths:
        parsed, outcome = _parse_source_path(source, path, config.repo_root)
        if on_parsed is not None:
            on_parsed(source, path, outcome, parsed)
        chunks.extend(parsed)
    return chunks


def _freeze_build_source_plan(config: Config) -> Config:
    """Freeze exact per-source path membership and any non-walker bytes."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None or snapshot_store.has_source_plan:
        return config
    paths_by_source = {
        source.name: tuple(expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ))
        for source in config.sources
    }
    snapshot_store.freeze_source_plan(config.repo_root, paths_by_source)
    return config


def _validated_build_source_plan(config: Config) -> None:
    """Refuse when current source membership or bytes differ from resolution."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None:
        return
    from daecore.auto_init.walker import CandidateFingerprint
    from daecore.storage.schema import sha256_file

    try:
        snapshot_store.validate_snapshots()
        current_paths = tuple(sorted(set(_collect_source_files(config))))
        current = tuple(sorted(
            (
                CandidateFingerprint(
                    rel_path=snapshot_store.source_key(config.repo_root, path),
                    sha256=sha256_file(path),
                )
                for path in current_paths
            ),
            key=lambda item: item.rel_path,
        ))
    except (OSError, ValueError) as exc:
        raise DiscoveryInputsChangedError(
            'workspace source plan could not be revalidated; retry the build'
        ) from exc
    if current != snapshot_store.source_inventory:
        raise DiscoveryInputsDriftedError(
            'workspace source membership or content changed after resolution; '
            'retry the build'
        )


def _release_discovery_content_snapshot(config: Config) -> Config:
    """Delete transient candidate copies while retaining one-shot metadata."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None:
        return config
    snapshot_store.close()
    return config


def _collect_source_files(config: Config) -> list[Path]:
    """All resolved file paths backing the configured sources."""
    out: list[Path] = []
    for source in config.sources:
        for src in expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ):
            if src.is_file():
                out.append(src.resolve())
    return out


def _validate_source_preimages(
    preimages: tuple[tuple[Path, str], ...] | None,
) -> None:
    """Refuse an approved build when its exact source bytes have changed."""
    if preimages is None:
        return
    import hashlib

    for path, expected_hash in preimages:
        try:
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise RuntimeError(
                f'approved source file is no longer readable: {path}: {exc}'
            ) from exc
        if actual_hash != expected_hash:
            raise RuntimeError(
                f'approved source file changed before index publication: {path}'
            )


def _doc_frontmatter(config: Config, source_path: str | None, cache: dict) -> tuple[dict, str]:
    """Frontmatter facet keys + the raw file head for a source doc, cached per
    path. Returns `(frontmatter_dict, head_text)`. Reads only the file head
    (frontmatter and any supersession/update marker sit near the top) and never
    raises — a missing/unreadable file yields `({}, '')` so both facet and
    corpus_date resolution fall through. The head is returned (not just the
    parsed dict) so the corpus_date body-marker tier can scan it without a
    second disk read.
    """
    if not source_path:
        return {}, ''
    if source_path in cache:
        return cache[source_path]
    from daecore.retrieval import facet_classifier as _fc
    fm: dict = {}
    head = ''
    try:
        source = _source_path_to_abs(config, source_path)
        snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
        if snapshot_store is not None:
            source = snapshot_store.snapshot_for(config.repo_root, source) or source
        head = source.read_text(
            encoding='utf-8', errors='replace',
        )[:4096]
        fm = _fc.parse_frontmatter(head)
    except OSError:
        fm, head = {}, ''
    cache[source_path] = (fm, head)
    return fm, head


def _zone_for_source_path(source_path: str | None) -> str | None:
    """Coarse spatial coordinate for a corpus chunk: the top-level directory
    segment of its repo-relative source path (a root-level file yields None —
    no directory means no zone signal)."""
    if not source_path:
        return None
    posix = source_path.replace("\\", "/").strip("/")
    if "/" not in posix:
        return None
    return posix.split("/", 1)[0] or None


def _section_text(group: list[dict]) -> str:
    """Reassembled text of one logical section (fragments joined in part
    order — `group_logical_sections` already sorted them)."""
    return "\n\n".join((c.get('content') or '') for c in group)


def _load_ingest_classifier(config: Config, *, providers=None):
    """The classifier for this ingest pass, or None.

    Sources are `embedding_eligible` by default, so this normally defers to the
    serving module's `available()` check: a workspace with no model bundle pays
    only the cheap directory probe and gets None (deterministic/NULL stamping).
    Returns None early only when every source has opted out.

    `providers` pins the classifier's ONNX execution providers; the build passes
    the CPU list under sequential-cpu-classifier residency so the classifier
    yields the accelerator to the embedder. None keeps the active profile's
    bulk-classification placement.
    """
    if not any(getattr(s, 'embedding_eligible', False) for s in config.sources):
        return None
    from daecore.inference import classifier as cc
    return cc.load_default(providers=providers)


def _chunk_base_shape(chunk: dict) -> str | None:
    """The auto parser's detected `base_shape` for a chunk, if recorded.

    The auto path stamps `metadata.parser_trace.base_shape` on every chunk it
    emits, so a renamed or archived bullet log is recognised as trap by shape
    without enumerating its source name.
    """
    meta = chunk.get('metadata') or {}
    trace = meta.get('parser_trace') or {}
    return trace.get('base_shape')


def _plan_facets(
    config: Config,
    chunks: list[dict],
    *,
    classifier=None,
    facet_cache: dict | None = None,
    workspace_id: str | None = None,
) -> dict | None:
    """Plan the ingest classify pass over `chunks` WITHOUT touching the GPU.

    Resolves the deterministic facets and the warm-cache hits, returning a plan
    dict (`groups` / `det` / `corpus_dates` / `clf_idx` / `clf_stamps` /
    `discovered_source_names`) the caller feeds to `_run_classify` (the one
    batched model pass) and then to `_stamp_chunks_from_plan`. The split lets
    the global core size ONE progress bar up front: `len(plan['clf_idx'])` is
    the GPU work this workspace adds. Returns None for an empty chunk list
    (nothing to stamp).

    A frontmatter ``type`` applies only when it names a current facet and then
    yields a single-element content_types set with NULL
    posteriors/versions/confidence — `facet_confidence IS NULL` remains the
    deterministic-stamp marker. Retired taxonomy labels are not folded into a
    new meaning. Sections with no deterministic signal go to `clf_idx` (the
    classifier, run later) ONLY when their source is
    `embedding_eligible`; a warm `facet_cache` hit reuses the prior stamp
    verbatim (keyed by the workspace-scoped chunk id, invalidated on a
    classifier/tau version change). Sections with neither a deterministic
    signal nor an eligible classifier stay unstamped (NULL).

    Source admission provenance is already resolved on each ``SourceConfig``;
    the plan carries that immutable mapping to the stamping boundary.
    """
    if not chunks:
        return None
    from daecore.retrieval import facet_classifier as _fc

    groups = group_logical_sections(chunks)

    # Sources whose chunks may be CLASSIFIER-stamped — eligible by default; a
    # source opts out with `embedding_eligible = false`. The deterministic
    # frontmatter signal is ungated and stamps regardless; this
    # set gates only the learned generalization.
    eligible_sources = {
        s.name for s in config.sources if getattr(s, 'embedding_eligible', False)
    }
    from daecore.retrieval.corpus_date import resolve_corpus_date

    fm_cache: dict = {}
    date_cache: dict = {}
    det = []
    corpus_dates: list[str | None] = []
    for group in groups:
        first = group[0]
        sp = first.get('source_path')
        doc_fm, doc_head = _doc_frontmatter(config, sp, fm_cache)
        resolved = _fc.resolve_deterministic_facets(doc_fm)
        if resolved.content_type is None:
            # Last-resort deterministic tier. The source NAME maps to its routing
            # facet first (operator intent: a source named `decisions` is a
            # decision even if its file happens to parse as a dated log); only an
            # unnamed/renamed trap log (no facet name) falls back to its detected
            # trap base_shape. Keeps a zero-config operator's facet sources
            # reachable through the facet-aware recall tools with no classifier.
            facet_ct = _FACET_SOURCE_CONTENT_TYPE.get(first.get('source'))
            if facet_ct is None and _chunk_base_shape(first) in _TRAP_BASE_SHAPES:
                facet_ct = 'trap'
            if facet_ct is not None:
                resolved = _fc.DeterministicFacets(
                    content_type=facet_ct,
                    source='source_parser',
                )
        det.append(resolved)
        # Resolve from the file HEAD (not the parsed section body) so the
        # frontmatter + in-body marker tiers see real markers; the git tier is
        # fail-soft. Cached per source_path because a document spans many
        # sections: without the cache an undated multi-section doc would shell
        # out to git (rev-parse + log) once per section instead of once.
        # Stamped onto every chunk of the group below.
        if sp in date_cache:
            corpus_dates.append(date_cache[sp])
        else:
            resolved = resolve_corpus_date(
                sp, doc_head, doc_fm, repo_root=config.repo_root,
            )
            date_cache[sp] = resolved
            corpus_dates.append(resolved)

    # Batch the classifier over every section that needs it — one model pass
    # per facet for the whole file/corpus instead of one per section. A
    # warm-rebuild cache (`facet_cache`, keyed by chunk_id) reuses a prior
    # stamp verbatim for an unchanged section, so unchanged corpus is never
    # re-run on the GPU. Invalidation keys are the classifier identity
    # (classifier_version + tau_version): a model or threshold update leaves
    # the cached version mismatched, so those sections re-classify.
    clf_idx: list[int] = []
    clf_stamps: dict[int, object] = {}
    if classifier is not None and eligible_sources:
        cache = facet_cache or {}
        cur_ver = getattr(classifier, 'version', None)
        cur_tau = getattr(classifier, 'tau_version', None)
        for i, (group, d) in enumerate(zip(groups, det, strict=True)):
            if d.content_type is not None or group[0].get('source') not in eligible_sources:
                continue
            first = group[0]
            # Workspace-aware key: in the global index the stored chunk id is
            # workspace-scoped (storage.chunk_id prepends workspace_id), and
            # _read_existing_facets keys the cache by that STORED id. A bare
            # 3-arg key would never hit the global cache (silent dead cache).
            # The single core passes workspace_id=None → falsy → unchanged
            # 3-arg key, byte-identical to the stored single-repo id.
            cid = storage.chunk_id(
                first.get('content') or '',
                first.get('source_path') or '',
                first.get('section_path'),
                workspace_id=workspace_id,
            )
            hit = cache.get(cid)
            if (hit is not None
                    and getattr(hit, 'classifier_version', None) == cur_ver
                    and getattr(hit, 'tau_version', None) == cur_tau):
                clf_stamps[i] = hit          # warm-cache hit: skip the GPU
            else:
                clf_idx.append(i)
    return {
        'groups': groups,
        'det': det,
        'corpus_dates': corpus_dates,
        'clf_idx': clf_idx,
        'clf_stamps': clf_stamps,
    }


def _run_classify(
    classifier,
    plans: list[dict],
    *,
    progress=None,
    progress_base: int = 0,
    progress_span: int | None = None,
    governor=None,
    show_progress: bool = True,
) -> None:
    """Run the classifier over every plan's pending sections in
    ONE batched pass and scatter the stamps back into each plan's `clf_stamps`.

    `plans` is a list of `_plan_facets` results (one per workspace) — the
    classifier is a global singleton, so all workspaces' eligible sections
    classify together in a single model pass. With `progress` given, advance
    that SHARED bar across `[progress_base, progress_base + progress_span]`
    (the global core's unified `ingesting` bar); otherwise own a private
    `ingesting (classify)` bar (the single-doc delta path). A caller already
    showing an indeterminate preparation phase can set ``show_progress=False``
    to avoid manufacturing a percentage across dynamic parse windows. No-op
    when nothing needs classifying or `classifier` is None.
    """
    if classifier is None:
        return
    texts: list[str] = []
    scatter: list[tuple[dict, int]] = []
    for plan in plans:
        for gi in plan['clf_idx']:
            texts.append(_section_text(plan['groups'][gi]))
            scatter.append((plan, gi))
    if not texts:
        return
    span = progress_span if progress_span is not None else len(texts)

    if progress is None and show_progress:
        # Delta path: surface the classifier identity and own the bar. version
        # is the artifact id (dir name + weights-hash prefix); ASCII, cp1252-safe.
        _clf_ver = getattr(classifier, 'version', None)
        with _term_task('loading classifier', stream=sys.stderr) as _ct:
            _ct.stop(detail=str(_clf_ver) if _clf_ver else 'comprehension')
    # Self-bar is lazily constructed on the first callback because the unit
    # total ((facet x batch) forward passes) is the classifier's to compute.
    _bar: list[Progress] = []

    def _on_progress(done: int, total: int) -> None:
        # Pace-only throttle between the classifier's (facet x batch) forward
        # passes when RAM is tight (no batch resize -> identical facet stamps).
        if governor is not None:
            governor.pace()
        if progress is not None:
            # Map forward-pass fraction onto this segment of the shared bar.
            # done/total is monotonic, so the mapped position never regresses.
            frac = (done / total) if total else 1.0
            progress.update(progress_base + min(span, round(frac * span)))
            return
        if show_progress and not _bar:
            # Enter the renderer so it can borrow an enclosing lifecycle rail.
            # Constructing Progress without entering it bypasses that ownership
            # handshake and makes every bounded classify window emit a separate
            # captured progress record.
            owned = Progress('Classifying source sections', total)
            owned.__enter__()
            _bar.append(owned)
        if _bar:
            _bar[0].update(done)

    try:
        results = classifier.classify_batch(texts, on_progress=_on_progress)
    except BaseException:
        # A failed classify pass must render the bar as failed, not green — the
        # direct close() (no context manager here) needs the status. The shared
        # bar is the caller's to close.
        if _bar:
            import sys as _sys

            _bar[0].__exit__(*_sys.exc_info())
        raise
    else:
        if _bar:
            _bar[0].close()
    # strict: results come from classify_batch over exactly scatter's texts; a
    # short result list means stamps landing on the wrong groups, never "less work".
    for (plan, gi), res in zip(scatter, results, strict=True):
        plan['clf_stamps'][gi] = res
    if progress is not None:
        # Land the segment exactly on its boundary (rounding may have stopped a
        # unit short) so the embed/memory segments start from the right base.
        progress.update(progress_base + span)


def _stamp_chunks_from_plan(plan: dict) -> None:
    """Write the resolved facet columns onto the plan's chunk dicts in place —
    deterministic facets plus any classifier stamps scattered by `_run_classify`.
    No GPU work; safe to call whether or not the classify pass ran.
    """
    from daecore.memory.coordinates import ContentType, primary_content_type
    from daecore.memory.schema import derive_facet_confidence
    groups = plan['groups']
    det = plan['det']
    corpus_dates = plan['corpus_dates']
    clf_stamps = plan['clf_stamps']
    for i, (group, d, corpus_date) in enumerate(
        zip(groups, det, corpus_dates, strict=True)
    ):
        content_type = d.content_type or ContentType.OBSERVATION.value
        content_types: list[str] | None = [content_type] if content_type else None
        facet_confidence = None
        facet_posteriors = None
        classifier_version = None
        tau_version = None
        stamps = clf_stamps.get(i)
        if stamps is not None:
            content_types = list(stamps.content_types)
            content_type = primary_content_type(content_types)
            facet_posteriors = stamps.posteriors
            classifier_version = stamps.classifier_version
            tau_version = stamps.tau_version
            facet_confidence = derive_facet_confidence(
                content_types,
                facet_posteriors,
                classifier_version,
                tau_version,
            )
        zone = _zone_for_source_path(group[0].get('source_path'))
        for c in group:
            c['content_type'] = content_type
            c['content_types'] = list(content_types) if content_types else None
            c['facet_confidence'] = facet_confidence
            c['facet_posteriors'] = dict(facet_posteriors) if facet_posteriors else None
            c['classifier_version'] = classifier_version
            c['tau_version'] = tau_version
            c['zone'] = zone
            c['corpus_date'] = corpus_date


def _classify_and_stamp_facets(
    config: Config,
    chunks: list[dict],
    *,
    classifier=None,
    facet_cache: dict | None = None,
    workspace_id: str | None = None,
) -> None:
    """Plan, classify, and stamp `chunks` in place — the single-doc delta path's
    self-contained classify pass (own `ingesting (classify)` bar). The global
    rebuild drives the three steps directly so it can share one `ingesting` bar
    across embed + classify + memory; this wrapper keeps the delta caller's
    contract unchanged.

    Admission provenance is part of the resolved source config, so the delta
    and full-build paths stamp the same coordinates without a side channel.
    """
    plan = _plan_facets(
        config, chunks, classifier=classifier,
        facet_cache=facet_cache, workspace_id=workspace_id,
    )
    if plan is None:
        return
    _run_classify(classifier, [plan])
    _stamp_chunks_from_plan(plan)


def _part_order_key(section_path: str | None) -> int:
    """Sort key recovering a multi-part section's original part order from its
    `(part N/M)` suffix (or a bare `part N/M`), so a re-embed reassembles parts
    in parser-emission order regardless of DB row order. A single-part section
    (no suffix) sorts to 0 — it is its own group anyway.
    """
    sp = section_path or ''
    m = re.search(r'part (\d+)/\d+', sp)
    return int(m.group(1)) if m else 0


def _walk_source_files(
    config: Config,
    *,
    timings: dict[str, float] | None = None,
) -> Iterator[tuple[Path, os.stat_result]]:
    """Yield ``(path as enumerated, stat)`` for every current regular source file.

    One walk owns enumeration for the startup sweep, the re-embed drift check,
    and the setup planner, so they cannot disagree about which files exist.
    Identity (resolving the path and normalizing it to the stored
    ``source_path`` form) is the consumer's step, so a caller that only needs
    the files newer than a watermark pays it for those files alone. When
    ``timings`` is given, the wall time spent in ``stat`` accumulates under
    ``stat_ms`` so a sweep can tell enumeration cost from per-file stat cost.
    """
    for source in config.sources:
        for src in expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ):
            try:
                if timings is None:
                    observed = src.stat()
                else:
                    t_stat = time.perf_counter()
                    observed = src.stat()
                    timings['stat_ms'] = (
                        timings.get('stat_ms', 0.0)
                        + (time.perf_counter() - t_stat) * 1000.0
                    )
            except OSError:
                continue
            if stat.S_ISREG(observed.st_mode):
                yield src, observed


def _source_identity(src: Path, repo_root: Path | str) -> tuple[str, Path] | None:
    """``(stored source_path, resolved path)`` for one enumerated file, or None."""
    try:
        resolved = src.resolve()
        return normalize_source_path(resolved, repo_root), resolved
    except OSError:
        return None


@dataclasses.dataclass(frozen=True)
class SweepReport:
    """What one startup change sweep found and what each substage cost.

    ``enumerated`` counts the current source files the walk saw; ``substages``
    carries ``enumeration_ms`` (walking the source globs), ``stat_ms`` (per-file
    stat), and ``compare_ms`` (reading the index inventory and diffing).
    ``degraded`` names the index reads that failed (``watermark``,
    ``inventory``), so a sweep that could only run part of its comparison is
    never mistaken for a sweep that found nothing changed.
    """

    paths: tuple[Path, ...]
    enumerated: int
    substages: dict[str, float]
    degraded: tuple[str, ...] = ()

    @classmethod
    def empty(cls) -> SweepReport:
        return cls(
            paths=(),
            enumerated=0,
            substages={'enumeration_ms': 0.0, 'stat_ms': 0.0, 'compare_ms': 0.0},
        )


def files_changed_since_indexed(config: Config) -> SweepReport:
    """Source paths changed, added, or deleted since the served index was built.

    Watchdog cannot replay events emitted while the daemon was stopped for a
    managed runtime replacement. Edited files are recovered through the
    indexed-at watermark; files the index has never seen are new; paths the
    index still knows but which are gone from disk recover deletions. The
    index knows a path when it holds chunks for it or a parser entry for it:
    a file that parses to zero chunks is remembered through its ingestion
    entry, so it is not re-detected as new and re-parsed at every start.
    Returned deleted paths need not exist — the delta engine uses their stored
    workspace-relative identity to remove the old rows and entries.
    """
    from daecore.storage.index_generations import resolve_index_path

    if not resolve_index_path(Path(config.index_path)).exists():
        return SweepReport.empty()
    # Read the index inventory before touching the filesystem. The layers
    # degrade separately: an index that cannot be opened costs no walk and
    # raises to the caller, which skips this workspace visibly; an unreadable
    # watermark degrades to "no mtime replay" while new-file and deletion
    # recovery still run; an unreadable inventory (an index generation whose
    # schema predates the parser-entry table, a locked read) leaves the known
    # set UNKNOWN, so mtime replay still runs while the two set-comparison
    # branches are skipped. Unknown is not empty: an empty set would call
    # every current file new and re-parse the whole workspace.
    t_compare = time.perf_counter()
    conn = storage.open_db(str(config.index_path))
    indexed: set[str] | None
    degraded: list[str] = []
    try:
        try:
            threshold = _indexed_at_threshold(conn)
        except Exception:  # noqa: BLE001 - a missing watermark is not a missing inventory
            threshold = None
            degraded.append('watermark')
        try:
            indexed = _indexed_source_paths(conn, workspace_id=config.workspace_id)
        except Exception:  # noqa: BLE001 - an unreadable inventory leaves it unknown
            indexed = None
            degraded.append('inventory')
    finally:
        try:
            conn.close()
        except Exception:
            pass
    compare_ms = (time.perf_counter() - t_compare) * 1000.0

    timings: dict[str, float] = {'stat_ms': 0.0}
    t_walk = time.perf_counter()
    current = _current_source_identities(config, timings=timings)
    walk_ms = (time.perf_counter() - t_walk) * 1000.0

    t_compare = time.perf_counter()
    changed: dict[str, Path] = {}
    for source_path, (path, mtime) in current.items():
        if threshold is not None and mtime > threshold:
            changed.setdefault(os.path.normcase(str(path)), path)
        elif (
            indexed is not None
            and config.workspace_id is not None
            and source_path not in indexed
        ):
            changed.setdefault(os.path.normcase(str(path)), path)
    root = Path(config.repo_root).resolve()
    for source_path in (indexed or set()) - set(current):
        candidate = root.joinpath(*source_path.split('/')).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            continue
        changed.setdefault(os.path.normcase(str(candidate)), candidate)
    compare_ms += (time.perf_counter() - t_compare) * 1000.0
    return SweepReport(
        paths=tuple(changed.values()),
        enumerated=len(current),
        substages={
            'enumeration_ms': round(max(0.0, walk_ms - timings['stat_ms']), 3),
            'stat_ms': round(timings['stat_ms'], 3),
            'compare_ms': round(compare_ms, 3),
        },
        degraded=tuple(degraded),
    )


def _current_source_identities(
    config: Config, *, timings: dict[str, float] | None = None,
) -> dict[str, tuple[Path, float]]:
    """Current source files keyed by stored ``source_path`` form.

    Each value is the file and its mtime. Overlapping sources keep
    first-source-wins identity, exactly as indexing resolves them.
    """
    current: dict[str, tuple[Path, float]] = {}
    for src, observed in _walk_source_files(config, timings=timings):
        identity = _source_identity(src, config.repo_root)
        if identity is not None:
            current.setdefault(identity[0], (identity[1], observed.st_mtime))
    return current


def _current_source_file_map(config: Config) -> dict[str, Path]:
    """Return current indexed source files keyed by stored source_path form."""
    return {
        source_path: path
        for source_path, (path, _mtime) in _current_source_identities(config).items()
    }


def _indexed_source_paths(conn, *, workspace_id: str | None) -> set[str]:
    """Source paths the index knows for one workspace scope.

    Chunk-bearing corpus paths count, and so do the paths whose last parse
    reached a settled outcome — parsed or empty — which is how a file that
    projects to zero chunks stays known to the startup sweep. An unreadable,
    malformed, or unsupported parse is not settled: a lock or a truncated
    write can clear without the file's mtime moving, and an unsupported
    verdict can be a property of the installation (a size limit, an optional
    parser extra) rather than of the file, so those paths stay unknown and
    the next start re-attempts them. ``None`` means no trustworthy workspace
    scope and returns no paths. Memory rows are excluded: their provenance is
    not a file.
    """
    if workspace_id is None:
        return set()
    params = (str(workspace_id),)
    sql = (
        "SELECT DISTINCT source_path FROM chunks "
        "WHERE memory_id IS NULL AND source_path IS NOT NULL "
        "AND source_path <> '' AND COALESCE(workspace_id, '') = ?"
    )
    paths = {str(row['source_path']) for row in conn.execute(sql, params).fetchall()}
    # `workspace_id` is NOT NULL and leads the primary key here, so the plain
    # equality is a key range rather than the expression scan the nullable
    # chunks column needs above.
    sql = (
        "SELECT DISTINCT source_path FROM ingestion_report_entries "
        "WHERE entry_kind = 'parser' "
        "AND parser_disposition IN ('parsed', 'empty') "
        "AND workspace_id = ?"
    )
    paths.update(
        str(row['source_path']) for row in conn.execute(sql, params).fetchall()
    )
    return paths


def _reembed_content_drift(config: Config) -> str | None:
    """Reason string when the on-disk corpus differs from what the index was
    built from, else None. ``--reembed-only`` re-vectors EXISTING chunks and
    never re-reads sources, so a content change means a re-vector would stamp
    stale text as fresh — the caller must fall back to a full build instead.

    Each enabled workspace is resolved from the source set the last build
    pinned (re-walked for current mtimes, the way the daemon's readers
    resolve it) and compared against its own indexed rows. Diffing every
    workspace's rows against one workspace's file map read the other
    workspaces' sources as removed, so a shared index could never take the
    re-embed path.

    Coverage: a file with rows is modified when its mtime is newer than the
    rows themselves (a single watched-file delta moves the global
    ``indexed_at`` past every file it did not touch, so the watermark alone
    would hide a file edited while the watcher was down); a file without
    rows is new when its mtime is newer than ``indexed_at``; removed sources
    are the per-workspace source-path set diff. An indexed workspace that is
    no longer enabled, an enabled workspace with sources but no rows, rows
    that belong to no workspace, a workspace whose build-pinned source set
    is missing or pinned under another policy, and a workspace that cannot
    be resolved are drift too, because a full build would not reproduce the
    rows. Each workspace resolves from the manifest the last build wrote and
    never from a discovery walk, whose no-embed admission over-admits and
    would report files the build never held as changed. An index with no
    corpus rows (a memory-only projection) has nothing to compare and may
    always re-embed. Residual: a file restored with a BACKDATED mtime
    (``cp -p`` / ``rsync -a`` / tar) into a workspace that already has rows
    escapes the check — accepted, since a full ``refresh`` re-parses
    unconditionally and self-heals it.

    Runs twice per re-embed, the second time inside the activation with the
    daemon stopped, so it reads the served generation once, stops at the
    first workspace that decides the verdict, and never raises: an exception
    there would roll a finished rebuild back, so every fault becomes a reason
    to fall back to the full build. It opens no admission session, which is
    what lets it precede the residency gate."""
    try:
        return _reembed_content_drift_reason(config)
    except Exception as exc:  # noqa: BLE001 - a reason, never a rollback
        return (
            f"the content drift check could not run "
            f"({type(exc).__name__}: {exc})"
        )


def _reembed_content_drift_reason(config: Config) -> str | None:
    from daecore.workspace.registry import load_registry

    # Uncached on purpose: the second run follows a rebuild long enough for
    # the registry to have changed. No registry file is an empty registry.
    registry = load_registry()
    enabled = (
        {}
        if registry is None
        else {
            str(entry.workspace_id): entry
            for entry in registry.enabled_workspaces()
        }
    )
    try:
        conn = storage.open_db_readonly(str(config.index_path), allow_wal=True)
    except Exception as exc:
        return f"the served index cannot be read ({exc})"
    try:
        threshold = _indexed_at_threshold(conn)
        rows = conn.execute(
            "SELECT COALESCE(workspace_id, ''), source_path, MAX(updated_at) "
            "FROM chunks WHERE memory_id IS NULL "
            "AND source_path IS NOT NULL AND source_path <> '' "
            "GROUP BY 1, 2"
        ).fetchall()
    finally:
        conn.close()
    if rows and threshold is None:
        return "the index freshness watermark cannot be read"
    indexed: dict[str, dict[str, float]] = {}
    for workspace_id, source_path, updated_at in rows:
        indexed.setdefault(str(workspace_id), {})[str(source_path)] = float(
            updated_at or 0
        )
    if "" in indexed:
        return f"{len(indexed[''])} indexed source file(s) belong to no workspace"
    dropped = set(indexed) - set(enabled)
    if dropped:
        return f"{len(dropped)} indexed workspace(s) are no longer enabled"
    for workspace_id, entry in enabled.items():
        try:
            workspace_config = _resolve_workspace_config(
                entry,
                embedder_model=config.embedder_model,
                manifest_index_path=config.index_path,
                manifest_only=True,
            )
        except Exception as exc:
            return f"workspace {workspace_id} could not be resolved ({exc})"
        if workspace_config is None:
            return (
                f"workspace {workspace_id} has no build-pinned source set "
                f"for its current policy"
            )
        current = _current_source_identities(workspace_config)
        stamped = indexed.get(workspace_id, {})
        if current and not stamped:
            return f"workspace {workspace_id} has no indexed rows"
        modified = 0
        for source_path, (_path, mtime) in current.items():
            row_time = stamped.get(source_path)
            # Rows carry whole seconds, so a file written in the same second
            # as its rows is not newer than them.
            reference = threshold if row_time is None else row_time + 1.0
            if mtime > reference:
                modified += 1
        if modified:
            return f"{modified} source file(s) changed since the last build"
        removed = len(set(stamped) - set(current))
        if removed:
            return f"{removed} indexed source file(s) no longer exist"
    return None


def _geometry_meta_values(geometry) -> dict[str, str]:
    from daecore.chunking import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION

    return {
        "chunking_contract_version": str(CHUNKING_CONTRACT_VERSION),
        "geometry_version": GEOMETRY_VERSION,
        "passage_counter_sha256": geometry.counter.identity,
        "passage_total_tokens": str(geometry.max_total_tokens),
    }


def _geometry_meta_mismatches(conn, geometry) -> dict[str, tuple[str | None, str]]:
    expected = _geometry_meta_values(geometry)
    return {
        key: (storage.get_meta(conn, key), value)
        for key, value in expected.items()
        if storage.get_meta(conn, key) != value
    }


def _embed_delta_texts(texts, *, document_embedder, model_id):
    """Embed one file's inserted chunks in bounded, device-yielding batches.

    A caller-provided resident session (the daemon watcher's) removes the
    per-file cold load; without one a dedicated session is constructed and
    released, the reconcile/CLI posture. Batches are bounded by
    ``EMBED_BATCH_SIZE`` and, when the corpus placement's provider requires
    device serialization (DirectML), the shared device lock is held per batch
    and released between batches so interactive reranking on the same device
    is never parked behind a long file update. ``parallel=None`` reuses the
    Daecore-owned session route; fastembed's own spawn workers cannot see a
    runtime-registered custom encoder (gte) and one worker gives no parallelism.

    Resident-session outcomes feed the shared circuit breaker: a failure
    retires the residency (the daemon getter refuses to hand the session out
    again until the breaker allows a retry), a success closes it. A
    :class:`~daecore.inference.profile.circuit.ResidencyRefused` from a lazy
    resident handle passes through un-recounted — its owner already fed the
    breaker, and a cooldown deferral must not masquerade as a fresh failure.
    """
    if not texts:
        # Deletions, renames, and unchanged-content events embed nothing:
        # they must not resolve a resident session or touch the breaker.
        return []
    providers = _embedder_providers()
    owned = None
    model = document_embedder
    if model is None:
        # Spin on stderr so the wait is legible. On a non-TTY stream this
        # degrades to a single `label …` line then the result.
        with _term_task('loading embedder', stream=sys.stderr) as _t:
            owned = make_embedder(providers=providers, model_id=model_id)
            _t.stop(detail=model_id)
        model = owned
    from daecore.inference._locked_session import device_serialization
    from daecore.inference.profile.circuit import ResidencyRefused

    out = []
    try:
        for start in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[start:start + EMBED_BATCH_SIZE]
            with device_serialization(providers):
                out.extend(
                    model.embed(batch, batch_size=EMBED_BATCH_SIZE, parallel=None)
                )
    except ResidencyRefused:
        raise
    except Exception as exc:
        if owned is None:
            from daecore.inference.profile import ModelRole, circuit

            circuit.note_failure(
                ModelRole.CORPUS_EMBEDDING,
                f'{type(exc).__name__}: {exc}',
            )
        raise
    else:
        if owned is None and texts:
            from daecore.inference.profile import ModelRole, circuit

            circuit.note_success(ModelRole.CORPUS_EMBEDDING)
    finally:
        if owned is not None:
            del owned
    return out


def _embed_compat_mismatch(conn) -> str | None:
    """Why live chunk inserts may not embed into this index, or ``None``.

    The delta path embeds with the ACTIVE profile's corpus realization; those
    vectors may enter the served generation only when its complete execution
    identity matches the active corpus writer. Compatibility alone permits a
    query/corpus pairing; it does not permit mixing corpus realizations inside
    one generation.
    """
    stored = storage.get_meta(conn, "embed_compat_contract")
    stored_provider = storage.get_meta(conn, "corpus_embed_provider")
    stored_corpus = storage.get_meta(conn, "corpus_embed_realization")
    stored_query = storage.get_meta(conn, "query_embed_realization")
    if not all((stored, stored_provider, stored_corpus, stored_query)):
        return (
            "index has no complete embedding execution identity; live updates "
            "are paused until `daecore refresh --all` rebuilds it"
        )
    from daecore.inference.profile import (
        ModelRole,
        active_profile,
        get_compatibility_contract,
    )

    active = active_profile()
    contract = active.profile.embedding_compatibility
    corpus_placement = active.profile.placement(ModelRole.CORPUS_EMBEDDING)
    corpus = corpus_placement.realization
    query = active.profile.placement(ModelRole.QUERY_EMBEDDING).realization
    if stored != contract.contract_id:
        return (
            f"index vectors record embedding-compatibility contract {stored!r} "
            f"but the active profile serves {contract.contract_id!r}; live "
            "updates are paused until `daecore refresh --all` rebuilds the index"
        )
    registered = get_compatibility_contract(stored)
    if registered is None or not registered.approves_corpus(corpus):
        return (
            f"the active corpus-embedding realization {corpus!r} is not "
            f"approved by compatibility contract {stored!r}; run "
            "`daecore refresh --all`"
        )
    if (
        stored_provider != corpus_placement.provider
        or stored_corpus != corpus
        or stored_query != query
    ):
        return (
            "the active embedding execution does not match the realization "
            "that produced this index; live updates are paused until "
            "`daecore refresh --all` rebuilds the runtime/index pair"
        )
    return None


def _reembed_layout_drift(db_path: str) -> str | None:
    """Return why vector-only reuse cannot trust the stored structural layout."""

    try:
        conn = storage.open_db(db_path)
        try:
            stored_model = storage.get_meta(conn, "embedder_model")
            stored_dim = storage.get_meta(conn, "embedder_dim")
            if not stored_model or stored_dim is None:
                return "the existing index has no complete embedder layout identity"
            storage.verify_schema(
                conn,
                embed_dim=int(stored_dim),
                embedder_model=stored_model,
            )
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - uncertainty requires a full rebuild
        return f"the existing index layout is not current ({type(exc).__name__}: {exc})"
    return None


def _reembed_geometry_drift(db_path: str, geometry) -> str | None:
    try:
        conn = storage.open_db(db_path)
        try:
            mismatches = _geometry_meta_mismatches(conn, geometry)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - uncertainty requires a full rebuild
        return f"the existing passage geometry cannot be verified ({type(exc).__name__}: {exc})"
    if mismatches:
        return f"the existing passage geometry is not current ({mismatches})"
    return None


def _source_path_to_abs(config: Config, source_path: str) -> Path:
    stored = Path(source_path)
    if stored.is_absolute():
        return stored
    return Path(config.repo_root) / stored


def normalize_source_path(abs_path: Path | str, repo_root: Path) -> str:
    """POSIX repo-relative path matching the form stored in `chunks.source_path`.

    The watcher receives absolute OS-native paths from watchdog; chunks
    were inserted with `parsers.relpath(filepath, repo_root)` — POSIX
    forward-slash form. Round-tripping watchdog → DB requires applying
    the same transform here. Mismatch silently produces "all chunks new"
    on every event (the DELETE finds nothing to delete and the INSERT
    succeeds against a fresh chunk_id), so this helper is load-bearing.
    """
    from daecore.parsers import relpath as _parser_relpath
    return _parser_relpath(Path(abs_path), Path(repo_root))


def _matching_source(
    config: Config, abs_path: Path
) -> tuple[object, str] | None:
    """Find the first `[[sources]]` block matching `abs_path` (post-exclude).

    Returns `(source_config, normalized_source_path)` or None if no
    source matches OR every match is excluded by `exclude_globs`.

    First-match semantics: when multiple sources' globs cover the same
    file, the one declared first in its authority workspace stanza wins. Documented
    in README; `daecore doctor` warns on overlap. A full refresh walks all
    sources and dedupes via chunk_id, preserving today's
    behavior on the periodic-rebuild path.
    """
    from daecore.parsers import expand_paths
    abs_path = abs_path.resolve()
    for source in config.sources:
        for resolved in expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ):
            try:
                if resolved.resolve() == abs_path:
                    return source, normalize_source_path(abs_path, config.repo_root)
            except OSError:
                continue
    return None


def delta_update_for_file(
    config: Config,
    abs_path: Path,
    *,
    bump_watermark: bool = True,
    refresh_discovered_admission: bool = False,
    document_embedder=None,
) -> dict:
    """Apply a chunk-level diff for a single source file.

    Returns: `{action, source_path, inserted, deleted, unchanged, chunk_count}`
    where `action ∈ {'created', 'modified', 'deleted', 'no_match', 'no_chunks'}`.

    Semantics:
      - File missing on disk → DELETE all chunks where source_path matches.
      - File present + no chunks in DB → CREATE (insert all parsed chunks).
      - File present + chunks in DB → MODIFY (set diff by chunk_id).

    Atomicity: all DELETE/INSERT/meta updates run in a single SQLite
    transaction. On error, rollback leaves the index unchanged.

    `bump_watermark` (default True): advance the index-wide freshness
    meta (`indexed_at`/`indexed_at_micro`/`rebuild_nonce`) in this file's
    own transaction. The single-file watcher path needs per-file freshness,
    so it keeps the default. A batch planner sets it False and bumps once at
    the end so a mid-batch failure leaves the OLD watermark, letting a retry
    re-discover every still-modified file (the chunk/facet writes
    still commit per file regardless — only the watermark is deferred).

    `refresh_discovered_admission` is reserved for publication convergence,
    which supplies a config carrying a freshly approved receipt for this path.
    Ordinary watcher calls keep the default and therefore cannot inherit a
    stale admission decision.

    `document_embedder`: an already-resident corpus-embedding session (the
    daemon's watcher passes its singleton so each changed file stops paying a
    cold model load). None constructs and releases a dedicated session, the
    reconcile/CLI posture.

    Caller responsibility:
      - Hold `_rebuild_lock` to serialize against full rebuilds.
      - Result-cache invalidation is the caller's concern (see
        server._apply_delta_event).
    """
    abs_path = Path(abs_path)
    repo_root = Path(config.repo_root)
    file_exists = abs_path.exists() and abs_path.is_file()

    # Workspace scoping (global multi-workspace index). `config.workspace_id` is
    # set by `_resolve_workspace_config` for the workspace this file belongs to;
    # it namespaces every `storage.chunk_id` and tags inserted chunks so two
    # absorbed repos with an identical file at the same relative path keep
    # distinct rows in the shared index. None (single-repo) reproduces the
    # original 3-arg id + an unscoped SELECT/DELETE byte-for-byte.
    workspace_id = getattr(config, 'workspace_id', None)

    # Normalize path even when the file is gone — the DELETE path
    # still needs to know what `source_path` to target.
    source_path_str = normalize_source_path(abs_path, repo_root)

    parsed_chunks: list[dict] = []
    parser_evidence_chunks: list[dict] = []
    canonical_chunks: list[dict] = []
    overflow_parents: list[dict] = []
    geometry = None
    parse_outcome = None
    readmission_entries = []
    admission_allows_projection = True
    if file_exists:
        if refresh_discovered_admission:
            readmission_entries = [
                entry
                for entry in _ingestion_report_seed_entries(config)
                if entry.source_path == source_path_str
                and entry.entry_kind in {"admission", "walker"}
            ]
            if len(readmission_entries) != 1:
                raise DiscoveryInputsChangedError(
                    f"changed discovery-owned file {source_path_str!r} has no "
                    "unique admission or walker evidence; retry the build"
                )
            evidence = readmission_entries[0]
            admission_allows_projection = (
                evidence.entry_kind == "admission"
                and evidence.verdict == "admit"
            )
        if admission_allows_projection:
            match = _matching_source(config, abs_path)
            if match is None:
                return {
                    'action': 'no_match',
                    'source_path': source_path_str,
                    'inserted': 0, 'deleted': 0, 'unchanged': 0,
                    'chunk_count': 0,
                }
            source, source_path_str = match
            if refresh_discovered_admission and source.origin != "discovered":
                raise ValueError(
                    "only discovery-owned sources carry refreshed admission evidence"
                )

    file_is_projected = file_exists and admission_allows_projection
    if file_is_projected:
        parsed_chunks, parse_outcome = _parse_source_path(
            source, abs_path, repo_root,
        )
        parser_evidence_chunks = [dict(chunk) for chunk in parsed_chunks]
        from daecore.retrieval.build.identity import passage_geometry_for_config

        geometry = passage_geometry_for_config(config)
        canonical_chunks = geometry.canonicalize(parsed_chunks)
        # Only projected canonical rows may reach storage. A canonicalizer is
        # allowed to remove parser output (for example scalar hygiene).
        parsed_chunks = []

    effective_embedder = config.embedder_model

    # Resolve to the installed generation before the existence gate: under a
    # pointer layout the bare index_path does not exist, and bailing here
    # would silently kill every watcher delta until the next full refresh.
    from daecore.storage.index_generations import resolve_index_path

    db_path = str(resolve_index_path(Path(config.index_path)))
    if not Path(db_path).exists():
        # No index yet — nothing to delta against. Caller should run a
        # full build_index first.
        return {
            'action': 'no_index',
            'source_path': source_path_str,
            'inserted': 0, 'deleted': 0, 'unchanged': 0,
            'chunk_count': 0,
            'parse_outcome': (
                parse_outcome.to_dict() if parse_outcome is not None else None
            ),
        }

    conn = storage.open_db(db_path)
    try:
        if geometry is None:
            from daecore.retrieval.build.identity import passage_geometry_for_config

            geometry = passage_geometry_for_config(config)
        mismatched_geometry = _geometry_meta_mismatches(conn, geometry)
        if mismatched_geometry:
            raise storage.PassageGeometryMismatchError(
                "index passage geometry does not match the active tokenizer "
                f"contract ({mismatched_geometry}); run `daecore refresh --all`"
            )
        compat_fault = _embed_compat_mismatch(conn)
        if compat_fault:
            raise storage.EmbeddingCompatibilityMismatchError(compat_fault)
        # Scope the existing-row lookup by workspace when this is a global-index
        # delta. A bare `WHERE source_path = ?` would match a SIBLING workspace's
        # same-relative-path rows. The `AND workspace_id = ?` clause is added ONLY
        # when workspace_id is set — for single-repo (None) the legacy rows carry
        # `workspace_id IS NULL`, and `= NULL` matches nothing, so the unscoped
        # form is kept byte-identical (avoids the NULL-comparison trap).
        if workspace_id:
            rows = conn.execute(
                "SELECT id, rowid, content_type, origin, origin_subtype, "
                "corpus_state FROM chunks WHERE memory_id IS NULL "
                "AND source_path = ? AND workspace_id = ?",
                (source_path_str, workspace_id),
            ).fetchall()
            parent_rows = conn.execute(
                "SELECT id FROM chunk_parents WHERE source_path = ? AND workspace_id = ?",
                (source_path_str, workspace_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, rowid, content_type, origin, origin_subtype, "
                "corpus_state FROM chunks WHERE memory_id IS NULL "
                "AND source_path = ?",
                (source_path_str,),
            ).fetchall()
            parent_rows = conn.execute(
                "SELECT id FROM chunk_parents WHERE source_path = ?",
                (source_path_str,),
            ).fetchall()
        if not file_exists and not refresh_discovered_admission:
            discovered_admission = conn.execute(
                "SELECT 1 FROM ingestion_report_entries "
                "WHERE workspace_id = ? AND entry_kind = 'admission' "
                "AND source_path = ? AND origin = 'discovered' "
                "AND verdict = 'admit' LIMIT 1",
                (str(workspace_id or ''), source_path_str),
            ).fetchone()
            if discovered_admission is not None:
                raise storage.IngestionReportIntegrityError(
                    "a discovery-owned deletion requires fresh admission "
                    "evidence; run a full refresh"
                )
        existing_ids = {r['id']: r['rowid'] for r in rows}
        existing_id_set = set(existing_ids)
        existing_parent_ids = {str(row["id"]) for row in parent_rows}
        # The previous projection's parser entry tells a real edit from an
        # mtime-only touch through its input hash: True when the bytes hash
        # to what the previous projection parsed, False for changed bytes or
        # a first projection with no previous entry, None when the file is
        # not projected. The flag feeds the cold-start replay telemetry and
        # changes no projection decision.
        content_unchanged: bool | None = None
        if file_is_projected:
            previous_entry = conn.execute(
                "SELECT input_content_sha256 FROM ingestion_report_entries "
                "WHERE workspace_id = ? AND entry_kind = 'parser' "
                "AND source_name = ? AND source_path = ?",
                (str(workspace_id or ''), source.name, source_path_str),
            ).fetchone()
            previous_hash = (
                previous_entry['input_content_sha256']
                if previous_entry is not None else None
            )
            content_unchanged = bool(
                previous_hash is not None
                and parse_outcome is not None
                and parse_outcome.input_content_hash == previous_hash
            )
        # Search/filter-visible projection fields used to decide whether the
        # live searcher's cached rowid sets need invalidation.
        old_facets = {
            r['id']: (
                r['content_type'], r['origin'], r['origin_subtype'], r['corpus_state'],
            )
            for r in rows
        }

        # Facets belong to canonical semantic units. Residual model-window
        # children inherit that one stamp; classifying children independently
        # would make a source's label depend on the passage cut points.
        facets_restamped = False
        if file_is_projected and canonical_chunks:
            # Sections whose content survived the edit keep their stored
            # stamps (the classifier is keyed by content, and the cache is
            # invalidated by classifier identity); only new sections reach
            # the model, and the lazily loaded classifier never loads when
            # every section hits.
            _classify_and_stamp_facets(
                config,
                canonical_chunks,
                classifier=_load_ingest_classifier(config),
                facet_cache=_read_existing_facets(
                    conn,
                    workspace_id=str(workspace_id or '') or None,
                    source_path=source_path_str,
                ),
                workspace_id=workspace_id,
            )
            resolved_workspace_id = str(workspace_id or "")
            if not resolved_workspace_id:
                raise ValueError("incremental corpus projection requires a workspace id")
            for chunk in canonical_chunks:
                chunk["workspace_id"] = resolved_workspace_id
            from datetime import UTC, datetime

            from daecore.retrieval.projection import (
                CorpusProjector,
                read_previous_source_revisions,
            )
            from daecore.storage.schema import PROJECTION_VERSION

            projection_time = datetime.now(UTC).isoformat().replace("+00:00", "Z")
            CorpusProjector(
                projection_version=PROJECTION_VERSION,
                observed_at=projection_time,
                served_from=projection_time,
                previous_revisions=read_previous_source_revisions(conn),
            ).project_source(canonical_chunks, source)
            if geometry is None:
                raise AssertionError("projected source has no passage geometry")
            projection = geometry.project(canonical_chunks)
            parsed_chunks = projection.passages
            overflow_parents = projection.overflow_parents

        new_ids = [
            storage.resolve_chunk_id(chunk, workspace_id=workspace_id)
            for chunk in parsed_chunks
        ]
        new_id_set = set(new_ids)
        new_parent_ids = {
            str(parent.get("id") or parent.get("parent_id") or "") for parent in overflow_parents
        }
        if "" in new_parent_ids:
            raise ValueError("overflow parent requires a stable parent id")
        to_delete = existing_id_set - new_id_set
        to_insert = [
            c for c, cid in zip(parsed_chunks, new_ids, strict=True)
            if cid not in existing_id_set
        ]
        unchanged = existing_id_set & new_id_set
        unchanged_facet_ids = unchanged

        # Embed inserts BEFORE the transaction. ONNX inference can take
        # 100ms+ per chunk; doing it inside the transaction would hold
        # SQLite write locks longer than necessary.
        new_embeddings: dict[str, bytes] = {}
        if to_insert:
            texts = [c['content'] for c in to_insert]
            insert_ids = [
                storage.resolve_chunk_id(c, workspace_id=workspace_id)
                for c in to_insert
            ]
            # strict: ids and embeddings derive from the same to_insert list; a
            # short embed batch must raise, not mispair vectors against ids.
            for cid, emb in zip(
                insert_ids,
                _embed_delta_texts(
                    texts,
                    document_embedder=document_embedder,
                    model_id=effective_embedder,
                ),
                strict=True,
            ):
                new_embeddings[cid] = storage.pack_float32(emb)

        # Single transaction: apply all deletes + inserts atomically.
        cur = conn.cursor()
        cur.execute('BEGIN')
        try:
            report_workspace_id = str(workspace_id or '')
            previous_report = storage.verify_ingestion_report_summary(
                conn,
                report_workspace_id,
            )
            if refresh_discovered_admission:
                storage.refresh_ingestion_report_header(
                    conn,
                    previous_report_sha256=previous_report.report_sha256,
                    **_ingestion_report_header(config),
                )
            if file_is_projected:
                storage.upsert_ingestion_entries(
                    conn,
                    [
                        *readmission_entries,
                        *_ingestion_entries_for_parse(
                            config,
                            source,
                            abs_path,
                            parse_outcome,
                            parser_evidence_chunks,
                        ),
                    ],
                )
            elif file_exists and refresh_discovered_admission:
                # A present discovery-owned file can cease to be admissible.
                # Persist its fresh reject/walker evidence, remove the prior
                # parser/admit relationship, and project it as zero chunks.
                storage.upsert_ingestion_entries(conn, readmission_entries)
                storage.delete_ingestion_entries_for_path(
                    conn,
                    workspace_id=report_workspace_id,
                    source_path=source_path_str,
                    admitted_only=True,
                )
            else:
                storage.delete_ingestion_entries_for_path(
                    conn,
                    workspace_id=report_workspace_id,
                    source_path=source_path_str,
                    admitted_only=not refresh_discovered_admission,
                )
            for chunk_id_val in to_delete:
                rowid = existing_ids[chunk_id_val]
                # FTS5 + vec0 require explicit DELETE-by-rowid; CASCADE
                # only covers FK relationships, not virtual-table sidecars.
                cur.execute('DELETE FROM chunks_fts WHERE rowid = ?', (rowid,))
                cur.execute('DELETE FROM vec_chunks WHERE rowid = ?', (rowid,))
                cur.execute('DELETE FROM chunks WHERE id = ?', (chunk_id_val,))

            now_epoch = int(time.time())
            for parent_id in existing_parent_ids - new_parent_ids:
                cur.execute(
                    "DELETE FROM chunk_parents WHERE id = ?",
                    (parent_id,),
                )
            for parent in overflow_parents:
                storage.stage_chunk_parent(
                    conn,
                    chunk=parent,
                    now_epoch=now_epoch,
                )
            for chunk in to_insert:
                cid = storage.resolve_chunk_id(chunk, workspace_id=workspace_id)
                emb = new_embeddings[cid]
                storage.insert_chunk(
                    conn, chunk=chunk, embedding=emb, now_epoch=now_epoch,
                )

            # Re-stamp the facet + corpus_date columns of chunks that survived
            # the edit unchanged. Their content (and embedding) is identical, so
            # they were not re-inserted above — but a frontmatter transition may
            # have moved their deterministic facets / corpus_date. The stamped
            # values live on the matching parsed-chunk objects (mutated in place
            # by _classify_and_stamp_facets); persist them so a frontmatter-only
            # edit auto-repairs instead of leaving stale metadata until a full
            # rebuild. Done inside this transaction, before the freshness
            # watermarks bump, so the index is never marked fresh while stale.
            if unchanged_facet_ids:
                stamped_by_id = {
                    storage.resolve_chunk_id(c, workspace_id=workspace_id): c
                    for c in parsed_chunks
                }
                for cid in unchanged_facet_ids:
                    c = stamped_by_id.get(cid)
                    if c is None:
                        continue
                    storage.refresh_chunk_projection(
                        conn,
                        cid,
                        chunk=c,
                        now_epoch=now_epoch,
                    )
                    # Signal a cache invalidation only when a facet-FILTER
                    # column actually flipped. A corpus_date-only move is
                    # served fresh by the generation-bound result cache and must not
                    # force a vocab-cache reread on every no-op file touch.
                    new_facets = (
                        c.get('content_type'),
                        c.get('origin'),
                        c.get('origin_subtype'),
                        c.get('corpus_state'),
                    )
                    if old_facets.get(cid) != new_facets:
                        facets_restamped = True

            # Bump freshness watermarks so `_index_is_stale` doesn't
            # flag the index for rebuild on next process start. Preserve
            # `config_hash` — only changes when the config itself does.
            # Deferred (bump_watermark=False) for batch callers: bumping
            # here per file would mark the index fresh PAST a later file's
            # mtime, so if that file then fails the restart sweep skips it
            # while the index looks current. The chunk/facet writes above
            # still commit per file — only the watermark waits for the whole
            # batch to succeed.
            if bump_watermark:
                from uuid import uuid4 as _uuid4
                storage.set_meta(conn, 'indexed_at', str(now_epoch))
                storage.set_meta(conn, 'indexed_at_micro', repr(time.time()))
                storage.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
            if refresh_discovered_admission:
                storage.set_meta(
                    conn,
                    _ws_source_manifest_key(report_workspace_id),
                    json.dumps(_workspace_manifest_payload(
                        config.sources,
                        config.admission_report,
                    )),
                )
                storage.set_meta(
                    conn,
                    _ws_discovery_inventory_key(report_workspace_id),
                    json.dumps(
                        _frozen_discovery_inventory(config),
                        sort_keys=True,
                        separators=(',', ':'),
                    ),
                )
            storage.finalize_ingestion_report(
                conn,
                report_workspace_id,
                changed_paths=(source_path_str,),
                previous_report_sha256=previous_report.report_sha256,
            )
            from daecore.memory.projection_outbox import (
                enqueue_query_result_withdrawals,
            )

            # The corpus row deletion and its durable handoff to the memory
            # owner are one index transaction.  The worker removes delivered
            # links later, so store contention cannot turn a committed file
            # update into a failed watcher event.
            enqueue_query_result_withdrawals(conn, to_delete)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        # Determine action label for the SSE event consumer.
        if not file_exists:
            action = 'deleted'
        elif not file_is_projected:
            action = 'no_chunks'
        elif not existing_id_set:
            action = 'created'
        elif to_insert or to_delete:
            action = 'modified'
        else:
            action = 'no_chunks'  # no-op (e.g., file touched but content unchanged)

        # `inserted_ids` / `deleted_ids` let the SSE consumer animate the
        # affected chunks without refetching and diffing the whole index.
        inserted_ids = [
            storage.resolve_chunk_id(c, workspace_id=workspace_id)
            for c in to_insert
        ]
        deleted_ids = list(to_delete)

        result = {
            'action': action,
            'source_path': source_path_str,
            'inserted': len(to_insert),
            'deleted': len(to_delete),
            'unchanged': len(unchanged),
            'chunk_count': storage.get_chunk_count(conn),
            'inserted_ids': inserted_ids,
            'deleted_ids': deleted_ids,
            'parse_outcome': (
                parse_outcome.to_dict() if parse_outcome is not None else None
            ),
            # True when an unchanged chunk's facet-filter columns moved on a
            # zero-insert edit (for example, a frontmatter state flip) — the
            # watcher uses it to invalidate the searcher's facet-rowid cache,
            # which inserted/deleted counts alone would miss.
            'facets_restamped': facets_restamped,
            # True when this occurrence's bytes hash to what the previous
            # projection parsed, so the replay did no useful work; False for
            # changed bytes or a first projection; None when the file was
            # not projected.
            'content_unchanged': content_unchanged,
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return result


def unchanged_source_projection(config: Config, abs_path: Path) -> dict | None:
    """The no-op delta result for a file the index already projected, else None.

    The watcher asks this before re-admission and the delta. A file whose bytes
    hash to the input the parser entries of its owning source recorded changes
    no projection: a policy change rebuilds the whole workspace and never
    arrives as a single file event. The owning source is resolved exactly as
    the delta resolves it, so a file another `[[sources]]` block now owns is
    re-projected under that block, and an index whose embedding identity no
    longer matches the active profile is left to the delta, whose refusal
    pauses the watcher. The result carries the same fields as
    `delta_update_for_file` so the caller records the replay exactly as a
    delta; ``unchanged`` counts the file's live chunks and ``chunk_count`` the
    index total. None means changed, new, deleted, re-owned, unreadable, or
    unknown — every case the delta must see — so a failed read here costs one
    delta, never a missed edit.
    """
    abs_path = Path(abs_path)
    if not abs_path.is_file():
        return None
    try:
        match = _matching_source(config, abs_path)
    except OSError:
        return None
    if match is None:
        return None
    source, source_path = match
    digest = _file_sha256_for_delta(abs_path)
    if digest is None:
        return None
    from daecore.storage.index_generations import resolve_index_path

    workspace_id = str(getattr(config, 'workspace_id', None) or '')
    try:
        db_path = resolve_index_path(Path(config.index_path))
        if not db_path.exists():
            return None
        conn = storage.open_db_readonly(str(db_path), allow_wal=True)
    except Exception:  # noqa: BLE001 - an unreadable index is the delta's to report
        return None
    try:
        if _embed_compat_mismatch(conn):
            return None
        rows = conn.execute(
            "SELECT input_content_sha256 FROM ingestion_report_entries "
            "WHERE workspace_id = ? AND entry_kind = 'parser' "
            "AND source_name = ? AND source_path = ?",
            (workspace_id, source.name, source_path),
        ).fetchall()
        if not rows or any(row[0] != digest for row in rows):
            return None
        if workspace_id:
            unchanged = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL "
                "AND source_path = ? AND workspace_id = ?",
                (source_path, workspace_id),
            ).fetchone()[0]
        else:
            unchanged = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL "
                "AND source_path = ?",
                (source_path,),
            ).fetchone()[0]
        chunk_count = storage.get_chunk_count(conn)
    except Exception:  # noqa: BLE001 - fall through to the delta
        return None
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return {
        'action': 'no_chunks',
        'source_path': source_path,
        'inserted': 0,
        'deleted': 0,
        'unchanged': int(unchanged),
        'chunk_count': int(chunk_count),
        'inserted_ids': [],
        'deleted_ids': [],
        'parse_outcome': None,
        'facets_restamped': False,
        'content_unchanged': True,
    }


def delta_update_discovered_file(
    config: Config,
    abs_path: Path,
    *,
    bump_watermark: bool = True,
    document_embedder=None,
) -> tuple[dict, Config]:
    """Re-admit and apply one convention-discovered filesystem event.

    The returned config carries the patched admission receipt and synthesized
    source set. Callers that process later events must retain it; otherwise a
    newly admitted directory would disappear from their routing state.
    """

    if getattr(config, "admission_report", None) is None:
        raise ValueError("single-file discovery admission requires a receipt")
    sources = tuple(config.sources)
    declared_sources = tuple(
        source for source in sources if source.origin != "discovered"
    )
    discovered_subtypes = {
        source.origin_subtype
        for source in sources
        if source.origin == "discovered" and source.origin_subtype is not None
    }
    if len(discovered_subtypes) == 1:
        subtype = next(iter(discovered_subtypes))
    else:
        subtype = "cascade" if declared_sources else "convention"
    abs_path = Path(abs_path)
    source_path = normalize_source_path(abs_path, Path(config.repo_root))
    updated = _reconcile_discovered_admission(
        config,
        source_path,
        present=abs_path.is_file(),
    )
    updated = dataclasses.replace(
        updated,
        sources=declared_sources + _sources_from_admission_report(
            Path(updated.repo_root),
            updated.admission_report,
            subtype=subtype,
            reserved_names=tuple(source.name for source in declared_sources),
        ),
    )
    result = delta_update_for_file(
        updated,
        abs_path,
        bump_watermark=bump_watermark,
        refresh_discovered_admission=True,
        document_embedder=document_embedder,
    )
    return result, updated


def _bump_index_watermark(config: Config) -> None:
    """Advance the index-wide freshness meta in its own transaction.

    Called once at the END of a batched incremental refresh, after every
    changed AND deleted file applied successfully. Splitting the watermark
    out of the per-file deltas (which run with `bump_watermark=False`) keeps
    the freshness marker behind the OLD value for the whole batch — so a
    mid-batch failure leaves a watermark that still predates every modified
    file, and the next refresh re-discovers and re-applies them. Re-applying
    an already-committed delta is idempotent (content-derived chunk_id), so
    the retry converges on the same index a full rebuild would produce.
    """
    from daecore.storage.index_generations import resolve_index_path
    db_path = str(resolve_index_path(Path(config.index_path)))
    if not Path(db_path).exists():
        # Index vanished between the deltas and the bump — do not recreate an
        # empty file just to stamp a watermark; the caller already handles a
        # disappeared index by falling back to a full rebuild. Resolve the
        # pointer first: under the generational layout the bare index.db is
        # retired, so a raw gate here would always early-return and the
        # freshness watermark would never advance.
        return
    conn = storage.open_db(db_path)
    try:
        from uuid import uuid4 as _uuid4
        now_epoch = int(time.time())
        cur = conn.cursor()
        cur.execute('BEGIN')
        try:
            storage.set_meta(conn, 'indexed_at', str(now_epoch))
            storage.set_meta(conn, 'indexed_at_micro', repr(time.time()))
            storage.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
            conn.commit()
        except Exception:
            conn.rollback()
            raise
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _read_existing_embeddings(
    conn,
    embedder_model: str | None = None,
    embed_dim: int | None = None,
) -> dict[str, bytes]:
    """Read {chunk_id: embedding} from the existing index for cache reuse.

    Cache is invalidated (returned empty) if the stored embedder model,
    dim, or dense sequence-budget geometry (`embedder_max_seq`) doesn't
    match the current one — old vectors aren't comparable. A clamp change
    (e.g. `DENSE_SEQUENCE_BUDGET` 512->1024) alters neither model id nor
    dim, so the geometry check is what catches it; a missing
    `embedder_max_seq` (an index built before this field existed) is
    treated as a mismatch so a pre-fix index self-heals its geometry on
    the very next warm rebuild instead of silently reusing 512-truncated
    vectors forever.

    Explicit `embedder_model` / `embed_dim` parameters honor
    `Config.embedder_model`. Defaults to env-time constants when no
    Config is threaded through (rare).
    """
    from daecore.config.schema import _effective_embedder_max_seq
    eff_model = embedder_model or storage.EMBED_MODEL
    eff_dim = embed_dim if embed_dim is not None else storage.EMBED_DIM
    eff_max_seq = _effective_embedder_max_seq(eff_model)
    try:
        old_model = storage.get_meta(conn, 'embedder_model')
        old_dim = storage.get_meta(conn, 'embedder_dim')
        old_max_seq = storage.get_meta(conn, 'embedder_max_seq')
    except Exception:
        return {}
    if (
        old_model != eff_model
        or old_dim != str(eff_dim)
        or old_max_seq != str(eff_max_seq)
    ):
        if old_model is not None:
            term.step(
                'info',
                'vector cache invalidated',
                detail=(
                    f'{old_model}/{old_dim}/{old_max_seq} -> '
                    f'{eff_model}/{eff_dim}/{eff_max_seq}'
                ),
                stream=sys.stderr,
            )
        return {}
    try:
        rows = conn.execute(
            "SELECT chunks.id, vec_chunks.embedding "
            "FROM chunks JOIN vec_chunks ON chunks.rowid = vec_chunks.rowid"
        ).fetchall()
    except Exception:
        return {}
    cache = {}
    for r in rows:
        blob = r['embedding']
        if blob is None:
            continue
        cache[r['id']] = bytes(blob)
    return cache


def _read_existing_facets(
    conn,
    *,
    workspace_id: str | None = None,
    source_path: str | None = None,
) -> dict[str, object]:
    """Read ``{chunk_id: FacetStamps}`` of classifier-derived stamps from the
    existing index, for warm-rebuild reuse (see `_classify_and_stamp_facets`).

    Only classifier-derived rows are cached (``classifier_version`` NOT NULL);
    deterministic frontmatter stamps are cheap to
    recompute and carry no classifier_version. Reuse is gated downstream on the
    cached (classifier_version, tau_version) matching the live classifier, so a
    model or threshold update invalidates every entry. A full rebuild reads the
    whole index; a single-file delta narrows the read to its own workspace and
    source path so an edit re-classifies only the sections it changed.
    Fail-soft: any read error returns an empty cache, so the caller just
    re-classifies.
    """
    from daecore.inference.classifier import FacetStamps
    where = "classifier_version IS NOT NULL"
    params: list[str] = []
    if source_path is not None:
        where += " AND source_path = ?"
        params.append(source_path)
    if workspace_id:
        where += " AND workspace_id = ?"
        params.append(workspace_id)
    try:
        rows = conn.execute(
            "SELECT id, content_types, facet_posteriors, classifier_version, "
            "tau_version, content, source_path, section_path, workspace_id "
            f"FROM chunks WHERE {where} UNION ALL "
            "SELECT id, content_types, facet_posteriors, classifier_version, "
            "tau_version, content, source_path, section_path, workspace_id "
            f"FROM chunk_parents WHERE {where}",
            [*params, *params],
        ).fetchall()
    except Exception:
        return {}
    out: dict[str, object] = {}
    for r in rows:
        stamp = FacetStamps(
            content_types=tuple(storage.decode_content_types(r['content_types'])),
            posteriors=storage.decode_posteriors(r['facet_posteriors']),
            classifier_version=r['classifier_version'],
            tau_version=r['tau_version'],
        )
        out[r['id']] = stamp
        # Overflow storage ids bind logical atom identity. Facet planning runs
        # on canonical units before passage projection, so retain the legacy
        # content key as a cache alias for that pre-projection boundary.
        out[storage.chunk_id(
            r['content'],
            r['source_path'] or '',
            r['section_path'],
            workspace_id=r['workspace_id'],
        )] = stamp
    return out


def _read_existing_memory_embeddings(
    conn,
    embedder_model: str | None = None,
    embed_dim: int | None = None,
) -> dict[str, bytes]:
    """Read ``{record_content: embedding}`` for the existing memory rows, so a
    warm rebuild re-projects unchanged memories without re-embedding them.

    Keyed by RAW content (not the row's memory reference): identical text always
    embeds identically, and a content edit is a cache miss by construction —
    no stale vector can survive an edit. Invalidated (empty) on an embedder
    model/dim/geometry change, exactly like `_read_existing_embeddings`
    (including the same invalidate-on-absent-`embedder_max_seq` policy for a
    pre-fix index). Fail-soft: any read error returns an empty cache, so the
    memory pass just re-embeds.
    """
    from daecore.config.schema import _effective_embedder_max_seq
    eff_model = embedder_model or storage.EMBED_MODEL
    eff_dim = embed_dim if embed_dim is not None else storage.EMBED_DIM
    eff_max_seq = _effective_embedder_max_seq(eff_model)
    try:
        old_model = storage.get_meta(conn, 'embedder_model')
        old_dim = storage.get_meta(conn, 'embedder_dim')
        old_max_seq = storage.get_meta(conn, 'embedder_max_seq')
    except Exception:
        return {}
    if (
        old_model != eff_model
        or old_dim != str(eff_dim)
        or old_max_seq != str(eff_max_seq)
    ):
        return {}
    try:
        rows = conn.execute(
            "SELECT chunks.content, vec_chunks.embedding "
            "FROM chunks JOIN vec_chunks ON chunks.rowid = vec_chunks.rowid "
            "WHERE chunks.source = 'memory'"
        ).fetchall()
    except Exception:
        return {}
    out: dict[str, bytes] = {}
    for r in rows:
        blob = r['embedding']
        if blob is None:
            continue
        out[r['content']] = bytes(blob)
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
    declared `[[sources]]` entry suffers when its content is a NON-walker
    suffix (`.rst`, code, yaml, adoc) that the discovery lane cannot re-admit
    (`auto_init.walker` only sweeps `{.md,.txt,.jsonl}`). Surfaced so the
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
                    p.is_file() for p in expand_paths(
                        source.path, source.path_glob, source.glob,
                        source.recursive, cfg.repo_root,
                        exclude_globs=source.exclude_globs,
                    )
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
    over non-markdown content (`docs/**/*.rst`, code, yaml) can silently
    collapse to zero matches (dir rename / glob typo) while a stray README
    keeps the discovery lane — and therefore the WHOLE workspace — non-empty.
    The whole-index empty guard keys off total-zero, so it never fires; the
    rebuild's delete-before-reinsert then wipes every row that source
    contributed, and the discovery lane cannot re-admit those suffixes
    (`auto_init.walker` = `{.md,.txt,.jsonl}`). Result: indexed knowledge gone,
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
            f' (previously contributed {prev} indexed row(s))' if prev else ''
        )
        term.step(
            'warn',
            'declared source matched no files',
            detail=(
                f'{name!r} in workspace {workspace_id!r}{prev_note}; '
                f'{other_chunk_count} chunk(s) still resolve from other sources'
            ),
            stream=sys.stderr,
        )
    if not collapsed:
        return
    names = ", ".join(f"{n!r} ({c} row(s))" for n, c in collapsed)
    if allow_empty:
        term.step(
            'warn',
            'source removal explicitly allowed',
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


def build_index(config: Config) -> dict:
    """Full corpus rebuild — the single convenience entry point.

    Thin wrapper over the SOLE build core (`build_global_index`): loads the
    workspace registry and rebuilds every registered workspace into the shared
    index. A single-repo user is the N=1 degenerate case (one absorbed
    workspace), so there is no separate single-repo build path.

    The build core owns atomicity (temp-build + atomic swap, strictly safer than
    the old in-place snapshot/restore — the live index is never touched until the
    swap) and the empty-rebuild guard (`DAECORE_ALLOW_EMPTY_REBUILD=1` relaxes
    it).

    Raises if no workspace has been absorbed yet — `daecore absorb` (or the
    confirm-gated `daecore install`) is the deliberate intake that registers the
    first workspace. In steady state this is unreachable: an index exists only
    after an absorb, so any caller holding a populated index already has a
    registry.
    """
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.workspaces:
        raise EmptyRebuildError(
            "no workspace registered — nothing to build. Run `daecore absorb` "
            "here first (or `daecore install`) to intake this repo as a "
            "workspace; `daecore refresh` then rebuilds the shared index."
        )
    result = build_global_index(config, registry)
    return result


def reembed_index(
    config: Config,
    *,
    generation_activator: (
        Callable[..., object] | None
    ) = None,
) -> dict:
    """Re-embed every existing chunk's stored content with the configured
    embedder, swapping ONLY the dense vectors + embedder meta.

    Skips re-parse and re-classification: chunks, FTS/BM25, facet stamps, graph
    references, and memory rows are content-derived and embedder-independent,
    so they are preserved verbatim. This is the fast path for an embedder swap
    (an embedder change is not a content change) — it halves a refresh by
    skipping the parser + classifier passes.

    Falls back to a full ``build_index`` in two cases: (1) no existing
    populated index (nothing to re-embed from), and (2) the corpus drifted
    since the last build (``_reembed_content_drift`` — modified/added/removed
    sources). Case 2 is the safety guard: re-vectoring existing chunks while
    advancing the freshness markers would otherwise stamp stale text as
    current, so a full build (which re-reads sources AND swaps the embedder)
    runs instead.

    Atomicity: re-vectors a fresh GENERATION copy of the serving index
    (``VACUUM INTO``), installed by atomic pointer flip only after the swap
    transaction commits and quick_check passes — the serving file is never
    written, so any failure simply discards the copy. The vector swap +
    embedder-meta update run in ONE transaction (vec0 DDL is transactional).

    A live daemon notices the pointer flip on its next request and reopens
    the new generation (server generation check); older daemons serve the
    prior generation until restarted.
    """
    from daecore.storage import index_generations as gens

    started = time.perf_counter()
    base_path = Path(config.index_path)
    db_path = str(gens.resolve_index_path(base_path))
    if not _existing_index_is_populated(db_path):
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail='no populated index exists to re-embed',
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)

    layout_drift = _reembed_layout_drift(db_path)
    if layout_drift is not None:
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail=str(layout_drift),
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)

    # Content-drift guard: reembed re-vectors the EXISTING chunks and never
    # re-reads sources. If the corpus changed since the last build, advancing
    # the freshness markers (config_hash + indexed_at) would stamp stale text
    # as current — a green refresh hiding wrong recall. A full build is the
    # right action then (it picks up the content AND the embedder swap), so
    # fall back to it rather than silently re-vectoring stale content. The
    # check resolves workspaces without an admission session, so it may run
    # ahead of the residency gate below; it has to, because its fallback
    # re-gates as FULL.
    drift = _reembed_content_drift(config)
    if drift is not None:
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail=f'{drift}; re-embed-only does not re-read sources',
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)

    # Residency gate — after the two full-build fallbacks (which re-gate as
    # FULL inside build_index) and before this path's own embedder load. A
    # reembed re-vectors every chunk, so it escalates like a heavy build.
    _residency_gate(config, residency.BuildClass.REEMBED)

    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)
    from daecore.retrieval.build.identity import (
        embedding_semantic_sha256_for_config,
        passage_geometry_for_config,
        stage_embedder_bundle,
    )

    staged_bundle = stage_embedder_bundle(effective_embedder)
    geometry = passage_geometry_for_config(
        config,
        embedder_bundle_path=staged_bundle,
    )
    geometry_drift = _reembed_geometry_drift(db_path, geometry)
    if geometry_drift is not None:
        term.step(
            'warn',
            're-embed expanded to full refresh',
            detail=str(geometry_drift),
            stream=sys.stderr,
        )
        return _reembed_full_fallback(config, generation_activator)
    embedding_fingerprint = embedding_semantic_sha256_for_config(
        config,
        embedder_bundle_path=staged_bundle,
    )
    with gens.generation_lease(base_path):
        gens.refuse_next_generation_candidate(base_path)
        target = gens.begin_generation(base_path)
        storage.snapshot_index_copy(db_path, target)
        try:
            result = _reembed_core(
                config,
                str(target),
                effective_embedder,
                effective_dim,
                embedding_fingerprint=embedding_fingerprint,
            )
            source_rebuild_nonce = result.pop('_source_rebuild_nonce', None)
            if generation_activator is None:
                gens.commit_generation(
                    base_path, target,
                )  # quick_check + atomic pointer flip
            else:
                generation_activator(
                    base_path,
                    target,
                    None,
                    expected_source_rebuild_nonce=source_rebuild_nonce,
                    source_drift_validator=lambda: _reembed_content_drift(config),
                )
        except BaseException as exc:
            # A commit failure at or after the pointer replacement may leave
            # the pointer naming this generation; deleting it then strands
            # every reader on a dangling pointer that forbids legacy fallback.
            # Only a provably pre-commit failure discards the target.
            if not gens.generation_may_be_referenced(exc):
                _discard_generation(target)
            raise
        gens.prune_generations(base_path)

    duration_ms = (time.perf_counter() - started) * 1000
    result[LAST_INDEX_DURATION_MS_META] = duration_ms
    _record_last_index_duration(str(target), duration_ms)
    return result


def _reembed_full_fallback(config: Config, generation_activator) -> dict:
    """Keep paired activation when re-embed must widen to a full rebuild."""
    if generation_activator is None:
        return build_index(config)
    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.workspaces:
        raise EmptyRebuildError(
            "no workspace registered — nothing to rebuild for profile activation"
        )
    return build_global_index(
        config,
        registry,
        generation_activator=generation_activator,
    )


def _reembed_core(
    config: Config,
    db_path: str,
    effective_embedder: str,
    effective_dim: int,
    *,
    embedding_fingerprint: str | None = None,
) -> dict:
    """Re-vector body: read every chunk's content, re-embed through the owned
    model route, and
    atomically swap ``vec_chunks`` + embedder meta. Caller (``reembed_index``)
    owns the snapshot/restore wrapper."""
    conn = storage.open_db(db_path)
    try:
        rows = conn.execute(
            'SELECT rowid AS rid, content FROM chunks ORDER BY rowid'
        ).fetchall()
        rowids = [r['rid'] for r in rows]
        texts = [r['content'] for r in rows]
        source_rebuild_nonce = storage.get_meta(conn, 'rebuild_nonce')

        # Filtered so the printed list is what embedding actually runs on —
        # a demoted provider printed as active is a silent-downgrade report.
        providers = _embed_providers_for_model(effective_embedder)
        if providers:
            from daecore.term import emit_line
            emit_line(f"  embedder providers: {providers}", stream=sys.stderr)
        with _term_task('Loading embedder', stream=sys.stderr) as _t:
            model = make_embedder(providers=providers, model_id=effective_embedder)
            _t.stop(detail=effective_embedder)
        vectors: list[bytes] = []
        with Progress('Re-embedding index', len(texts)) as progress:
            # parallel=None reuses the owned model route, matching the full-build
            # vector stage without spawning fastembed workers.
            for k, emb in enumerate(
                model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None)
            ):
                vectors.append(storage.pack_float32(emb))
                progress.update(k + 1)
        del model
        if len(vectors) != len(rowids):
            raise RuntimeError(
                f"re-embed produced {len(vectors)} vectors for "
                f"{len(rowids)} chunks; aborting the swap"
            )

        now_epoch = int(time.time())
        from uuid import uuid4 as _uuid4
        cur = conn.cursor()
        cur.execute('BEGIN')
        try:
            storage.recreate_vec_chunks(conn, effective_dim)
            for rowid, vec in zip(rowids, vectors, strict=True):
                storage.insert_chunk_vector(conn, rowid, vec)
            from daecore.config.schema import _effective_embedder_max_seq
            from daecore.inference.model.registry import embed_model_fingerprint
            storage.set_meta(conn, 'embedder_model', effective_embedder)
            storage.set_meta(
                conn,
                'embedder_fingerprint',
                embed_model_fingerprint(effective_embedder),
            )
            storage.set_meta(conn, 'embedder_dim', str(effective_dim))
            storage.set_meta(
                conn, 'embedder_max_seq',
                str(_effective_embedder_max_seq(effective_embedder)),
            )
            if embedding_fingerprint is None:
                from daecore.retrieval.build.identity import (
                    embedding_semantic_sha256_for_config,
                )

                embedding_fingerprint = embedding_semantic_sha256_for_config(config)
            storage.set_meta(
                conn,
                'embedding_semantic_sha256',
                embedding_fingerprint,
            )
            from daecore.inference.profile import ModelRole, active_profile

            active = active_profile().profile
            corpus = active.placement(ModelRole.CORPUS_EMBEDDING)
            query = active.placement(ModelRole.QUERY_EMBEDDING)
            for key, value in (
                (
                    'embed_compat_contract',
                    active.embedding_compatibility.contract_id,
                ),
                ('corpus_embed_provider', corpus.provider),
                ('corpus_embed_realization', corpus.realization),
                ('query_embed_realization', query.realization),
                ('execution_profile', active.profile_id),
            ):
                storage.set_meta(conn, key, str(value))
            storage.set_meta(conn, 'indexed_at', str(now_epoch))
            storage.set_meta(conn, 'indexed_at_micro', repr(time.time()))
            storage.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
            # Match the full-build hash authority: a global index keys staleness
            # off registry_signature, while a single
            # repo off index_signature. Writing the wrong one here makes the
            # next refresh see a config-hash mismatch and discard the reembed
            # with a full rebuild.
            config_sig = (
                (config.registry_signature or '') if config.is_global
                else config.index_signature()
            )
            storage.set_meta(conn, 'config_hash', config_sig)
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        n = storage.get_chunk_count(conn)
        return {
            'chunk_count': n,
            'cached': 0,
            'embedded': len(texts),
            'mode': 'reembed',
            '_source_rebuild_nonce': source_rebuild_nonce,
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _discard_generation(target: Path) -> None:
    """Best-effort removal of an uncommitted generation file + its sidecars."""
    for f in (target, Path(str(target) + '-wal'), Path(str(target) + '-shm')):
        try:
            f.unlink()
        except OSError:
            pass


def _residency_profile_path(config: Config) -> Path:
    """Home-derived residency-profile location, shared by the build gate (reader)
    and the post-build measured writer. Sits beside the served index so the
    reader in the gate and the writer after a proven build resolve the same
    path from the same config."""
    return Path(config.index_path).parent / 'residency-profile.json'


def _residency_gate(config: Config, build_class, *, embedder_providers=None):
    """Decide model residency for a resource-heavy build BEFORE any model session
    can exist, escalating to the offline maintenance path when a live build
    cannot fit its models.

    Called ahead of workspace resolution on purpose: the admission Stage-3
    embedder is the earliest session a build constructs, so the escalation check
    has to fire before the first `_resolve_workspace_config`, or a live build
    could load a model it was about to be told it has no room for. The one
    resolution that precedes the gate is the re-embed content-drift check: it
    keeps `embed_for_admission` False, so no session exists, and its verdict
    decides which build class is gated. Under an
    already-offline-postured context the daemon is fenced and this build owns the
    machine, but an offline verdict still refuses because the fence cannot
    manufacture memory. DELTA/scoped builds are never gated (an incremental
    update never escalates); see `build_workspace_index`."""
    snapshot = probe_memory_snapshot(refresh=True)
    vram_reserve, ram_reserve = residency.resolve_reserves(snapshot)
    profile = residency.load_residency_profile(_residency_profile_path(config))
    # Consult a stored coresidency proof only when it was measured under THIS
    # build's embedder. perf_sig is '{embedder_model}|seq...|kind|clf': the
    # embedder id is known here, but the classifier/provider tail is not (no
    # session exists yet at the gate), so a prefix match on the embedder id is
    # the honest gate-time consistency check. A model swap otherwise leaves a
    # stale proof that would wrongly widen a constrained host to coresident.
    profile = residency.profile_for_embedder(
        profile,
        getattr(config, 'embedder_model', None),
    )
    providers = embedder_providers or _embed_providers_for_model(
        getattr(config, 'embedder_model', None) or storage.EMBED_MODEL,
    )
    decision = residency.decide(
        build_class,
        snapshot,
        vram_reserve_mb=vram_reserve,
        ram_reserve_mb=ram_reserve,
        profile=profile,
        override=envconf.get('DAECORE_RESIDENCY'),
        embedder_target=residency.embedder_target_for_providers(providers),
    )
    if decision.mode is not residency.ResidencyMode.OFFLINE_REQUIRED:
        return decision

    # A live build hands this verdict to the automatic offline route. A build
    # already inside that route must still refuse: stopping the daemon removes
    # competition but cannot manufacture host RAM or accelerator capacity.
    raise residency.ResidencyEscalationRequired(decision)


def _read_ingest_perf_record(index_path) -> dict | None:
    """The stored `ingest_perf` telemetry record from a served index, or None.

    Read-only and best-effort: an absent index, an unreadable meta, or malformed
    JSON all collapse to None so the residency-profile decision degrades to 'no
    baseline' rather than crashing a build."""
    try:
        path = Path(index_path)
        if not path.exists():
            return None
        conn = storage.open_db(str(path))
        try:
            raw = storage.get_meta(conn, INGEST_PERF_META)
        finally:
            conn.close()
        if not raw:
            return None
        rec = json.loads(raw)
        return rec if isinstance(rec, dict) else None
    except Exception:  # noqa: BLE001 — baseline read must never break a build
        return None


def _maybe_write_residency_profile(
    config: Config, classifier, *, measured: dict, prior_perf: dict | None,
) -> None:
    """Persist a measured coresidency proof after a healthy coresident build.

    Health mirrors the doctor's ingest-perf convention: a measured per-chunk
    time (with at least `_INGEST_PERF_MIN_CHUNKS` chunks, so warmup noise is
    excluded) that has not regressed against the pre-build best recorded under
    the SAME stack signature. No measured embed throughput ⇒ nothing is proven ⇒
    no profile is written (so tiny stub builds never write one)."""
    sig = _ingest_perf_sig(config.embedder_model, classifier)
    prior_best: dict = {}
    if isinstance(prior_perf, dict) and prior_perf.get('sig') == sig:
        prior_best = dict(prior_perf.get('best') or {})

    embed_n = int(measured.get('embed_n') or 0)
    embed_last = measured.get('embed_ms') if embed_n >= _INGEST_PERF_MIN_CHUNKS else None
    if not _coresident_perf_not_degraded(embed_last, prior_best.get('embed_ms')):
        return  # unmeasured or regressed embed throughput ⇒ not proven
    classify_n = int(measured.get('classify_n') or 0)
    classify_last = (
        measured.get('classify_ms') if classify_n >= _INGEST_PERF_MIN_CHUNKS else None
    )
    if classify_last is not None and not _coresident_perf_not_degraded(
        classify_last, prior_best.get('classify_ms')
    ):
        return  # classify regressed ⇒ not proven

    residency.save_residency_profile(
        _residency_profile_path(config),
        residency.ResidencyProfile(
            version=residency.RESIDENCY_PROFILE_VERSION,
            perf_sig=sig,
            coresident_proven=True,
            measured_at=time.time(),
        ),
    )


def _memory_store_watermark(config: Config) -> dict:
    """Observe the memory store's projection watermark as publication evidence.

    Strictly an observation: the corpus reconcile never consumes, acknowledges,
    or clears a canonical projection obligation — those belong to the projection
    worker alone. A store that cannot report identity records absent evidence
    rather than failing a build.
    """
    try:
        from daecore.memory.store import MemoryStore

        # Publication evidence is a read.  A corpus-only installation must not
        # gain an empty canonical memory store merely because a build recorded
        # its completion watermark; doing so creates classifier migration debt
        # for data that does not exist.
        store = MemoryStore(config, create=False)
        try:
            snapshot = store.read_identity_snapshot()
        finally:
            # Close the observation handle: an open store.enc blocks file
            # replacement (restore/import) for the rest of this process on
            # Windows.
            store.close()
    except Exception as exc:  # noqa: BLE001 - evidence is never a gate
        return {'unavailable': f'{type(exc).__name__}: {exc}'}
    return {
        key: snapshot.get(key)
        for key in (
            'record_count',
            'projection_outbox_count',
            'projection_outbox_max_seq',
            'schema_version',
            'semantic_sha256',
        )
    }


def _journal_full_build_query_withdrawals(
    *,
    serving: str | Path,
    target: str | Path,
    encryption_key: bytes | None,
) -> set[str]:
    """Carry pending work and journal the full-build corpus difference.

    This runs before the pointer flip.  The full build already paid for a
    complete corpus walk, so comparing exact identities here adds no scan to
    ordinary foreground mutation.  The target transaction is the durable
    handoff; the canonical memory store is never opened by the indexer.
    """
    from daecore.memory.projection_outbox import (
        carry_query_result_withdrawals,
        enqueue_query_result_withdrawals,
    )

    target_conn = storage.open_db(target, encryption_key=encryption_key)
    serving_conn = None
    try:
        serving_path = Path(serving)
        if serving_path.exists():
            serving_conn = storage.open_db_readonly(
                serving_path,
                encryption_key=encryption_key,
                allow_wal=True,
            )
            carry_query_result_withdrawals(target_conn, serving_conn)
            previous_ids = {
                str(row['id'])
                for row in serving_conn.execute(
                    'SELECT id FROM chunks WHERE memory_id IS NULL'
                ).fetchall()
            }
        else:
            previous_ids = set()
        current_ids = {
            str(row['id'])
            for row in target_conn.execute(
                'SELECT id FROM chunks WHERE memory_id IS NULL'
            ).fetchall()
        }
        withdrawn_ids = previous_ids - current_ids
        enqueue_query_result_withdrawals(target_conn, withdrawn_ids)
        target_conn.commit()
        target_conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        return withdrawn_ids
    except BaseException:
        target_conn.rollback()
        raise
    finally:
        if serving_conn is not None:
            serving_conn.close()
        target_conn.close()


def _generation_number(path: Path) -> int:
    """The generation number a candidate/served file is named for.

    The publication attestation is bound to this number, so it is read from the
    one place that cannot drift from what the pointer will name: the filename
    the flip installs.
    """
    head, separator, tail = Path(path).name.rpartition('.gen-')
    if not (separator and head and tail.isdigit()):
        raise ValueError(f'{path} is not an index generation file')
    return int(tail)


def _file_sha256_for_delta(path: Path) -> str | None:
    """Raw-bytes digest for the delta sandwich, or ``None`` when unreadable."""
    import hashlib

    digest = hashlib.sha256()
    try:
        with open(path, 'rb') as handle:
            while block := handle.read(1024 * 1024):
                digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def _apply_inventory_delta(
    pcfg: Config,
    item,
    *,
    index_path: Path,
    admission_state: dict[str, Config] | None = None,
):
    """Apply one reconcile delta pinned to *index_path*; report what landed.

    The digest sandwich brackets the engine's own read of the file: when the
    bytes before and after the delta agree, that digest is (to the sandwich's
    resolution) the content the parser consumed, and the reconcile loop can
    hold it against the captured inventory item. Disagreement, or a file that
    cannot be read, reports no digest and the item does not settle. The
    freshness watermark is never bumped here: the build already stamped it
    before reading any source, and advancing it per file would claim currency
    for sources this pass never read.
    """
    from daecore.retrieval.build.reconcile import DeltaApplication

    workspace_id = str(getattr(item, "workspace_id", "") or "")
    effective_config = (
        admission_state.get(workspace_id, pcfg)
        if admission_state is not None
        else pcfg
    )
    normalized = str(item.normalized_path)
    if normalized.startswith('@absolute:'):
        abs_path = Path(normalized.removeprefix('@absolute:'))
    else:
        abs_path = Path(effective_config.repo_root) / normalized
    before = _file_sha256_for_delta(abs_path)
    delta_config = effective_config
    refresh_discovered_admission = False
    if abs_path.is_file():
        match = _matching_source(effective_config, abs_path)
        if match is not None and match[0].origin == "discovered":
            delta_config = _reconcile_discovered_admission(
                effective_config,
                match[1],
                present=True,
            )
            refresh_discovered_admission = True
    else:
        previous_source = next(
            (
                source
                for source in effective_config.sources
                if source.name == str(getattr(item, "source_name", "") or "")
            ),
            None,
        )
        if previous_source is not None and previous_source.origin == "discovered":
            delta_config = _reconcile_discovered_admission(
                effective_config,
                normalized,
                present=False,
            )
            refresh_discovered_admission = True
    result = delta_update_for_file(
        dataclasses.replace(delta_config, index_path=index_path),
        abs_path,
        bump_watermark=False,
        refresh_discovered_admission=refresh_discovered_admission,
    )
    if admission_state is not None and delta_config is not effective_config:
        admission_state[workspace_id] = delta_config
    after = _file_sha256_for_delta(abs_path)
    return DeltaApplication(
        action=str(result.get('action') or ''),
        content_sha256=before if before is not None and before == after else None,
    )


def _reconcile_candidate_before_flip(
    config: Config,
    *,
    target: Path,
    prepared,
    resolved_workspace_configs: dict[str, Config],
    session,
    target_encryption_key: bytes | None,
    result: dict,
    allow_empty: bool = False,
):
    """Converge the built candidate onto current sources, then finalize it.

    Runs after the candidate is built but before any precommit validator or the
    pointer flip, so a source that moved while the build ran is reflected in
    what gets published instead of merely being reported as drift. A
    non-quiescent or unreadable verdict — a workspace root that vanished
    mid-build included — raises and the candidate is left intact for the next
    build to adopt. ``allow_empty`` carries the operator's destructive
    override into the capture, exactly as the post-flip pass threads it.
    """
    from daecore.retrieval.build.reconcile import reconcile_before_flip
    from daecore.retrieval.build.state import (
        finalize_build_state,
        record_publication_evidence,
    )

    # Carry the reconciled admission receipt into the post-flip pass.  A file
    # can change in both publication windows; starting the second window from
    # the original build receipt would otherwise discard the first window's
    # newly approved fingerprints.
    admission_state = resolved_workspace_configs

    def _apply_delta(item, change_kind: str):
        pcfg = resolved_workspace_configs.get(item.workspace_id)
        if pcfg is None:
            raise ValueError(
                f'reconcile observed workspace {item.workspace_id!r}, which this '
                'build did not resolve'
            )
        # Aim the single-file delta at the UNSERVED candidate: a generation path
        # has no pointer sibling, so it resolves to itself instead of to the
        # served generation, while the storage boundary still derives the
        # encryption key from the logical base. A vanished file takes the same
        # function's file-missing delete path.
        return _apply_inventory_delta(
            pcfg,
            item,
            index_path=target,
            admission_state=admission_state,
        )

    conn = storage.open_db(target, encryption_key=target_encryption_key)
    try:
        outcome = reconcile_before_flip(
            conn,
            [item.config for item in prepared],
            generation=_generation_number(target),
            session=session,
            apply_delta=_apply_delta,
            allow_empty=allow_empty,
        )
        record_publication_evidence(conn, {
            'rounds': outcome.rounds,
            'inventory_sha256': outcome.inventory_sha256,
            'applied_created': outcome.applied_created,
            'applied_changed': outcome.applied_changed,
            'applied_deleted': outcome.applied_deleted,
            'hints_observed': outcome.hints_observed,
            'hint_coverage': outcome.hint_coverage,
            'memory': _memory_store_watermark(config),
        })
        finalize_build_state(conn)
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        result['chunk_count'] = storage.get_chunk_count(conn)
        return outcome
    finally:
        conn.close()


def _post_flip_delta_applier(
    resolved_workspace_configs: dict[str, Config],
    *,
    served: Path,
):
    """Aim single-file deltas at the exact SERVED generation.

    Pinned like the pre-flip applier pins the candidate: a workspace config
    carries its own ``index_path``, and resolving through it could aim the
    delta at a DIFFERENT index (or none at all) while THIS generation is the
    one whose completion the applies must earn. A generation path has no
    pointer sibling, so it resolves to itself, and the storage boundary still
    derives the encryption key from the logical base.
    """
    admission_state = dict(resolved_workspace_configs)

    def _apply_delta(item, change_kind: str):
        pcfg = resolved_workspace_configs.get(item.workspace_id)
        if pcfg is None:
            raise ValueError(
                f'reconcile observed workspace {item.workspace_id!r}, which this '
                'publication did not resolve'
            )
        return _apply_inventory_delta(
            pcfg,
            item,
            index_path=served,
            admission_state=admission_state,
        )

    return _apply_delta


def _publication_completion_evidence(config: Config, outcome) -> dict:
    return {
        'complete': outcome.complete,
        'reason': outcome.reason,
        'rounds': outcome.rounds,
        'inventory_sha256': outcome.inventory_sha256,
        'applied_created': outcome.applied_created,
        'applied_changed': outcome.applied_changed,
        'applied_deleted': outcome.applied_deleted,
        'hints_observed': outcome.hints_observed,
        'hint_coverage': outcome.hint_coverage,
        'memory': _memory_store_watermark(config),
    }


def _complete_publication_after_flip(
    config: Config,
    *,
    served: Path,
    generation: int,
    configs,
    resolved_workspace_configs: dict[str, Config],
    session,
    target_encryption_key: bytes | None = None,
    allow_empty: bool = False,
    result: dict | None = None,
):
    """Reconcile the now-served generation and attest its publication complete.

    Runs under the SAME generation lease the flip ran under: the flip is not the
    end of publication, and releasing the lease at the pointer write would let a
    second builder start from a generation whose completion is still unproven.

    Never unwinds anything on failure — see :func:`reconcile_after_flip`. That
    holds for an unexpected failure too: the pointer has already moved, so every
    error here is reported as a withheld completion rather than raised into a
    caller that could read it as "the build failed" and act on the generation.

    ``allow_empty`` carries the operator's authorization for a reconcile that
    would empty the served generation. Reading the override is this layer's job:
    the reconcile loop is pure, and this is the same env gate the pre-flip
    empty-rebuild guard consults.
    """
    from daecore.retrieval.build.reconcile import (
        PublicationOutcome,
        reconcile_after_flip,
    )
    from daecore.retrieval.build.state import (
        PUBLICATION_COMPLETION_META,
        record_publication_evidence,
    )

    try:
        conn = storage.open_db(served, encryption_key=target_encryption_key)
        try:
            outcome = reconcile_after_flip(
                conn,
                configs,
                generation=generation,
                session=session,
                apply_delta=_post_flip_delta_applier(
                    resolved_workspace_configs, served=served,
                ),
                allow_empty=allow_empty,
            )
            record_publication_evidence(
                conn,
                _publication_completion_evidence(config, outcome),
                key=PUBLICATION_COMPLETION_META,
            )
            conn.commit()
            if result is not None:
                result['chunk_count'] = storage.get_chunk_count(conn)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - a served generation is never unwound
        return PublicationOutcome(
            complete=False,
            reason=(
                f'publication could not be completed against generation '
                f'{generation}: {type(exc).__name__}: {exc}'
            ),
        )
    return outcome


def _interrupted_publication_pointer(config: Config):
    """The served generation whose publication never completed, if any.

    One small read of the pointed generation, taken before any build machinery
    is resolved. Any state this cannot interpret — no pointer, an unusable one,
    a generation that carries no attestation of its own — is reported as
    "nothing to recover" so the caller runs the ordinary build it was asked
    for; a full rebuild republishes and heals regardless.
    """
    from daecore.retrieval.build.reconcile import PUBLICATION_COMPLETE
    from daecore.retrieval.build.state import read_earned_publication_state
    from daecore.storage import index_generations as gens

    try:
        pointer = gens.read_pointer(Path(config.index_path))
        if pointer is None:
            return None
        conn = storage.open_db(pointer.path)
        try:
            state = read_earned_publication_state(
                conn, generation=pointer.generation,
            )
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - an unreadable probe is not a crash report
        return None
    if state is None or state.phase == PUBLICATION_COMPLETE:
        return None
    return pointer


def complete_interrupted_publication(config: Config, registry):
    """Finish a publication that was interrupted after the pointer flip.

    A generation whose publication never completed is ALREADY SERVED and
    strictly fresher than the one it replaced, so the repair is to finish it —
    hash reconciliation against current sources, then the completion receipt —
    not to build over it. Returns ``None`` when there is nothing to complete
    (the caller then runs its ordinary build), or the
    :class:`PublicationOutcome` of the attempt.

    Workspace configs are reconstructed from the manifest the interrupted build
    persisted, so the fresh inventory is derived from the same source
    membership the attestation describes. A workspace that cannot be resolved
    refuses the whole pass: its files would be absent from the capture and read
    as deletions, and reconciliation would then strip that workspace out of the
    generation it is supposed to be completing.
    """
    from daecore.retrieval.build.capture import HintCaptureSession
    from daecore.retrieval.build.reconcile import PublicationOutcome
    from daecore.storage import index_generations as gens

    if registry is None or not registry.workspaces:
        return None
    if _interrupted_publication_pointer(config) is None:
        return None

    with gens.generation_lease(Path(config.index_path)):
        # Re-read under the lease: a concurrent builder may have completed the
        # publication, or flipped past it, since the unlocked probe.
        pointer = _interrupted_publication_pointer(config)
        if pointer is None:
            return None

        resolved_workspace_configs: dict[str, Config] = {}
        skipped: list[str] = []
        try:
            for entry in registry.enabled_workspaces():
                pcfg = _resolve_workspace_config(
                    entry,
                    embedder_model=config.embedder_model,
                    embed_for_admission=True,
                    # The interrupted build pinned this workspace's source set
                    # into the index it published; reusing it keeps the capture
                    # comparable to what the generation attested.
                    manifest_index_path=pointer.path,
                    scope_label='all workspaces',
                )
                if pcfg is None:
                    skipped.append(entry.workspace_id)
                    continue
                if not str(pcfg.workspace_id or ''):
                    pcfg = dataclasses.replace(
                        pcfg, workspace_id=entry.workspace_id,
                    )
                resolved_workspace_configs[entry.workspace_id] = pcfg
            if skipped:
                return PublicationOutcome(
                    complete=False,
                    reason=(
                        'registered workspace(s) could not be resolved, so a '
                        'complete source inventory cannot be captured and their '
                        'content would read as deleted: '
                        f'{skipped}. Restore the workspace roots, then rerun.'
                    ),
                )
            outcome = _complete_publication_after_flip(
                config,
                served=pointer.path,
                generation=pointer.generation,
                configs=list(resolved_workspace_configs.values()),
                resolved_workspace_configs=resolved_workspace_configs,
                # No observer covers a recovery window: hints are evidence, and
                # the complete inventory capture is the authority either way.
                session=HintCaptureSession(resolved_workspace_configs.values()),
                # The override means the same thing on a recovery pass as on a
                # build: without it, a completion that would empty the served
                # generation is withheld rather than applied.
                allow_empty=bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD')),
            )
        finally:
            for pcfg in resolved_workspace_configs.values():
                _release_discovery_content_snapshot(pcfg)
        if outcome.complete:
            _clear_corpus_watcher_pause()
        return outcome


def _clear_corpus_watcher_pause(*, scope: str | None = None) -> None:
    """Clear only pause state repaired by a completed publication."""
    try:
        from daecore.server.watcher_state import clear_corpus_pause

        clear_corpus_pause(scope=scope)
    except OSError as exc:
        term.step(
            'warn',
            'watcher remains paused',
            detail=f'index published, but the durable pause could not be cleared: {exc}',
            stream=sys.stderr,
        )


def build_global_index(
    config: Config,
    registry,
    *,
    cold: bool = False,
    workspace_config_overrides: dict[str, Config] | None = None,
    workspace_source_preimages: (
        dict[str, tuple[tuple[Path, str], ...]] | None
    ) = None,
    precommit_validator: Callable[[Path], None] | None = None,
    generation_activator: (
        Callable[..., object] | None
    ) = None,
    target_encryption_key: bytes | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Build and publish one global generation under the lifecycle lease.

    Duration is stamped HERE, at the sole build core, so every caller
    (`daecore refresh`, `absorb`, the wrapper `build_index`) records it —
    stamping only in a wrapper left generational builds without the meta and
    `reports stats` showing an unknown build time. Stamped on full publication
    only: a withheld publication keeps the previous successful duration.
    """
    from daecore.storage import index_generations as gens

    config = _pin_build_authority_revision(config, registry)
    started = time.perf_counter()
    with gens.generation_lease(config.index_path):
        result = _build_global_index_leased(
            config,
            registry,
            cold=cold,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=workspace_source_preimages,
            precommit_validator=precommit_validator,
            generation_activator=generation_activator,
            target_encryption_key=target_encryption_key,
            yield_to_manual_priority=yield_to_manual_priority,
        )
    if 'publication_incomplete' not in result:
        duration_ms = (time.perf_counter() - started) * 1000
        result[LAST_INDEX_DURATION_MS_META] = duration_ms
        _record_last_index_duration(str(config.index_path), duration_ms)
        _clear_corpus_watcher_pause()
    return result


def _resolve_rebuild_source(index_path: str | Path) -> tuple[Path, bool]:
    """Resolve the served source for a rebuild and expose pointer repair state.

    Reads must fail closed when generations are activated but the pointer is
    unusable. Rebuilds are the recovery path, so they substitute the logical
    base while carrying an explicit flag that routing code uses to force the
    global repair path.
    """
    from daecore.storage import index_generations as gens

    base = Path(index_path)
    try:
        return gens.resolve_index_path(base), False
    except gens.GenerationActivationError:
        return base, True


def _served_rebuild_nonce(index_path: str | Path) -> str | None:
    """The current generation's narrow-gap mutation token, read-only.

    Reads the committed WAL snapshot because the served generation is live: a
    running daemon holds an uncheckpointed WAL almost continuously, and the
    forensic default would refuse the read outright. The snapshot is also the
    only value worth comparing. The paired check in `daemon.activation`
    re-reads this nonce after the daemon stops and its WAL is folded into the
    main file, so a pre-WAL read here would hand that check a stale token and
    fail a healthy transition as a source that changed underneath it.
    """
    connection = storage.open_db_readonly(index_path, allow_wal=True)
    try:
        return storage.get_meta(connection, 'rebuild_nonce')
    finally:
        connection.close()


def _build_global_index_leased(
    config: Config,
    registry,
    *,
    cold: bool = False,
    workspace_config_overrides: dict[str, Config] | None = None,
    workspace_source_preimages: (
        dict[str, tuple[tuple[Path, str], ...]] | None
    ) = None,
    precommit_validator: Callable[[Path], None] | None = None,
    generation_activator: (
        Callable[..., object] | None
    ) = None,
    target_encryption_key: bytes | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Atomic global rebuild from the registry. Used by `daecore absorb` /
    `daecore refresh`.

    Builds a fresh GENERATION file side-by-side, refuses to install a 0-chunk
    result over a populated index, verifies the artifact with PRAGMA
    quick_check, then installs it with one atomic pointer flip
    (`storage.index_generations`).
    The serving index file is never renamed over or mutated, so a live daemon
    — a legitimate concurrent writer via its watcher and memory-outbox
    projections — can keep serving its open generation through the entire
    build; distinct generation filenames give each database its own WAL/SHM
    sidecars, which kills the swap-under-stale-sidecars corruption observed
    2026-07-07. A FULL rebuild reconstructs every registered workspace, so a
    previously-absorbed workspace can never be silently dropped.
    Explicit cold mode retires any resumable candidate and recomputes every
    classifier facet, corpus vector, and memory vector. It still reads the
    serving generation for source-loss guards and stable projection identity.
    `DAECORE_ALLOW_EMPTY_REBUILD=1` forces an empty install.

    Publication continues past the flip: the served generation is reconciled
    once more and attested complete, all under this build's generation lease.
    When that completion is withheld the result carries the single key
    `publication_incomplete` — the neutral reason string — which callers map to
    a non-success exit or a recorded event. Its ABSENCE is the success signal,
    so a caller that never learned about it cannot report a failure as a pass;
    the durable record of a completed publication is the generation's own
    publication phase and evidence, not this dict.
    """
    # Key-provisioning order: settle the home's master key BEFORE the first
    # index open. On a fresh home this mints the single master under the
    # store's provisioning rules; the get-only index-key resolution then
    # derives from that same master instead of caching a machine-derived
    # fallback that the mid-build store bootstrap would immediately orphan.
    from daecore.memory.store import ensure_master_key_provisioned
    from daecore.storage import index_generations as gens
    ensure_master_key_provisioned(config)

    src_path = Path(config.index_path)
    serving, _pointer_repair_required = _resolve_rebuild_source(src_path)
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))

    # Residency gate — BEFORE any workspace resolution so the admission Stage-3
    # embedder can never load ahead of a decision that would forbid it. COLD when
    # no populated index serves this root yet, else FULL; both escalate the same
    # way (decide() branches only DELTA out of escalation eligibility).
    build_class = (
        residency.BuildClass.COLD
        if cold or not _existing_index_is_populated(str(serving))
        else residency.BuildClass.FULL
    )
    embedder_providers = _embed_providers_for_model(
        getattr(config, 'embedder_model', None) or storage.EMBED_MODEL,
    )
    residency_decision = _residency_gate(
        config,
        build_class,
        embedder_providers=embedder_providers,
    )
    classifier_providers = (
        ["CPUExecutionProvider"]
        if residency_decision.mode
        is residency.ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER
        else None
    )
    embed_lease = _BuildEmbedderLease(
        model_id=config.embedder_model,
        providers=embedder_providers,
        cpu_batch_cap=(
            residency.CPU_EMBEDDER_CONSTRAINED_BATCH
            if residency_decision.rule == residency.CPU_CONSTRAINED_RULE
            else None
        ),
    )
    # The prior best throughput under this build's stack, read BEFORE the build
    # overwrites it — a fresh candidate always folds best==last, so a healthy run
    # can only be told from a regression against the pre-build baseline.
    prior_ingest_perf = _read_ingest_perf_record(serving)

    resolved_workspace_configs: dict[str, Config] = {}
    try:
        from daecore.retrieval.build.candidate import assess_candidate
        from daecore.retrieval.build.capture import start_hint_capture
        from daecore.retrieval.build.identity import (
            BuildIdentityError,
            passage_geometry_for_config,
            resolved_config_sha256_from_configs,
            select_build_classifier,
            semantic_contract_for_build,
            source_revision_from_configs,
            stage_embedder_bundle,
        )
        from daecore.retrieval.build.metrics import BuildMetrics
        from daecore.retrieval.build.pipeline import (
            PreparedWorkspace,
            run_candidate_pipeline,
        )

        build_metrics = BuildMetrics()
        admit_started = time.perf_counter()
        prepared: list[PreparedWorkspace] = []
        skipped: list[str] = []
        disabled_entries = registry.disabled_workspaces()
        if disabled_entries:
            term.step(
                'skip',
                'disabled workspaces excluded',
                detail=(
                    f"{len(disabled_entries)} workspace(s) stay out of this "
                    "build: "
                    + ", ".join(e.display_name for e in disabled_entries)
                    + "; re-enable with `daecore enable <workspace>`"
                ),
                stream=sys.stderr,
            )
            if not registry.enabled_workspaces():
                # A registry whose every workspace is disabled must not
                # publish: the zero-membership build below would replace the
                # served generation with an empty one. (A registry with zero
                # REGISTERED workspaces keeps its existing semantics — the
                # empty-install paths pin them.)
                raise EmptyRebuildError(
                    "every registered workspace is disabled — refusing to "
                    "publish an empty index. Re-enable one with "
                    "`daecore enable <workspace>`."
                )
        for entry in registry.enabled_workspaces():
            pcfg = (
                workspace_config_overrides.get(entry.workspace_id)
                if workspace_config_overrides is not None
                else None
            )
            if pcfg is None:
                # --cold re-derives EVERYTHING from scratch, admission
                # verdicts included: the flag's contract is a trust-nothing
                # rebuild, so it must not read the decision cache even though
                # re-scoring identical content is expensive (Stage-3 runs
                # deliberate batch-1 CPU forwards for determinism).
                pcfg = _resolve_workspace_config(
                    entry,
                    embedder_model=config.embedder_model,
                    embed_for_admission=True,
                    scope_label='all workspaces',
                    reuse_admission_decisions=not cold,
                    embed_lease=embed_lease,
                )
            if pcfg is None:
                skipped.append(entry.workspace_id)
                continue
            # Register for the finally-release IMMEDIATELY: the identity check,
            # snapshot admission, and source-plan freeze below can all raise
            # while pcfg's discovery_content_snapshot_store is already live —
            # an unregistered raise would leak its transient on-disk copies on
            # every retried build. Re-registered after each transform so the
            # release always sees the current store.
            resolved_workspace_configs[entry.workspace_id] = pcfg
            configured_workspace_id = str(pcfg.workspace_id or "")
            if configured_workspace_id and configured_workspace_id != entry.workspace_id:
                raise ValueError(
                    "workspace config identity does not match its registry entry"
                )
            if not configured_workspace_id:
                pcfg = dataclasses.replace(
                    pcfg,
                    workspace_id=entry.workspace_id,
                )
                resolved_workspace_configs[entry.workspace_id] = pcfg
            _require_complete_discovery_snapshot(pcfg)
            if pcfg.discovery_content_snapshot_store is None:
                from daecore.auto_init.walker import DiscoveryContentSnapshotStore

                pcfg = dataclasses.replace(
                    pcfg,
                    discovery_content_snapshot_store=DiscoveryContentSnapshotStore(),
                )
                resolved_workspace_configs[entry.workspace_id] = pcfg
            pcfg = _freeze_build_source_plan(pcfg)
            resolved_workspace_configs[entry.workspace_id] = pcfg
            expected_preimages = (
                workspace_source_preimages.get(entry.workspace_id)
                if workspace_source_preimages is not None
                else None
            )
            _validate_source_preimages(expected_preimages)
            prepared.append(PreparedWorkspace(
                entry=entry,
                config=pcfg,
                classifier=_load_ingest_classifier(
                    pcfg, providers=classifier_providers,
                ),
            ))
        # Admission uses a deterministic CPU-only session shared across the
        # workspace loop. Drop it before any dense-provider session can be
        # constructed by the pipeline.
        embed_lease.release_admission()
        if skipped and not allow_empty:
            raise EmptyRebuildError(
                "registered workspace(s) could not be resolved completely; "
                "refusing to publish an index that would remove their content: "
                f"{skipped}. Restore the workspace roots or set "
                "DAECORE_ALLOW_EMPTY_REBUILD=1 to authorize destructive removal."
            )
        if skipped:
            term.step(
                'warn',
                'registered workspaces skipped',
                detail=(
                    f'{len(skipped)} missing or unbuildable workspace(s): {skipped}'
                ),
                stream=sys.stderr,
            )

        build_metrics.add_stage("admit", time.perf_counter() - admit_started)
        admit_started = time.perf_counter()

        # Stage exact bundle bytes before sealing the contract without paying
        # inference-session construction. The pipeline constructs the model
        # lazily only when a corpus or memory vector is actually missing.
        embedder_bundle = stage_embedder_bundle(config.embedder_model) if prepared else None
        geometry = (
            passage_geometry_for_config(
                config,
                embedder_bundle_path=embedder_bundle,
            )
            if prepared
            else None
        )
        classifier = select_build_classifier(item.classifier for item in prepared)
        source_revision = source_revision_from_configs(
            item.config for item in prepared
        )
        def _current_semantic_contract():
            return semantic_contract_for_build(
                config,
                resolved_config_sha256=resolved_config_sha256_from_configs(
                    item.config for item in prepared
                ),
                classifier=classifier,
                encrypted_index=True,
                embedder_bundle_path=embedder_bundle,
                passage_counter_sha256=(
                    geometry.counter.identity if geometry is not None else "0" * 64
                ),
                passage_total_tokens=(geometry.max_total_tokens if geometry is not None else 1),
            )

        contract = _current_semantic_contract()
        # Both build-local sessions are created from `config.embedder_model`
        # before the contract exists. Assert the sealed dense contract retains
        # that model identity.
        assert contract.embedder_model == embed_lease.model_id
        build_metrics.add_stage("admit", time.perf_counter() - admit_started)

        assessment = None

        def _probe(candidate: Path) -> bool:
            nonlocal assessment
            assessment = assess_candidate(
                candidate,
                expected_contract=contract,
                expected_source_revision=source_revision,
                encryption_key=target_encryption_key,
            )
            return assessment.resumable

        with build_metrics.measure("verify"):
            if cold:
                quarantined = gens.quarantine_next_generation_candidate(src_path)
                acquisition = gens.CandidateAdoption(
                    target=gens.begin_generation(src_path),
                    adopted=False,
                    quarantined=quarantined,
                )
            else:
                acquisition = gens.adopt_or_begin_generation(
                    src_path,
                    adopt_probe=_probe,
                )
        target = acquisition.target
        build_metrics.candidate_adopted = acquisition.adopted
        build_metrics.quarantined_files = len(acquisition.quarantined)
        compatibility = (
            assessment.compatibility if acquisition.adopted and assessment else None
        )

        def _empty_rebuild_guard(chunk_count: int) -> None:
            if (
                chunk_count == 0
                and _existing_index_is_populated(str(serving))
                and not allow_empty
            ):
                _discard_generation(target)
                raise EmptyRebuildError(
                    "global rebuild produced 0 chunks across all registered "
                    "workspaces but the existing index is non-empty — refusing to "
                    "wipe it. Check the registered workspace roots for "
                    "moved/empty repos. Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force."
                )

        # File-system hints are captured from here — after the candidate target
        # is owned — so events observed during the build are available as replay
        # and liveness evidence. They never decide what is read or published.
        hint_session = start_hint_capture(item.config for item in prepared)
        try:
            result = run_candidate_pipeline(
                config,
                workspaces=tuple(prepared),
                candidate_path=target,
                serving_path=serving if serving.exists() else None,
                contract=contract,
                source_revision=source_revision,
                compatibility=compatibility,
                finalized_candidate=bool(
                    acquisition.adopted and assessment and assessment.finalized
                ),
                # Reconciliation below needs the sealed source revision to
                # compare against, and moves the corpus rows a receipt would
                # hash; the candidate is finalized once it has settled.
                finalize=False,
                target_encryption_key=target_encryption_key,
                embedder=embed_lease,
                classifier=classifier,
                metrics=build_metrics,
                decision=residency_decision,
                geometry=geometry,
                reuse_inference_artifacts=not cold,
                yield_to_manual_priority=yield_to_manual_priority,
            )
            result['skipped'] = skipped
            result['mode'] = 'cold' if cold else 'full'

            _empty_rebuild_guard(result.get('chunk_count', 0))

            with build_metrics.measure("verify"):
                reconcile_outcome = _reconcile_candidate_before_flip(
                    config,
                    target=target,
                    prepared=prepared,
                    resolved_workspace_configs=resolved_workspace_configs,
                    session=hint_session,
                    target_encryption_key=target_encryption_key,
                    result=result,
                    # The same operator override the empty-rebuild guard reads:
                    # without it a workspace root that vanished mid-build fails
                    # the capture closed instead of applying as deletions.
                    allow_empty=allow_empty,
                )

            if (
                reconcile_outcome.applied_created
                or reconcile_outcome.applied_changed
                or reconcile_outcome.applied_deleted
            ):
                # Reconciliation can remove the last chunk of every workspace, so
                # the destructive-publish refusal is re-evaluated on what will
                # actually be published rather than on the pre-reconcile candidate.
                _empty_rebuild_guard(result.get('chunk_count', 0))

            _journal_full_build_query_withdrawals(
                serving=serving,
                target=target,
                encryption_key=target_encryption_key,
            )

            with build_metrics.measure("verify"):
                if workspace_source_preimages is not None:
                    for preimages in workspace_source_preimages.values():
                        _validate_source_preimages(preimages)
                drift_notes: list[str] = []
                for entry in registry.enabled_workspaces():
                    pcfg = resolved_workspace_configs.get(entry.workspace_id)
                    if pcfg is not None:
                        drift_notes += _publication_drift_notes(
                            pcfg,
                            inventory=_workspace_discovery_eligible(pcfg),
                        )
                _report_publication_drift(drift_notes)
                if precommit_validator is not None:
                    precommit_validator(target)
                if _current_semantic_contract().sha256 != contract.sha256:
                    raise BuildIdentityError(
                        "build semantic inputs changed after candidate admission; "
                        "retry the refresh against one stable artifact set"
                    )
                config_withheld = _config_revision_gate(
                    list(resolved_workspace_configs.values()),
                    root_config=config,
                    registry=registry,
                )
                if config_withheld is not None:
                    # The candidate stays on disk exactly like a pre-flip
                    # interruption: its committed rows and vectors are the
                    # next build's reusable work, and that build resolves
                    # under the advanced configuration revision.
                    result['publication_incomplete'] = config_withheld
                    return result
            with build_metrics.measure("commit"):
                if generation_activator is None:
                    pointer = gens.commit_generation(
                        src_path,
                        target,
                        encryption_key=target_encryption_key,
                    )  # quick_check + atomic pointer flip
                else:
                    pointer = generation_activator(
                        src_path,
                        target,
                        target_encryption_key,
                        expected_source_rebuild_nonce=(
                            _served_rebuild_nonce(src_path)
                        ),
                    )
            from daecore.testing.crashpoints import crashpoint

            crashpoint('post-flip-before-reconcile')
            try:
                from daecore.retrieval.build.state import (
                    clear_finalized_build_receipt,
                )

                published = storage.open_db(
                    target,
                    encryption_key=target_encryption_key,
                )
                try:
                    clear_finalized_build_receipt(published)
                    published.commit()
                    published.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                finally:
                    published.close()
            except Exception as exc:  # noqa: BLE001 - compact receipt is inert
                term.step(
                    'warn',
                    'build receipt cleanup deferred',
                    detail=str(exc),
                    stream=sys.stderr,
                )

            # Publication is not finished at the flip. Still under this build's
            # generation lease, and with the same capture session covering the
            # window, the served generation is reconciled against a fresh
            # complete inventory and only then attested complete. A failure here
            # is REPORTED, never rolled back: the served generation is strictly
            # fresher than the one it replaced.
            with build_metrics.measure("verify"):
                publication = _complete_publication_after_flip(
                    config,
                    served=pointer.path,
                    generation=pointer.generation,
                    configs=[item.config for item in prepared],
                    resolved_workspace_configs=resolved_workspace_configs,
                    session=hint_session,
                    target_encryption_key=target_encryption_key,
                    # Same authorization the pre-flip guard above runs on: a
                    # post-flip reconcile may not wipe what a pre-flip build
                    # would have been refused for producing.
                    allow_empty=allow_empty,
                    result=result,
                )
            if not publication.complete:
                result['publication_incomplete'] = publication.reason
        finally:
            hint_session.close()
        # A build that ran coresident (auto, not an operator override) and whose
        # throughput did not regress is empirical proof this host sustains both
        # models at once — persist it so a later constrained/unknown-total build
        # can trust coresidency. Never written after sequential/CPU/override.
        if (
            residency_decision.mode is residency.ResidencyMode.CORESIDENT
            and residency_decision.override is None
        ):
            _maybe_write_residency_profile(
                config,
                classifier,
                measured=result.get('ingest_perf_last') or {},
                prior_perf=prior_ingest_perf,
            )
        with build_metrics.measure("prune"):
            gens.prune_generations(src_path)
        result['metrics'] = build_metrics.as_dict()
        return result
    finally:
        embed_lease.release()
        for pcfg in resolved_workspace_configs.values():
            _release_discovery_content_snapshot(pcfg)


def build_workspace_index(
    config: Config,
    registry,
    workspace_id: str,
    *,
    workspace_config_override: Config | None = None,
    workspace_config_overrides: dict[str, Config] | None = None,
    expected_source_preimages: tuple[tuple[Path, str], ...] | None = None,
    yield_to_manual_priority: bool = False,
) -> dict:
    """Incrementally (re)index ONLY `workspace_id` into the shared global index,
    surgically replacing that workspace's rows in one transaction and leaving
    every OTHER workspace + the memory store untouched. `daecore absorb <dir>`
    uses this so adding/updating one repo is O(that repo), not O(all registered
    workspaces) -- no re-walk / re-admit / re-embed of the others.

    Falls back to the trusted full `build_global_index` whenever a scoped update
    is not provably safe: the index file is absent (nothing to merge into), the
    target is the only registered workspace (scoped == full), or the on-disk
    embedder differs from the configured one (every stored vector would be a
    stale / dim-mismatched cache miss). The full path stays byte-unchanged.

    Embeddings are computed BEFORE the write transaction (ONNX inference is slow);
    the delete+insert+meta then commit atomically, so a mid-embed failure leaves
    the live index untouched and a tx error rolls back cleanly.

    The surgical replacement runs against a fresh GENERATION copy of the
    serving index (``VACUUM INTO`` — consistent under a concurrent WAL
    writer), installed by atomic pointer flip only after the transaction
    commits and the artifact passes quick_check. The serving generation is
    never written, so a live daemon's own index writers cannot interleave
    with this out-of-process build.
    """
    from daecore.storage import index_generations as gens

    # Intentionally NOT residency-gated: a scoped/delta update is BuildClass.DELTA,
    # which never escalates to the offline path (it degrades to the least
    # restrictive non-offline mode instead), so there is nothing for a gate to
    # decide here. The full-build fallback below re-enters `build_global_index`,
    # which gates as FULL/COLD.
    src_path = Path(config.index_path)
    serving, _pointer_repair_required = _resolve_rebuild_source(src_path)
    entry = next(
        (e for e in registry.workspaces if e.workspace_id == workspace_id), None,
    )
    if entry is not None and entry.disabled:
        raise ValueError(
            f"workspace {entry.display_name!r} is disabled and cannot be "
            f"rebuilt — enable it with `daecore enable {entry.display_name}` "
            "first"
        )
    if workspace_config_overrides is None:
        workspace_config_overrides = (
            {workspace_id: workspace_config_override}
            if workspace_config_override is not None else None
        )
    elif workspace_config_override is None:
        workspace_config_override = workspace_config_overrides.get(workspace_id)
    source_preimages = (
        {workspace_id: expected_source_preimages}
        if expected_source_preimages is not None else None
    )
    if _workspace_refresh_requires_global(config, registry, workspace_id):
        if workspace_config_overrides is None and source_preimages is None:
            return build_global_index(
                config, registry,
                yield_to_manual_priority=yield_to_manual_priority,
            )
        return build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=source_preimages,
            yield_to_manual_priority=yield_to_manual_priority,
        )

    config = _pin_build_authority_revision(config, registry)
    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)
    probe = storage.open_db(str(serving))
    try:
        idx_model = storage.get_meta(probe, 'embedder_model')
    finally:
        probe.close()
    if idx_model and idx_model != effective_embedder:
        # Whole index is stale under a new embedder — only a full rebuild is correct.
        if workspace_config_overrides is None and source_preimages is None:
            return build_global_index(
                config, registry,
                yield_to_manual_priority=yield_to_manual_priority,
            )
        return build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=source_preimages,
            yield_to_manual_priority=yield_to_manual_priority,
        )

    pcfg = workspace_config_override or _resolve_workspace_config(
        entry, embedder_model=effective_embedder, embed_for_admission=True,
    )
    if pcfg is None:
        return build_global_index(
            config, registry,
            yield_to_manual_priority=yield_to_manual_priority,
        )
    if pcfg.workspace_id != workspace_id:
        pcfg = dataclasses.replace(pcfg, workspace_id=workspace_id)
    # Same opt-out the global core reads (~2582): lets an operator force a
    # populated→empty scoped wipe past the fail-closed empty-result guard below.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    # Watermark before the sources are read — see the global core.
    build_started_epoch = int(time.time())
    build_started_micro = time.time()
    with gens.generation_lease(src_path):
        try:
            _validate_source_preimages(expected_source_preimages)
            ingestion_entries = []

            def _record_parse(source, path, outcome, chunks):
                ingestion_entries.extend(
                    _ingestion_entries_for_parse(
                        pcfg,
                        source,
                        path,
                        outcome,
                        chunks,
                    )
                )

            raw = _collect_chunks(pcfg, on_parsed=_record_parse)
            for c in raw:
                c['workspace_id'] = workspace_id
            from daecore.retrieval.build.identity import passage_geometry_for_config

            geometry = passage_geometry_for_config(config)
            raw = geometry.canonicalize(raw)

            gens.refuse_next_generation_candidate(src_path)
            target = gens.begin_generation(src_path)
            storage.snapshot_index_copy(serving, target)
        except BaseException:
            pcfg = _release_discovery_content_snapshot(pcfg)
            raise

        try:
            result = _build_workspace_rows_into(
                config, target, pcfg, raw,
                workspace_id=workspace_id, entry=entry,
                effective_embedder=effective_embedder, effective_dim=effective_dim,
                allow_empty=allow_empty,
                ingestion_entries=ingestion_entries,
                geometry=geometry,
                started_epoch=build_started_epoch,
                started_micro=build_started_micro,
            )
            _validate_source_preimages(expected_source_preimages)
            _report_publication_drift(_publication_drift_notes(
                pcfg,
                inventory=_workspace_discovery_eligible(pcfg),
            ))
            config_withheld = _config_revision_gate(
                [pcfg], root_config=config, registry=registry,
            )
            if config_withheld is not None:
                # Withheld exactly like a pre-flip interruption: the candidate
                # stays reusable, the enclosing finally releases the snapshot,
                # and the next build resolves the advanced configuration
                # revision. The prior generation keeps serving.
                result['publication_incomplete'] = config_withheld
                return result
            gens.commit_generation(src_path, target)  # quick_check + atomic pointer flip
        except BaseException as exc:
            # Same boundary as the full build: a failure at or after the
            # pointer replacement may leave the pointer naming this generation,
            # and discarding it would destroy the index being served.
            if not gens.generation_may_be_referenced(exc):
                _discard_generation(target)
            raise
        finally:
            pcfg = _release_discovery_content_snapshot(pcfg)
        gens.prune_generations(src_path)
        _clear_corpus_watcher_pause(scope=workspace_id)
        return result


def _workspace_refresh_requires_global(config: Config, registry, workspace_id: str) -> bool:
    """Read-only projection of the scoped builder's full-rebuild fallbacks."""
    entry = next(
        (item for item in registry.workspaces if item.workspace_id == workspace_id),
        None,
    )
    serving, pointer_repair_required = _resolve_rebuild_source(config.index_path)
    if pointer_repair_required:
        return True
    enabled_count = len(registry.enabled_workspaces())
    if (
        entry is None
        # Disabled workspaces are not build members, so a single ENABLED
        # workspace is the degenerate whole-index case.
        or enabled_count <= 1
        or not serving.exists()
        or not _existing_index_is_populated(str(serving))
    ):
        return True
    try:
        probe = storage.open_db(str(serving))
        try:
            indexed_model = storage.get_meta(probe, 'embedder_model')
            indexed_embedding_semantics = storage.get_meta(
                probe,
                'embedding_semantic_sha256',
            )
        finally:
            probe.close()
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    if indexed_model and indexed_model != config.embedder_model:
        return True
    try:
        from daecore.retrieval.build.identity import (
            embedding_semantic_sha256_for_config,
            passage_geometry_for_config,
            resolve_staged_embedder_bundle,
        )

        expected_embedding_semantics = embedding_semantic_sha256_for_config(config)
        staged_bundle = resolve_staged_embedder_bundle(config.embedder_model)
        if staged_bundle is None:
            return True
        expected_geometry = passage_geometry_for_config(
            config,
            embedder_bundle_path=staged_bundle,
        )
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    if indexed_embedding_semantics != expected_embedding_semantics:
        return True
    expected_geometry_meta = _geometry_meta_values(expected_geometry)
    try:
        probe = storage.open_db(str(serving))
        try:
            return any(
                storage.get_meta(probe, key) != value
                for key, value in expected_geometry_meta.items()
            )
        finally:
            probe.close()
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True


def _build_workspace_rows_into(
    config: Config, target: Path, pcfg, raw: list[dict], *,
    workspace_id: str, entry, effective_embedder: str, effective_dim: int,
    allow_empty: bool,
    ingestion_entries=(),
    geometry,
    started_epoch: int | None = None, started_micro: float | None = None,
) -> dict:
    """The scoped delete+insert body, run against an uninstalled generation.

    ``started_*`` carry the caller's pre-source-read watermark; see the global
    core for why the stamp must predate the read rather than the commit.
    """
    conn = storage.open_db(str(target))
    try:
        from daecore.chunking import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION

        storage.init_schema(conn, embed_dim=effective_dim)
        from datetime import UTC, datetime

        from daecore.retrieval.projection import (
            CorpusProjector,
            project_sources,
            read_previous_source_revisions,
        )
        from daecore.storage.schema import PROJECTION_VERSION

        projection_epoch = time.time() if started_micro is None else started_micro
        projection_time = datetime.fromtimestamp(
            projection_epoch,
            tz=UTC,
        ).isoformat().replace('+00:00', 'Z')
        for chunk in raw:
            chunk['workspace_id'] = workspace_id
        project_sources(
            CorpusProjector(
                projection_version=PROJECTION_VERSION,
                observed_at=projection_time,
                served_from=projection_time,
                previous_revisions=read_previous_source_revisions(conn),
            ),
            raw,
            pcfg.sources,
        )
        cache = _read_existing_embeddings(
            conn, embedder_model=effective_embedder, embed_dim=effective_dim,
        )
        facet_cache = _read_existing_facets(conn)
        ws_classifier = _load_ingest_classifier(pcfg)
        plan = _plan_facets(
            pcfg, raw, classifier=ws_classifier,
            facet_cache=facet_cache, workspace_id=workspace_id,
        )
        plans = [plan] if plan is not None else []

        def _dedupe_passages(projection):
            seen: set[str] = set()
            chunks: list[dict] = []
            ids: list[str] = []
            for chunk in projection.passages:
                chunk_id_value = storage.resolve_chunk_id(
                    chunk,
                    workspace_id=workspace_id,
                )
                if chunk_id_value in seen:
                    continue
                seen.add(chunk_id_value)
                chunks.append(chunk)
                ids.append(chunk_id_value)
            return chunks, ids

        initial_projection = geometry.project(raw)
        ded_chunks, ded_ids = _dedupe_passages(initial_projection)

        needs = [i for i, cid in enumerate(ded_ids) if cid not in cache]
        clf_total = sum(len(p['clf_idx']) for p in plans)
        embed_progress_units = {
            i: _estimate_embed_progress_units(
                ded_chunks[i].get('content') or '', effective_embedder,
            )
            for i in needs
        }
        embed_progress_total = sum(embed_progress_units.values())
        classify_progress_total = _estimate_classify_progress_units(clf_total)
        new_emb: dict[str, bytes] = {}
        embedder = None
        ingest_total = embed_progress_total + classify_progress_total
        with Progress(
            'Ingesting sources', ingest_total, stream=sys.stderr,
        ) as ingest:
            if ingest_total > 0:
                with _term_task('Loading models', stream=sys.stderr) as _t:
                    detail = []
                    if needs:
                        embedder = make_embedder(
                            providers=_embedder_providers(), model_id=effective_embedder,
                        )
                        detail.append(effective_embedder)
                    if clf_total and ws_classifier is not None:
                        _force = getattr(ws_classifier, '_load', None)
                        if callable(_force):
                            _force()
                        _cv = getattr(ws_classifier, 'version', None)
                        detail.append(str(_cv) if _cv else 'comprehension')
                    _t.stop(detail=' + '.join(detail) if detail else None)

            gov = _IngestRamGovernor(EMBED_BATCH_SIZE, note_fn=ingest.set_note)
            # Classify first, then embed — the same sequential segment order
            # the global candidate pipeline renders under "ingesting sources".
            t_classify = time.perf_counter()
            _run_classify(
                ws_classifier, plans, progress=ingest,
                progress_base=0,
                progress_span=classify_progress_total, governor=gov,
            )
            perf_classify_s = time.perf_counter() - t_classify
            for p in plans:
                _stamp_chunks_from_plan(p)
            final_projection = geometry.project(raw)
            final_chunks, final_ids = _dedupe_passages(final_projection)
            if final_ids != ded_ids:
                raise AssertionError("facet stamping changed passage identity")
            ded_chunks = final_chunks
            overflow_parents = final_projection.overflow_parents

            perf_embed_s = 0.0
            if needs:
                # Longest-first for homogeneous adaptive-DML batches; order-free
                # (results keyed by chunk id). Mirrors the global core.
                needs.sort(
                    key=lambda j: len(ded_chunks[j].get('content') or ''),
                    reverse=True,
                )
                done_embed_units = 0
                pos = 0
                # Same shared bar, same boundary as the global build: the
                # classify segment's rate does not describe the embed segment.
                ingest.rebaseline_eta()
                t_embed = time.perf_counter()
                while pos < len(needs):
                    bs = gov.before_batch()
                    window = needs[pos:pos + bs]
                    wtexts = [ded_chunks[j]['content'] for j in window]
                    for off, emb in enumerate(
                        embedder.embed(wtexts, batch_size=bs, parallel=None)
                    ):
                        new_emb[ded_ids[window[off]]] = storage.pack_float32(emb)
                        done_embed_units += embed_progress_units.get(window[off], 1)
                        ingest.update(classify_progress_total + done_embed_units)
                    pos += len(window)
                perf_embed_s = time.perf_counter() - t_embed

            now_epoch = (
                int(time.time()) if started_epoch is None else started_epoch
            )
            watermark_micro = (
                time.time() if started_micro is None else started_micro
            )
            from uuid import uuid4 as _uuid4

            from daecore.config.schema import _effective_embedder_max_seq
            cur = conn.cursor()
            cur.execute('BEGIN')
            try:
                storage.begin_ingestion_report(
                    conn,
                    **_ingestion_report_header(pcfg),
                )
                storage.upsert_ingestion_entries(
                    conn,
                    tuple(_ingestion_report_seed_entries(pcfg))
                    + tuple(ingestion_entries),
                )
                # CORPUS rows only. Memory records are projected into `chunks`
                # carrying their ORIGIN workspace_id (memory/index_projection.py),
                # so an unscoped `WHERE workspace_id = ?` would also delete the
                # target workspace's origin-memory rows — and the scoped path does
                # NOT re-project memory (the full refresh / outbox hook own that),
                # which would silently drop them from the index. `memory_id IS NULL`
                # is the corpus/memory discriminator (storage chunks schema).
                old = cur.execute(
                    'SELECT id, rowid, source FROM chunks '
                    'WHERE workspace_id = ? AND memory_id IS NULL',
                    (workspace_id,),
                ).fetchall()
                withdrawn_corpus_result_ids = sorted(
                    {str(row['id']) for row in old} - set(ded_ids)
                )
                # Per-source prior counts (corpus rows about to be replaced),
                # keyed by the stored source NAME — the granularity the
                # data-loss guard below compares against current file matches.
                prev_counts: dict[str, int] = {}
                for r in old:
                    prev_counts[r['source']] = prev_counts.get(r['source'], 0) + 1
                # Fail-closed PER-SOURCE data-loss guard (finer-grained than the
                # empty-result guard below). A declared source over non-markdown
                # content can silently collapse to zero matches while the
                # discovery lane keeps the WORKSPACE non-empty, so the
                # empty-result guard's total-zero check never fires and
                # this source's rows would be deleted below with no trace. Refuse
                # (unless DAECORE_ALLOW_EMPTY_REBUILD) BEFORE any delete; raising
                # here is caught by the enclosing except → conn.rollback().
                _guard_declared_source_data_loss(
                    pcfg, prev_counts, workspace_id=workspace_id,
                    allow_empty=allow_empty, other_chunk_count=len(ded_chunks),
                )
                # Fail-closed empty-result guard. A registered workspace
                # whose source path/glob now resolves to zero files yields
                # ded_chunks=[] WITHOUT an exception (expand_paths returns empty).
                # Committing the delete below would silently wipe this
                # workspace's corpus. Keyed off `old` so it is workspace-scoped:
                # refuse only populated→empty; a legitimately-new empty
                # workspace (old empty) still indexes to 0. Mirrors the global
                # core's whole-index guard (~2606). Roll the (empty) tx back and
                # raise before any delete.
                if not ded_chunks and old and not allow_empty:
                    conn.rollback()
                    raise EmptyRebuildError(
                        f"scoped re-index of workspace '{workspace_id}' produced "
                        f"0 chunks but it currently has {len(old)} indexed corpus "
                        "row(s) — refusing to wipe it. Check the workspace root "
                        "for a moved/empty source or a glob that now matches "
                        "nothing. Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force."
                    )
                for r in old:
                    # FTS5 + vec0 sidecars need explicit DELETE-by-rowid (no FK cascade).
                    cur.execute('DELETE FROM chunks_fts WHERE rowid = ?', (r['rowid'],))
                    cur.execute('DELETE FROM vec_chunks WHERE rowid = ?', (r['rowid'],))
                    cur.execute('DELETE FROM chunks WHERE id = ?', (r['id'],))

                cur.execute(
                    "DELETE FROM chunk_parents WHERE workspace_id = ?",
                    (workspace_id,),
                )
                for parent in overflow_parents:
                    storage.stage_chunk_parent(
                        conn,
                        chunk=parent,
                        now_epoch=now_epoch,
                    )

                for c, cid in zip(ded_chunks, ded_ids, strict=True):
                    emb = cache.get(cid) or new_emb[cid]
                    storage.insert_chunk(
                        conn, chunk=c, embedding=emb, now_epoch=now_epoch,
                    )
                storage.set_meta(conn, 'embedder_model', effective_embedder)
                from daecore.inference.model.registry import embed_model_fingerprint
                storage.set_meta(
                    conn,
                    'embedder_fingerprint',
                    embed_model_fingerprint(effective_embedder),
                )
                storage.set_meta(conn, 'embedder_dim', str(effective_dim))
                storage.set_meta(
                    conn, 'embedder_max_seq',
                    str(_effective_embedder_max_seq(effective_embedder)),
                )
                storage.set_meta(conn, 'indexed_at', str(now_epoch))
                storage.set_meta(conn, 'indexed_at_micro', repr(watermark_micro))
                storage.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
                storage.set_meta(conn, 'config_hash', config.registry_signature or '')
                authority_geometry_hash = getattr(
                    config, 'authority_geometry_hash', None,
                )
                if authority_geometry_hash:
                    from daecore.config.application import (
                        AUTHORITY_GEOMETRY_HASH_META,
                    )

                    storage.set_meta(
                        conn,
                        AUTHORITY_GEOMETRY_HASH_META,
                        authority_geometry_hash,
                    )
                storage.set_meta(
                    conn,
                    "chunking_contract_version",
                    str(CHUNKING_CONTRACT_VERSION),
                )
                storage.set_meta(conn, "geometry_version", GEOMETRY_VERSION)
                storage.set_meta(
                    conn,
                    "passage_counter_sha256",
                    geometry.counter.identity,
                )
                storage.set_meta(
                    conn,
                    "passage_total_tokens",
                    str(geometry.max_total_tokens),
                )
                _record_ingest_perf(
                    conn, _ingest_perf_sig(effective_embedder, ws_classifier),
                    embed_ms=(perf_embed_s * 1000 / len(needs)) if needs else None,
                    embed_n=len(needs),
                    classify_ms=(
                        (perf_classify_s * 1000 / clf_total) if clf_total else None
                    ),
                    classify_n=clf_total,
                )
                _persist_workspace_source_metadata(
                    conn,
                    workspace_id=workspace_id,
                    config=pcfg,
                )

                storage.finalize_ingestion_report(conn, workspace_id)

                from daecore.memory.projection_outbox import (
                    enqueue_query_result_withdrawals,
                )

                enqueue_query_result_withdrawals(
                    conn,
                    withdrawn_corpus_result_ids,
                )

                # Census revalidation runs once, at the caller's pre-flip
                # boundary: the target generation is invisible until the
                # pointer flip, so committing this tx first is harmless.
                conn.commit()
            except Exception:
                conn.rollback()
                raise

            if embedder is not None:
                del embedder
        return {
            'chunk_count': storage.get_chunk_count(conn),
            'workspace': workspace_id,
            'embedded': len(needs),
            'cached': len(ded_ids) - len(needs),
            'scoped': True,
        }
    finally:
        conn.close()


def _record_last_index_duration(db_path: str, duration_ms: float) -> None:
    """Persist the last successful full-index duration as index metadata."""

    try:
        conn = storage.open_db(db_path)
        try:
            storage.set_meta(conn, LAST_INDEX_DURATION_MS_META, f'{duration_ms:.3f}')
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001
        from daecore.term import emit_line
        emit_line(
            f"  WARNING: could not record last index duration: {exc}",
            stream=sys.stderr,
        )


def _existing_index_is_populated(db_path: str) -> bool:
    """RO probe: does an existing index file have ≥1 chunk row?

    The empty-rebuild guard must refuse to replace a populated serving
    generation. Treats corrupt/unreadable as "not populated" so a legitimate
    rebuild can replace a broken file.

    A live WAL is not that condition. The served generation carries one
    whenever a daemon is running, so the read takes the committed WAL
    snapshot; the forensic default would raise, the blanket except below would
    read that as "not populated", and the guard would silently stand down for
    the whole time a daemon is up. The same false answer downgrades a re-embed
    into a full rebuild and picks a COLD build class over FULL.
    """
    p = Path(db_path)
    from daecore.storage.index_generations import GenerationActivationError, index_exists
    try:
        if not index_exists(p):
            return False
    except GenerationActivationError:
        # Activated but pointerless: no generation can be served or read, so
        # for every consumer of this probe the installation holds no usable
        # index. Raising here would wedge the very rebuild that heals the
        # pointer (this probe sits on the build-class and fallback decisions),
        # and a leftover legacy base file is forbidden content that must not
        # count as populated either.
        return False
    try:
        ro_conn = storage.open_db_readonly(db_path, allow_wal=True)
        try:
            row = ro_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not row:
                return False
            count = ro_conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            return count > 0
        finally:
            ro_conn.close()
    except Exception:  # noqa: BLE001 — unreadable/corrupt is intentionally not populated
        return False
