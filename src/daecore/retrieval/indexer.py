"""Daecore indexer — build/refresh the SQLite + sqlite-vec index from a Config.

Reads `[[sources]]` from daecore.toml, dispatches each to its declared parser,
embeds via fastembed (or a LoRA bundle), writes to SQLite via storage.py.
Content-hash caching: chunks whose id (sha256(content + path + section))
already produced an embedding under the current model are reused verbatim.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import re
import sys
import time
from collections.abc import Callable
from pathlib import Path

from daecore import envconf, storage
from daecore.config import Config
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
from daecore.parsers.builtin import collect_for_source
from daecore.retrieval.ingest_governor import (
    _default_ram_pct_fn,  # noqa: F401 — patched via indexer
    _ingest_ram_cap_pct,  # noqa: F401 — resolved via indexer
    _IngestRamGovernor,
)
from daecore.retrieval.memory_projection import (
    _populate_references_locked,
)
from daecore.retrieval.recall_policy import (
    FACET_SOURCE_CONTENT_TYPE as _FACET_SOURCE_CONTENT_TYPE,
)
from daecore.retrieval.recall_policy import (
    TRAP_BASE_SHAPES as _TRAP_BASE_SHAPES,
)
from daecore.retrieval.workspace_resolution import (
    _autodetect_workspace_config,  # noqa: F401 — patched/called via indexer
    _declared_lane_suppressed_by_ignore,  # noqa: F401 — resolved via indexer
    _discovered_source_names,
    _discovery_lane_report,  # noqa: F401 — resolved via indexer
    _merge_discovery_lane,  # noqa: F401 — resolved via indexer
    _resolve_workspace_config,
    _sources_to_manifest_data,
    _workspace_config_from_manifest,  # noqa: F401 — called via indexer
    _ws_source_manifest_key,
)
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
    from daecore.auto_init.walker import capture_discovery_inventory

    return _discovery_inventory_payload(
        capture_discovery_inventory(Path(config.repo_root)),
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
            'error': 'AdmissionSnapshotUnavailable',
        }
    return _discovery_inventory_payload(frozen)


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
    from daecore.auto_init.walker import capture_discovery_inventory

    current = capture_discovery_inventory(Path(config.repo_root))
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
    print(
        f'daecore: {len(notes)} workspace census change(s) detected while the '
        'build ran; publishing the admitted snapshot — changed files are '
        'picked up by the next sync.',
        file=sys.stderr,
    )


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
        print(line, file=sys.stderr)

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
    provs = _embedder_providers() or []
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
        conn = storage.open_db_readonly(str(config.index_path))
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
            print(
                f"daecore: config changed since last index "
                f"({stored_config_hash} -> {expected_hash}); "
                f"marking stale.",
                file=sys.stderr,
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

    def embed(self, texts, batch_size: int = 64, parallel=None):
        if self._cap_for_seq is None:
            yield from self._inner.embed(
                texts, batch_size=min(batch_size, self._cap), parallel=parallel,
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
                    batch_size=len(group), parallel=parallel,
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
    window = max(1, _embedder_seq_len(model_id))
    est_seq = int(len(text or '') / _DML_EST_CHARS_PER_TOKEN) + 2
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


def _memory_embed_progress_units(
    records: list,
    embedding_cache: dict[str, bytes | list[float]] | None = None,
    model_id: str | None = None,
) -> dict[str, int]:
    """Progress units for live memory records that will be embedded."""
    try:
        from daecore.memory.policy import TERMINAL_STATES
    except Exception:  # noqa: BLE001 — progress accounting must never block ingest
        TERMINAL_STATES = set()
    cache = embedding_cache or {}
    out: dict[str, int] = {}
    for record in records or []:
        content = getattr(record, 'content', '')
        if not content or content in cache:
            continue
        if getattr(record, 'state', None) in TERMINAL_STATES:
            continue
        if (getattr(record, 'metadata', None) or {}).get('scanner_flagged') is True:
            continue
        out[content] = _estimate_embed_progress_units(content, model_id)
    return out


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
    for path in ('model.tokenizer', 'tokenizer', 'model.model.tokenizer'):
        obj = inner
        try:
            for attr in path.split('.'):
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        try:
            params = dict(obj.padding or {})
            if not params or params.get('length') is not None:
                # Fixed-length padding: every batch is already seq_max, so
                # length-grouping cannot shrink shapes — and sizing groups by
                # content length would OVERSHOOT (the pad, not the content,
                # sets the attention cost). Stay on the fixed worst-case cap.
                return False
            obj.enable_padding(
                direction=str(params.get('direction') or 'right'),
                pad_id=int(params.get('pad_id') or 0),
                pad_type_id=int(params.get('pad_type_id') or 0),
                pad_token=str(params.get('pad_token') or '[PAD]'),
                pad_to_multiple_of=64,
            )
            return True
        except Exception:  # noqa: BLE001 — perf-only; the fixed cap is the safe fallback
            return False
    return False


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

    def embed(self, texts, batch_size: int = EMBED_BATCH_SIZE, parallel=None):
        yield from self._inner.embed(
            texts,
            batch_size=min(batch_size, self._cap),
            parallel=parallel,
        )

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _maybe_cap_cpu_batch(result, providers, model_id=None):
    """Apply the host-memory safety cap only when no accelerator is requested."""
    from daecore.inference.residency import embedder_target_for_providers

    if embedder_target_for_providers(providers) != "cpu":
        return result
    return _CpuBatchCapEmbedder(result, _auto_cpu_embed_cap(_embedder_seq_len(model_id)))


def make_embedder(providers=None, model_id: str | None = None):
    """Return an embedder for `model_id` (defaults to `storage.EMBED_MODEL`).

    Routes `daecore/*` model ids to `LoraOnnxEmbedder` (local ONNX bundle);
    everything else goes through fastembed. Both share the
    `.embed(texts, batch_size, parallel)` generator surface.

    The explicit `model_id` parameter wires `Config.embedder_model`
    through. Without it, the env-time `storage.EMBED_MODEL` wins and a
    TOML `[embedder] model = ...` would be silently ignored.

    Per-stage `_emit_embed_init` instrumentation captures where cold-start
    cost lives: provider resolution / model id check / module import /
    constructor call (the opaque part inside fastembed or LoraOnnxEmbedder).
    The fastembed branch's `factory_call` is the one to watch on cold disk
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
    # Allow-list check before any download — guards against typo-squat
    # model IDs reaching the network.
    storage._check_model_allowed(effective, storage.ALLOWED_EMBEDDER_MODELS, 'embedder')
    _emit_embed_init('allow_list_check', (time.perf_counter() - t) * 1000)
    branch = 'lora' if effective.startswith('daecore/') else 'fastembed'
    _profile_io.profile_write(
        f"daecore profile: embed_init.state branch={branch} "
        f"model={effective} providers={providers}"
    )
    if effective.startswith('daecore/'):
        t = time.perf_counter()
        from daecore.inference.lora_embedder import LoraOnnxEmbedder
        _emit_embed_init('lora_module_import', (time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        result = LoraOnnxEmbedder(providers=providers)
        _emit_embed_init('factory_call', (time.perf_counter() - t) * 1000)
        _emit_embed_init('total', (time.perf_counter() - t_total) * 1000)
        result = _maybe_cap_dml_batch(result, providers, model_id=effective)
        return _maybe_cap_cpu_batch(result, providers, model_id=effective)
    t = time.perf_counter()
    from fastembed import TextEmbedding
    _emit_embed_init('fastembed_import', (time.perf_counter() - t) * 1000)
    # Register + stage non-native ONNX encoders (e.g. gte-modernbert-base);
    # returns a local dir to load from when the model needs staging, else None.
    from daecore.inference.model_registry import register_embed_model
    specific_path = register_embed_model(effective)
    t = time.perf_counter()
    kwargs = {'specific_model_path': specific_path} if specific_path else {}
    # threads caps fastembed's ORT intra-op pool. fastembed exposes no
    # sess_options seam, so its sessions cannot get the allow_spinning=0
    # treatment resident_session_options gives its own sessions — the cap
    # bounds the worst-case spin burn instead (see providers module).
    from daecore.inference.providers import resident_intra_op_threads
    result = TextEmbedding(
        effective, providers=providers,
        threads=resident_intra_op_threads(), **kwargs,
    )
    _emit_embed_init('factory_call', (time.perf_counter() - t) * 1000)
    _emit_embed_init('total', (time.perf_counter() - t_total) * 1000)
    result = _maybe_cap_dml_batch(result, providers, model_id=effective)
    return _maybe_cap_cpu_batch(result, providers, model_id=effective)


class _BuildEmbedderLease:
    """One build-local embedder session, shared across the admission Stage-2
    gate and the pipeline embed/memory passes.

    Frozen identity `(model_id, providers, seq_len)`; the session is built
    lazily on first `.session()`/`.embed()` and reused, so a warm build that
    never has a real vector miss constructs no model at all. `.release()` drops
    the session (and `gc.collect()`s) so a later pass rebuilds it — the seam
    SEQUENTIAL residency uses to guarantee the embedder and the classifier are
    never resident at once. Never a module global: exactly one per build, so a
    released session can never be observed by another build."""

    def __init__(self, *, model_id: str, providers=None, seq_len: int | None = None):
        self._model_id = model_id
        self._providers = tuple(providers) if providers is not None else None
        self._seq_len = seq_len
        self._session = None
        self.constructions = 0

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def live(self) -> bool:
        return self._session is not None

    def session(self):
        if self._session is None:
            self._session = make_embedder(
                providers=list(self._providers) if self._providers is not None else None,
                model_id=self._model_id,
            )
            self.constructions += 1
        return self._session

    def embed(self, texts, batch_size: int = EMBED_BATCH_SIZE, parallel=None):
        return self.session().embed(texts, batch_size=batch_size, parallel=parallel)

    def release(self) -> None:
        if self._session is not None:
            self._session = None
            import gc

            gc.collect()


def _collect_chunks(config: Config) -> list[dict]:
    """Walk every [[sources]] entry and return the flat chunk list.

    Chunks from auto-parser sources are scanned for injection patterns.
    Flagged chunks are routed to quarantine and excluded from the index.
    Non-auto sources are passed through unchanged.
    """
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
            chunks = _collect_source_chunks(config, source)
            if getattr(source, 'parser', None) == 'auto':
                chunks = _scan_and_filter_auto_chunks(chunks)
            raw.extend(chunks)
    return raw


def _collect_source_chunks(config: Config, source) -> list[dict]:
    """Parse one source from its frozen membership when a build plan exists."""
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    if snapshot_store is None:
        return collect_for_source(source, config.repo_root)
    from daecore.parsers import get as get_parser

    parser = get_parser(source.parser)
    chunks: list[dict] = []
    for path in snapshot_store.planned_source_paths(config.repo_root, source.name):
        chunks.extend(parser(
            path,
            source.name,
            source.parser_options,
            config.repo_root,
        ))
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
    from daecore.auto_init.walker import CandidateFingerprint, _sha256_file

    try:
        snapshot_store.validate_snapshots()
        current_paths = tuple(sorted(set(_collect_source_files(config))))
        current = tuple(sorted(
            (
                CandidateFingerprint(
                    rel_path=snapshot_store.source_key(config.repo_root, path),
                    sha256=_sha256_file(path),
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


def _scan_and_filter_auto_chunks(chunks: list[dict]) -> list[dict]:
    """Scan auto-parser chunks; quarantine hits, return clean chunks only.

    Raises ScannerUnavailableError if the scanner cannot be imported, so
    callers can surface the failure rather than silently producing a
    partial or empty index.
    """
    try:
        from daecore.security.scanner import quarantine_record, scan_content
    except ImportError as exc:
        logging.getLogger(__name__).error(
            "Scanner module unavailable — refusing to admit %d chunk(s) to fail-closed. "
            "Install daecore with security extras to enable injection scanning. "
            "Error: %s",
            len(chunks),
            exc,
        )
        raise ScannerUnavailableError(
            f"daecore.security.scanner could not be imported: {exc}. "
            f"{len(chunks)} auto-parser chunk(s) would have been admitted unscanned. "
            "Install daecore with the security extras, or set "
            "DAECORE_ALLOW_EMPTY_REBUILD=1 to build without scannable sources."
        ) from exc

    clean: list[dict] = []
    for chunk in chunks:
        content = chunk.get('content', '')
        result = scan_content(content)
        if result.flagged:
            quarantine_record(
                content=content,
                source_path=chunk.get('source_path'),
                content_hash=result.content_hash,
                matched_patterns=result.matched_patterns,
            )
        else:
            clean.append(chunk)
    return clean


def _collect_source_files(config: Config) -> list[Path]:
    """All resolved file paths backing the configured sources.

    Used by the auto-inducer to compute a corpus_signature so drift
    detection can decide when the sidecar needs regeneration.
    """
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


def _group_chunks_by_shape(chunks: list[dict]) -> dict[str, list[dict]]:
    """Group chunks by their recorded `parser_trace.base_shape` so the
    inducer can scan per-shape evidence.

    `parser_trace` lives in `chunk['metadata']['parser_trace']`.
    Chunks lacking the key (e.g. from a source still using a legacy
    named parser instead of `parser = "auto"`) are dropped from the
    induction scan; they won't gain induced fields until they migrate.
    """
    by_shape: dict[str, list[dict]] = {}
    for c in chunks:
        meta = c.get('metadata')
        if not isinstance(meta, dict):
            continue
        trace = meta.get('parser_trace')
        if not isinstance(trace, dict):
            continue
        shape = trace.get('base_shape')
        if not isinstance(shape, str):
            continue
        by_shape.setdefault(shape, []).append(c)
    return by_shape


def _maybe_run_induction(
    config: Config, raw: list[dict]
) -> list[dict]:
    """Run the auto-inducer when `[induce] enabled = true`, then
    re-apply the freshly-emitted sidecar's rules to `raw` in-place.

    Two-step flow:
      1. `inducer.run_induction_pass` examines the current chunks, decides
         whether the sidecar needs regeneration (drift / first-run /
         unreadable), and writes `.daecore/induced-rules.json`.
      2. Clear the `induced_rules._LOADED_CACHE` so the just-emitted
         sidecar is read fresh, then call `induced_rules.apply` on each
         shape's chunks. This enriches metadata WITHOUT re-parsing every
         source file — cheap, since apply is pure regex over `content`.

    No-op when `enabled=false`, when chunks lack `parser_trace`, or when
    the inducer reports `status=skipped` and the existing sidecar is
    already applied at parse time.
    """
    if not config.induce.enabled:
        return raw
    if not config.induce.reinduce_on_index:
        # `enabled=true, reinduce_on_index=false` means: trust whatever
        # sidecar is already on disk. apply already ran at parse time via
        # parse_auto → induced_rules.apply; do NOT regenerate the sidecar
        # under the user. This is the realistic mode for hand-authored
        # `.daecore/induced-rules.json` workflows or for keeping induction
        # output stable across automated index passes.
        return raw

    # Local import: keep the indexer's hot path free of the inducer's
    # ~50ms import cost when induction is off (the default).
    from daecore.parsers import induced_rules, inducer

    by_shape = _group_chunks_by_shape(raw)
    if not by_shape:
        # No chunks carry parser_trace — sources still pinned to legacy
        # named parsers. Nothing to induce on.
        return raw

    result = inducer.run_induction_pass(
        config.repo_root,
        chunks_by_shape=by_shape,
        file_paths=_collect_source_files(config),
        config=inducer.InductionConfig(
            confidence_threshold=config.induce.confidence_threshold,
            min_corpus_size=config.induce.min_corpus_size,
        ),
    )
    if result['status'] != 'emitted':
        # Sidecar unchanged (status=skipped, reason=unchanged) or wasn't
        # written. The chunks already have whatever rules the previous
        # parse-time apply added (from the on-disk sidecar). Nothing else
        # to do here.
        return raw

    # Fresh sidecar on disk; re-apply per shape so the chunks getting
    # indexed pick up newly-promoted rules without a re-parse pass.
    induced_rules._clear_cache()
    loaded = induced_rules.load_sidecar(config.repo_root)
    for shape, chunks in by_shape.items():
        induced_rules.apply(
            chunks, loaded,
            base_shape=shape,
            source_name=(chunks[0].get('source') if chunks else 'auto'),
            parser_name='auto',
        )
    return raw


def _maybe_run_classifier(
    config: Config, raw: list[dict]
) -> list[dict]:
    """Run the LoRA span classifier over uncovered chunks when
    `[induce.classifier] enabled = true` AND the bundle exists.

    Cost-control: the classifier itself skips chunks where regex induction
    already extracted a field. So even when enabled, only the prose-only
    minority of chunks pay inference cost.

    No-op when: classifier disabled, bundle path missing, or model load
    fails. All failure paths are non-fatal; indexing proceeds with no
    induced_spans on those chunks.
    """
    cls_cfg = config.induce.classifier
    if not cls_cfg.enabled:
        return raw

    bundle_path = Path(cls_cfg.bundle_path)
    if not bundle_path.is_absolute():
        bundle_path = config.repo_root / bundle_path
    if not bundle_path.is_dir():
        # Silent miss — opting in without a trained bundle is a common
        # half-configured state during development.
        return raw

    # Local import keeps the indexer's hot path free of the ~3-5s
    # transformers + peft + torch import cost when the classifier is off.
    from daecore.parsers import span_classifier

    # `skip_when_rules_applied=False` matches the coverage/precision
    # gate the bundle was trained against (88.7% coverage / 96.3%
    # precision on the n=ALL judged pool). The default in
    # `span_classifier.apply` skips chunks where a regex rule already
    # fired, which would miss prose-rich chunks that also happen to
    # have one structured field. The eval scripts in `eval/p5_*.py`
    # all pass False; producing matching production behavior is the
    # only way the published precision number describes shipped output.
    span_classifier.apply(
        raw,
        bundle_path=bundle_path,
        score_threshold=cls_cfg.score_threshold,
        skip_when_rules_applied=False,
    )
    return raw


def _enrich_chunks_after_parse(
    config: Config,
    raw: list[dict],
    *,
    full_corpus: bool,
) -> list[dict]:
    """Single entry point for post-parse enrichment hooks.

    Shared by the full rebuild and the delta path
    (`delta_update_for_file`). Without this seam, the paths diverged:
    the delta path silently skipped classifier
    inference, so an edit to one file produced different metadata than
    a full rebuild.

    `full_corpus=True` runs corpus-wide hooks (induction) in addition
    to per-chunk hooks. The delta path passes False because re-mining
    a single file's chunks would compute wrong evidence totals; that
    case is handled by `parse_auto`'s parse-time sidecar apply for the
    `reinduce_on_index=False` mode and is the caller's responsibility
    for `reinduce_on_index=True` (enqueue a full rebuild on corpus
    signature change).
    """
    if full_corpus:
        raw = _maybe_run_induction(config, raw)
    raw = _maybe_run_classifier(config, raw)
    return raw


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
    """The comprehension classifier for this ingest pass, or None.

    Sources are `embedding_eligible` by default, so this normally defers to the
    serving module's `available()` check: a workspace with no model bundle pays
    only the cheap directory probe and gets None (deterministic/NULL stamping).
    Returns None early only when every source has opted out.

    `providers` pins the classifier's ONNX execution providers; the build passes
    the CPU list under sequential-cpu-classifier residency so the classifier
    yields the accelerator to the embedder. None keeps the bulk GPU-first default.
    """
    if not any(getattr(s, 'embedding_eligible', False) for s in config.sources):
        return None
    from daecore.inference import comprehension_classifier as cc
    return cc.load_default(providers=providers)


def _chunk_base_shape(chunk: dict) -> str | None:
    """The auto parser's detected `base_shape` for a chunk, if recorded.

    The auto path stamps `metadata.parser_trace.base_shape` on every chunk it
    emits (even with no induced-rules sidecar), so a renamed or archived bullet
    log -- parser='auto', not name-matched -- is recognised as trap by shape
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
    discovered_source_names: frozenset[str] = frozenset(),
) -> dict | None:
    """Plan the ingest classify pass over `chunks` WITHOUT touching the GPU.

    Resolves the deterministic facets and the warm-cache hits, returning a plan
    dict (`groups` / `det` / `corpus_dates` / `clf_idx` / `clf_stamps` /
    `discovered_source_names`) the caller feeds to `_run_classify` (the one
    batched model pass) and then to `_stamp_chunks_from_plan`. The split lets
    the global core size ONE progress bar up front: `len(plan['clf_idx'])` is
    the GPU work this workspace adds. Returns None for an empty chunk list
    (nothing to stamp).

    Deterministic facets (override > frontmatter `type:` > retired trap source
    shapes) always apply and yield a single-element content_types set with NULL
    posteriors/versions/confidence — `facet_confidence IS NULL` remains the
    deterministic-stamp marker. Sections with no deterministic signal go to
    `clf_idx` (the comprehension classifier, run later) ONLY when their source
    is `embedding_eligible`; a warm `facet_cache` hit reuses the prior stamp
    verbatim (keyed by the workspace-scoped chunk id, invalidated on a
    classifier/tau version change). Sections with neither a deterministic signal
    nor an eligible classifier stay unstamped (NULL).

    `discovered_source_names`: the subset of `config.sources` names that the
    two-lane discovery cascade admitted (`_merge_discovery_lane`), as opposed
    to an operator-declared `[[sources]]` entry. Threaded through to
    `_stamp_chunks_from_plan` (via the returned plan) so a discovery-admitted
    chunk with no deterministic authority signal falls back to the
    ranking-neutral `'unknown'` floor instead of `'canonical'` — an
    auto-discovered file earns only the authority a real signal (override /
    frontmatter / `[[roots]]`) gives it. Empty by default: a caller that
    cannot cheaply determine discovery provenance (e.g. the single-file delta
    path) gets today's declared-lane behavior unchanged, never a crash.
    """
    if not chunks:
        return None
    from daecore.retrieval import facet_classifier as _fc

    groups = group_logical_sections(chunks)

    # Sources whose chunks may be CLASSIFIER-stamped — eligible by default; a
    # source opts out with `embedding_eligible = false`. The deterministic
    # signals (frontmatter/override) are ungated and stamp regardless; this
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
        resolved = _fc.resolve_deterministic_facets(
            sp,
            first.get('section_path'),
            first.get('content') or '',
            doc_fm,
            config.overrides,
            config.roots,
        )
        if resolved.content_type is None:
            # Last-resort deterministic tier. The source NAME maps to its routing
            # facet first (operator intent: a source named `decisions` is a
            # decision even if its file happens to parse as a dated log); only an
            # unnamed/renamed trap log (no facet name) falls back to its detected
            # trap base_shape. Keeps a zero-config operator's facet sources
            # reachable through the facet-routed recall tools with no classifier.
            facet_ct = _FACET_SOURCE_CONTENT_TYPE.get(first.get('source'))
            if facet_ct is None and _chunk_base_shape(first) in _TRAP_BASE_SHAPES:
                facet_ct = 'trap'
            if facet_ct is not None:
                resolved = _fc.DeterministicFacets(
                    content_type=facet_ct,
                    lifecycle=resolved.lifecycle,
                    authority=resolved.authority,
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
        'discovered_source_names': discovered_source_names,
    }


def _run_classify(
    classifier,
    plans: list[dict],
    *,
    progress=None,
    progress_base: int = 0,
    progress_span: int | None = None,
    governor=None,
) -> None:
    """Run the comprehension classifier over every plan's pending sections in
    ONE batched pass and scatter the stamps back into each plan's `clf_stamps`.

    `plans` is a list of `_plan_facets` results (one per workspace) — the
    classifier is a global singleton, so all workspaces' eligible sections
    classify together in a single model pass. With `progress` given, advance
    that SHARED bar across `[progress_base, progress_base + progress_span]`
    (the global core's unified `ingesting` bar); otherwise own a private
    `ingesting (classify)` bar (the single-doc delta path). No-op when nothing
    needs classifying or `classifier` is None.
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

    if progress is None:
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
        if not _bar:
            # Enter the renderer so it can borrow an enclosing lifecycle rail.
            # Constructing Progress without entering it bypasses that ownership
            # handshake and makes every bounded classify window emit a separate
            # captured progress record.
            owned = Progress('  ingesting (classify)', total)
            owned.__enter__()
            _bar.append(owned)
        _bar[0].update(done)

    try:
        results = classifier.classify_batch(texts, on_progress=_on_progress)
    except BaseException:
        # A failed classify pass must render the bar as failed, not green — the
        # direct close() (no context manager here) needs the status. The shared
        # bar is the caller's to close.
        if _bar:
            _bar[0].close('fail')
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
    from daecore.memory.coordinates import (
        DEFAULT_ACTION_VECTOR,
        ContentType,
        primary_content_type,
    )
    groups = plan['groups']
    det = plan['det']
    corpus_dates = plan['corpus_dates']
    clf_stamps = plan['clf_stamps']
    # Names of `[[sources]]` entries the two-lane discovery cascade admitted
    # (not operator-declared). `.get` + `or` tolerates a plan built before this
    # key existed (defensive; every live caller now populates it).
    discovered_source_names = plan.get('discovered_source_names') or frozenset()
    for i, (group, d, corpus_date) in enumerate(
        zip(groups, det, corpus_dates, strict=True)
    ):
        content_type = d.content_type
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
            # The primary's posterior (observation residual has none — fall
            # back to the strongest facet evidence). Non-NULL marks the stamp
            # as classifier-derived.
            facet_confidence = facet_posteriors.get(
                content_type, max(facet_posteriors.values()),
            )
        action_vector = None
        if content_type is not None:
            try:
                action_vector = DEFAULT_ACTION_VECTOR[ContentType(content_type)].value
            except (ValueError, KeyError):
                action_vector = None
        zone = _zone_for_source_path(group[0].get('source_path'))
        # Discovery-lane provenance is a per-SOURCE fact (the cascade admits
        # whole files, not sections), so it is resolved once per group rather
        # than per chunk. `first.get('source')` names the `[[sources]]` entry
        # (declared or cascade-synthesized) this group's file was collected
        # under — see `_collect_chunks` / `collect_for_source`.
        is_discovered = group[0].get('source') in discovered_source_names
        for c in group:
            c['content_type'] = content_type
            c['content_types'] = list(content_types) if content_types else None
            c['lifecycle_state'] = d.lifecycle
            if d.authority:
                # A real signal (override > frontmatter > `[[roots]]`) always
                # wins, for both a declared and a discovery-admitted file — an
                # auto-discovered file that earns a signal keeps it unchanged.
                c['authority'] = d.authority
            elif is_discovered:
                # No operator declared this file in `[[sources]]`; nobody
                # vetted it. Falling back to 'canonical' here would let an
                # auto-admitted file outrank operator-declared content it was
                # never trusted at that level (oci_ranker._AUTHORITY_LADDER
                # treats an unrecognized label as a null/neutral axis, NOT the
                # ladder floor — the conservative-but-not-punitive contract).
                c['authority'] = 'unknown'
            else:
                # Unstamped DECLARED (or convention-autodetected) corpus is
                # canonical by the epistemic bridge (None -> canonical): the
                # operator vouched for this source by declaring/absorbing it,
                # even without an explicit authority stamp. Unchanged from
                # pre-two-lane behavior.
                c['authority'] = 'canonical'
            # Provenance (HOW a file entered the corpus) is orthogonal to its
            # authority (WHAT trust level it carries) — stamp it regardless of
            # which branch above fired. Not yet a `chunks` table column
            # (storage schema follow-up); carried on the in-memory chunk so a
            # future persistence pass has nothing left to wire on this side.
            c['discovered_by'] = 'cascade' if is_discovered else None
            c['facet_confidence'] = facet_confidence
            c['action_vector'] = action_vector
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
    discovered_source_names: frozenset[str] = frozenset(),
) -> None:
    """Plan, classify, and stamp `chunks` in place — the single-doc delta path's
    self-contained classify pass (own `ingesting (classify)` bar). The global
    rebuild drives the three steps directly so it can share one `ingesting` bar
    across embed + classify + memory; this wrapper keeps the delta caller's
    contract unchanged.

    `discovered_source_names` defaults to empty: the single-file delta path
    (`delta_update_for_file`, this wrapper's only caller today) resolves its
    `config` once, up front, from a caller that does not cheaply know which of
    `config.sources` the discovery cascade admitted — see `_stamp_chunks_from_plan`.
    Threading a real set through here (once the delta path's caller can supply
    one) is a follow-up; today it reproduces the pre-existing declared-lane
    fallback for every chunk, same as before this parameter existed.
    """
    plan = _plan_facets(
        config, chunks, classifier=classifier,
        facet_cache=facet_cache, workspace_id=workspace_id,
        discovered_source_names=discovered_source_names,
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


def files_modified_since_indexed(config: Config) -> list[Path]:
    """Source files whose mtime is newer than the index's `indexed_at`.

    Used by the live-reindex watcher to catch a small race window:
    the period between warmup completing (when `indexed_at` was set
    to "now") and `Observer.start()` firing. Edits made in that
    window are not watchdog events — the file system event happened
    before watcher registration. The mtime sweep replays them as
    synthetic events at watcher startup.

    Returns absolute paths. Empty list if the index doesn't exist
    yet or the timestamp can't be read (caller decides what to do).
    """
    from daecore.storage.index_generations import resolve_index_path

    p = resolve_index_path(Path(config.index_path))
    if not p.exists():
        return []
    conn = None
    try:
        conn = storage.open_db(str(config.index_path))
        threshold = _indexed_at_threshold(conn)
    except Exception:
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    if threshold is None:
        return []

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
            try:
                if src.is_file() and src.stat().st_mtime > threshold:
                    out.append(src.resolve())
            except OSError:
                continue
    return out


def _current_source_file_map(config: Config) -> dict[str, Path]:
    """Return current indexed source files keyed by stored source_path form."""

    out: dict[str, Path] = {}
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
                if not src.is_file():
                    continue
                resolved = src.resolve()
                source_path = normalize_source_path(resolved, config.repo_root)
            except OSError:
                continue
            # Preserve first-source-wins semantics for overlapping sources.
            out.setdefault(source_path, resolved)
    return out


def _corpus_source_paths_in_index(config: Config) -> set[str]:
    """Corpus (doc-derived) source paths in the index, EXCLUDING memory rows.

    Memory projections carry non-file provenance and must not look like a
    deleted source when compared against the current on-disk source set."""
    conn = storage.open_db(str(config.index_path))
    try:
        rows = conn.execute(
            "SELECT DISTINCT source_path FROM chunks "
            "WHERE memory_class = 'corpus' AND source_path IS NOT NULL "
            "AND source_path <> ''"
        ).fetchall()
        return {str(row['source_path']) for row in rows}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _reembed_content_drift(config: Config) -> str | None:
    """Reason string when the on-disk corpus differs from what the index was
    built from, else None. ``--reembed-only`` re-vectors EXISTING chunks and
    never re-reads sources, so a content change means a re-vector would stamp
    stale text as fresh — the caller must fall back to a full build instead.

    Coverage: modified/added sources are caught by mtime
    (``files_modified_since_indexed`` > ``indexed_at``); removed sources by the
    corpus source-path set diff. Residual: a file restored with a BACKDATED
    mtime (``cp -p`` / ``rsync -a`` / tar) escapes the mtime check — accepted,
    since a full ``refresh`` re-parses unconditionally and self-heals it."""
    modified = files_modified_since_indexed(config)
    if modified:
        return f"{len(modified)} source file(s) changed since the last build"
    removed = _corpus_source_paths_in_index(config) - set(
        _current_source_file_map(config)
    )
    if removed:
        return f"{len(removed)} indexed source file(s) no longer exist"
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
    file, the one declared first in `daecore.toml` wins. Documented
    in README; `daecore doctor` warns on overlap. Full `refresh_archive`
    walks all sources and dedupes via chunk_id, preserving today's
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
    if file_exists:
        match = _matching_source(config, abs_path)
        if match is None:
            return {
                'action': 'no_match',
                'source_path': source_path_str,
                'inserted': 0, 'deleted': 0, 'unchanged': 0,
                'chunk_count': 0,
            }
        source, source_path_str = match
        from daecore.parsers import get as get_parser
        parser = get_parser(source.parser)
        parsed_chunks = list(
            parser(abs_path, source.name, source.parser_options, repo_root)
        )
        # Per-chunk enrichment (LoRA span classifier) must run on the
        # delta path too — otherwise an edit produces a chunk shape that
        # differs from `build_index`. Sidecar rules are already applied
        # by `parse_auto`; full-corpus induction is skipped because it
        # would compute wrong evidence on a single-file slice. When
        # `reinduce_on_index=True` a corpus-signature change requires a
        # full rebuild, handled at the watcher level.
        parsed_chunks = _enrich_chunks_after_parse(
            config, parsed_chunks, full_corpus=False,
        )

    # Dedupe by chunk_id, first-write-wins, exactly as the full rebuild does
    # before row staging. A parser
    # that emits two chunks with identical content+source_path+section_path
    # would otherwise carry both into `to_insert`, and the second
    # `insert_chunk` would hit the FTS5/vec0 rowid uniqueness constraint and
    # roll the whole delta back — where a full build of the same corpus
    # collapses them and succeeds. Done at the TOP so every downstream step
    # (facet stamping, exemplar-set detection, embedding, insert planning)
    # sees the same deduped set the full build inserts. No-op on the
    # file-deleted path where `parsed_chunks` is empty.
    if parsed_chunks:
        _seen_ids: set[str] = set()
        _deduped: list[dict] = []
        for _c in parsed_chunks:
            _cid = storage.chunk_id(
                _c['content'], _c.get('source_path', ''), _c.get('section_path'),
                workspace_id=workspace_id,
            )
            if _cid in _seen_ids:
                continue
            _seen_ids.add(_cid)
            _deduped.append(_c)
        parsed_chunks = _deduped

    new_ids = [
        storage.chunk_id(
            c['content'], c.get('source_path', ''), c.get('section_path'),
            workspace_id=workspace_id,
        )
        for c in parsed_chunks
    ]
    new_id_set = set(new_ids)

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
        }

    conn = storage.open_db(db_path)
    try:
        # Scope the existing-row lookup by workspace when this is a global-index
        # delta. A bare `WHERE source_path = ?` would match a SIBLING workspace's
        # same-relative-path rows. The `AND workspace_id = ?` clause is added ONLY
        # when workspace_id is set — for single-repo (None) the legacy rows carry
        # `workspace_id IS NULL`, and `= NULL` matches nothing, so the unscoped
        # form is kept byte-identical (avoids the NULL-comparison trap).
        if workspace_id:
            rows = conn.execute(
                "SELECT id, rowid, content_type, lifecycle_state, authority, "
                "facet_confidence "
                "FROM chunks WHERE source_path = ? AND workspace_id = ?",
                (source_path_str, workspace_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, rowid, content_type, lifecycle_state, authority, "
                "facet_confidence "
                "FROM chunks WHERE source_path = ?",
                (source_path_str,),
            ).fetchall()
        existing_ids = {r['id']: r['rowid'] for r in rows}
        existing_id_set = set(existing_ids)
        # Old facet-filter columns, keyed by chunk id. Only these three drive
        # `_rowids_for_facets`, so only a change to them can stale the live
        # searcher's facet-rowid cache (corpus_date is served via the
        # mtime-keyed result cache, facet_confidence is a float and not a
        # filter). Used below to decide whether a re-stamp of an unchanged
        # chunk warrants a cache invalidation signal to the watcher.
        old_facets = {
            r['id']: (r['content_type'], r['lifecycle_state'], r['authority'])
            for r in rows
        }
        to_delete = existing_id_set - new_id_set
        to_insert = [
            c for c, cid in zip(parsed_chunks, new_ids, strict=True)
            if cid not in existing_id_set
        ]
        unchanged = existing_id_set & new_id_set

        # Embed inserts BEFORE the transaction. ONNX inference can take
        # 100ms+ per chunk; doing it inside the transaction would hold
        # SQLite write locks longer than necessary.
        new_embeddings: dict[str, bytes] = {}
        if to_insert:
            providers = _embedder_providers()
            # `refresh --incremental` reaches this per-file delta path; the
            # embedder cold-load here is the same multi-second wait as a full
            # rebuild. Spin on stderr so the wait is legible. On the daemon
            # watcher's non-TTY stream this degrades to a single `label …`
            # line then the result — no carriage-return animation.
            with _term_task('loading embedder', stream=sys.stderr) as _t:
                model = make_embedder(providers=providers, model_id=effective_embedder)
                _t.stop(detail=effective_embedder)
            texts = [c['content'] for c in to_insert]
            insert_ids = [
                storage.chunk_id(
                    c['content'], c.get('source_path', ''), c.get('section_path'),
                    workspace_id=workspace_id,
                )
                for c in to_insert
            ]
            # parallel=None → in-process; fastembed's spawn workers can't see
            # a runtime-registered custom encoder (gte) and 1 worker gives no
            # parallelism (the full-build vector stage uses the same posture).
            # strict: ids and embeddings derive from the same to_insert list; a
            # short embed batch must raise, not mispair vectors against ids.
            for cid, emb in zip(
                insert_ids,
                model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None),
                strict=True,
            ):
                new_embeddings[cid] = storage.pack_float32(emb)
            del model

        # Facet + corpus_date stamping covers the FULL set of the document's
        # current chunks, not just the inserts. A frontmatter-only edit
        # (`date:`/`authority:`/`type:`/`status:`) changes no chunk content, so
        # it yields zero inserts — yet the deterministic facets and corpus_date
        # of every still-present chunk may have moved. Classifying over
        # unchanged + inserted together also keeps a logical section grouped
        # correctly (group_logical_sections runs once over the whole doc).
        #
        # The comprehension classifier is text-in and version-pinned: the
        # delta stamps exactly what a full rebuild stamps for the same text,
        # so there is no per-corpus classifier state to load or reconcile.
        unchanged_facet_ids: set[str] = set()
        facets_restamped = False
        if file_exists and parsed_chunks:
            _classify_and_stamp_facets(
                config, parsed_chunks, classifier=_load_ingest_classifier(config),
                workspace_id=workspace_id,
            )
            unchanged_facet_ids = unchanged

        # Pre-compute graph reference extraction for inserted chunks so
        # the work runs OUTSIDE the SQLite transaction (registry build
        # walks the filesystem; pattern compile is regex). Keeping the
        # write window short reduces lock contention with concurrent
        # readers. When graph is disabled this is effectively a no-op.
        graph_refs_to_insert: list[tuple[str, list[tuple[str, str, float]]]] = []
        if config.graph.enabled and config.graph.patterns and to_insert:
            try:
                from daecore.graph import extract as graph_extract
                indexed_files: list[Path] = []
                for source in config.sources:
                    indexed_files.extend(expand_paths(
                        source.path, source.path_glob, source.glob,
                        source.recursive, config.repo_root,
                        exclude_globs=source.exclude_globs,
                    ))
                registry = graph_extract.build_reference_registry(
                    config.repo_root, indexed_files,
                )
                compiled = graph_extract.compile_patterns(config.graph)
                for chunk in to_insert:
                    cid = storage.chunk_id(
                        chunk['content'],
                        chunk.get('source_path', ''),
                        chunk.get('section_path'),
                        workspace_id=workspace_id,
                    )
                    refs = graph_extract.extract_references(
                        chunk['content'], registry, compiled,
                    )
                    own_path = chunk.get('source_path') or ''
                    refs = [(d, t, c) for d, t, c in refs if d != own_path]
                    graph_refs_to_insert.append((cid, refs))
            except Exception as e:  # noqa: BLE001
                # Reference extraction is best-effort. A graph-extract
                # failure must not block the chunk insert path; the next
                # full `refresh_archive` will reconcile.
                print(
                    f"  graph references skipped for delta ({e})",
                    file=sys.stderr,
                )
                graph_refs_to_insert = []

        # Single transaction: apply all deletes + inserts atomically.
        cur = conn.cursor()
        cur.execute('BEGIN')
        try:
            for chunk_id_val in to_delete:
                rowid = existing_ids[chunk_id_val]
                # FTS5 + vec0 require explicit DELETE-by-rowid; CASCADE
                # only covers FK relationships, not virtual-table sidecars.
                cur.execute('DELETE FROM chunks_fts WHERE rowid = ?', (rowid,))
                cur.execute('DELETE FROM vec_chunks WHERE rowid = ?', (rowid,))
                cur.execute(
                    'DELETE FROM chunk_references WHERE src_chunk_id = ?',
                    (chunk_id_val,),
                )
                cur.execute('DELETE FROM chunks WHERE id = ?', (chunk_id_val,))

            # File-level dst-side cleanup: when a file is deleted from
            # disk (no parsed chunks AND existing chunks for this path),
            # references in OTHER files that pointed AT this path become
            # orphans. The full rebuild rewrites all references and
            # self-cleans; the delta path didn't, leaving stale
            # `dst_source_path` rows visible to graph expansion queries.
            file_was_deleted = not file_exists and existing_id_set
            if file_was_deleted:
                if workspace_id:
                    # Global index: refs from OTHER workspaces may point at the
                    # SAME relative `dst_source_path`. `chunk_references` has no
                    # workspace_id column, but `src_chunk_id` is
                    # workspace-namespaced and joins back to `chunks.workspace_id`
                    # — scope the orphan cleanup to refs whose SOURCE chunk is in
                    # this workspace so a sibling workspace's same-path refs
                    # survive. (Refs whose src chunk was itself just deleted are
                    # already gone via the per-chunk src_chunk_id delete above.)
                    cur.execute(
                        'DELETE FROM chunk_references WHERE dst_source_path = ? '
                        'AND src_chunk_id IN ('
                        '  SELECT id FROM chunks WHERE workspace_id = ?'
                        ')',
                        (source_path_str, workspace_id),
                    )
                else:
                    cur.execute(
                        'DELETE FROM chunk_references WHERE dst_source_path = ?',
                        (source_path_str,),
                    )

            now_epoch = int(time.time())
            for chunk in to_insert:
                # Tag the workspace BEFORE insert so the stored row carries it
                # (storage.insert_chunk reads chunk['workspace_id']); a None tag
                # leaves the column NULL, the single-repo shape. Mirrors the
                # global build core (it sets c['workspace_id'] per workspace).
                if workspace_id:
                    chunk['workspace_id'] = workspace_id
                cid = storage.chunk_id(
                    chunk['content'],
                    chunk.get('source_path', ''),
                    chunk.get('section_path'),
                    workspace_id=workspace_id,
                )
                emb = new_embeddings[cid]
                storage.insert_chunk(
                    conn, chunk=chunk, embedding=emb, now_epoch=now_epoch,
                )

            # Insert pre-computed graph references for new chunks. Mirrors
            # what `_populate_references` does at full-rebuild time so
            # graph expansion stays consistent across delta vs full paths.
            for cid, refs in graph_refs_to_insert:
                storage.insert_references(conn, cid, refs)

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
                    storage.chunk_id(
                        c['content'],
                        c.get('source_path', ''),
                        c.get('section_path'),
                        workspace_id=workspace_id,
                    ): c
                    for c in parsed_chunks
                }
                for cid in unchanged_facet_ids:
                    c = stamped_by_id.get(cid)
                    if c is None:
                        continue
                    storage.update_chunk_facets(
                        conn,
                        cid,
                        content_type=c.get('content_type'),
                        content_types=c.get('content_types'),
                        lifecycle_state=c.get('lifecycle_state'),
                        authority=c.get('authority'),
                        facet_confidence=c.get('facet_confidence'),
                        action_vector=c.get('action_vector'),
                        corpus_date=c.get('corpus_date'),
                        facet_posteriors=c.get('facet_posteriors'),
                        classifier_version=c.get('classifier_version'),
                        tau_version=c.get('tau_version'),
                        zone=c.get('zone'),
                        now_epoch=now_epoch,
                    )
                    # Signal a cache invalidation only when a facet-FILTER
                    # column actually flipped. A corpus_date-only move is
                    # served fresh by the mtime-keyed result cache and must not
                    # force a vocab-cache reread on every no-op file touch.
                    new_facets = (
                        c.get('content_type'),
                        c.get('lifecycle_state'),
                        c.get('authority'),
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
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        # Determine action label for the SSE event consumer.
        if not file_exists:
            action = 'deleted'
        elif not existing_id_set:
            action = 'created'
        elif to_insert or to_delete:
            action = 'modified'
        else:
            action = 'no_chunks'  # no-op (e.g., file touched but content unchanged)

        # `inserted_ids` / `deleted_ids` let the SSE consumer (Console)
        # animate the affected chunks specifically — pulse new nodes,
        # red-flash deleted ones — instead of refetching the whole
        # graph and diffing client-side. Keep counts too for log
        # ergonomics (CHANGELOG, doctor, etc).
        inserted_ids = [
            storage.chunk_id(
                c['content'], c.get('source_path', ''), c.get('section_path'),
                workspace_id=workspace_id,
            )
            for c in to_insert
        ]
        deleted_ids = list(to_delete)

        return {
            'action': action,
            'source_path': source_path_str,
            'inserted': len(to_insert),
            'deleted': len(to_delete),
            'unchanged': len(unchanged),
            'chunk_count': storage.get_chunk_count(conn),
            'inserted_ids': inserted_ids,
            'deleted_ids': deleted_ids,
            # True when an unchanged chunk's facet-filter columns moved on a
            # zero-insert edit (e.g. a frontmatter authority flip) — the
            # watcher uses it to invalidate the searcher's facet-rowid cache,
            # which inserted/deleted counts alone would miss.
            'facets_restamped': facets_restamped,
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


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
            print(
                f"  cache invalidated: {old_model}/{old_dim}/{old_max_seq} -> "
                f"{eff_model}/{eff_dim}/{eff_max_seq}",
                file=sys.stderr,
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


def _read_existing_facets(conn) -> dict[str, object]:
    """Read ``{chunk_id: FacetStamps}`` of classifier-derived stamps from the
    existing index, for warm-rebuild reuse (see `_classify_and_stamp_facets`).

    Only classifier-derived rows are cached (``classifier_version`` NOT NULL);
    deterministic stamps (override / frontmatter / source-name) are cheap to
    recompute and carry no classifier_version. Reuse is gated downstream on the
    cached (classifier_version, tau_version) matching the live classifier, so a
    model or threshold update invalidates every entry. Fail-soft: any read
    error returns an empty cache, so the rebuild just re-classifies.
    """
    from daecore.inference.comprehension_classifier import FacetStamps
    try:
        rows = conn.execute(
            "SELECT id, content_types, facet_posteriors, classifier_version, "
            "tau_version FROM chunks WHERE classifier_version IS NOT NULL"
        ).fetchall()
    except Exception:
        return {}
    out: dict[str, object] = {}
    for r in rows:
        out[r['id']] = FacetStamps(
            content_types=tuple(storage.decode_content_types(r['content_types'])),
            posteriors=storage.decode_posteriors(r['facet_posteriors']),
            classifier_version=r['classifier_version'],
            tau_version=r['tau_version'],
        )
    return out


def _read_existing_memory_embeddings(
    conn,
    embedder_model: str | None = None,
    embed_dim: int | None = None,
) -> dict[str, bytes]:
    """Read ``{record_content: embedding}`` for the existing memory rows, so a
    warm rebuild re-projects unchanged memories without re-embedding them.

    Keyed by RAW content (not the `mem:<id>` row id): identical text always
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


class ScannerUnavailableError(RuntimeError):
    """Raised when the injection scanner cannot be imported but auto-parser
    sources require scanning. A rebuild that drops all auto-parser content
    silently would turn a dependency-install bug into a silent recall outage.
    Set `DAECORE_ALLOW_EMPTY_REBUILD=1` to explicitly proceed with a build
    that excludes unscannable auto-parser content (intentional for testing).
    """


def _collect_chunks_no_auto(config: Config) -> list[dict]:
    """Like _collect_chunks but excludes auto-parser sources entirely.

    Used only by the DAECORE_ALLOW_EMPTY_REBUILD=1 opt-out path when the
    scanner is unavailable and the user has explicitly chosen to proceed
    with a partial index (testing / known-broken environments).
    """
    from daecore.parsers import source_text_overrides

    raw: list[dict] = []
    snapshot_store = getattr(config, 'discovery_content_snapshot_store', None)
    _validated_build_source_plan(config)
    source_overrides = (
        snapshot_store.source_mapping(config.repo_root)
        if snapshot_store is not None
        else {}
    )
    with source_text_overrides(source_overrides):
        for source in config.sources:
            if getattr(source, 'parser', None) == 'auto':
                continue
            raw.extend(_collect_source_chunks(config, source))
    return raw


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
        print(
            f"  daecore: declared source {name!r} in workspace "
            f"{workspace_id!r} matched 0 files{prev_note}; {other_chunk_count} "
            f"chunk(s) still resolve from other sources",
            file=sys.stderr,
        )
    if not collapsed:
        return
    names = ", ".join(f"{n!r} ({c} row(s))" for n, c in collapsed)
    if allow_empty:
        print(
            f"  daecore: DAECORE_ALLOW_EMPTY_REBUILD set — dropping "
            f"previously-indexed content for zero-matching declared "
            f"source(s): {names}",
            file=sys.stderr,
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
    swap), the empty-rebuild guard, and the per-workspace fail-closed scanner
    gate (`DAECORE_ALLOW_EMPTY_REBUILD=1` relaxes both).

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
    started = time.perf_counter()
    result = build_global_index(config, registry)
    duration_ms = (time.perf_counter() - started) * 1000
    result[LAST_INDEX_DURATION_MS_META] = duration_ms
    _record_last_index_duration(str(config.index_path), duration_ms)
    return result


def reembed_index(config: Config) -> dict:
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
        print(
            "  reembed-only: no populated index to re-embed; running a full "
            "build instead",
            file=sys.stderr,
        )
        return build_index(config)

    # Content-drift guard: reembed re-vectors the EXISTING chunks and never
    # re-reads sources. If the corpus changed since the last build, advancing
    # the freshness markers (config_hash + indexed_at) would stamp stale text
    # as current — a green refresh hiding wrong recall. A full build is the
    # right action then (it picks up the content AND the embedder swap), so
    # fall back to it rather than silently re-vectoring stale content.
    drift = _reembed_content_drift(config)
    if drift is not None:
        print(
            f"  reembed-only: {drift}; running a full refresh instead "
            f"(reembed-only does not re-read sources)",
            file=sys.stderr,
        )
        return build_index(config)

    # Residency gate — after the two full-build fallbacks (which re-gate as
    # FULL inside build_index) and before this path's own embedder load. A
    # reembed re-vectors every chunk, so it escalates like a heavy build.
    _residency_gate(config, residency.BuildClass.REEMBED)

    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)
    from daecore.retrieval.build.identity import (
        embedding_semantic_sha256_for_config,
        stage_embedder_bundle,
    )

    staged_bundle = stage_embedder_bundle(effective_embedder)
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
            gens.commit_generation(base_path, target)  # quick_check + atomic pointer flip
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


def _reembed_core(
    config: Config,
    db_path: str,
    effective_embedder: str,
    effective_dim: int,
    *,
    embedding_fingerprint: str | None = None,
) -> dict:
    """Re-vector body: read every chunk's content, re-embed in-process, and
    atomically swap ``vec_chunks`` + embedder meta. Caller (``reembed_index``)
    owns the snapshot/restore wrapper."""
    conn = storage.open_db(db_path)
    try:
        rows = conn.execute(
            'SELECT rowid AS rid, content FROM chunks ORDER BY rowid'
        ).fetchall()
        rowids = [r['rid'] for r in rows]
        texts = [r['content'] for r in rows]

        providers = _embedder_providers()
        if providers:
            print(f"  embedder providers: {providers}", file=sys.stderr)
        with _term_task('loading embedder', stream=sys.stderr) as _t:
            model = make_embedder(providers=providers, model_id=effective_embedder)
            _t.stop(detail=effective_embedder)
        vectors: list[bytes] = []
        with Progress('  re-embedding', len(texts)) as progress:
            # parallel=None → in-process, matching the full-build vector stage.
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
            storage.set_meta(conn, 'embedder_model', effective_embedder)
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


def _target_encryption_key_for_build(
    config: Config,
    *,
    serving_path: str | Path,
    explicit_key: bytes | None,
) -> bytes | None:
    """Choose the target key without turning refresh into a migration verb.

    A fresh encrypted-by-default installation has no index marker yet, so its
    first generation needs an explicit key. An existing plaintext index is a
    different state: only ``daecore store encrypt-index`` may cross that
    boundary because it first reconciles retired write artifacts and owns the
    daemon lifecycle lock. Existing encrypted indexes self-key from their
    irreversible marker, and explicit migration callers always win.
    """
    if explicit_key is not None:
        return explicit_key
    if Path(serving_path).exists():
        return None

    from daecore.security.sqlcipher_keystore import encryption_enabled

    if not encryption_enabled(config=config):
        return None
    from daecore.security.keys import bootstrap_master_key, derive_index_key

    master_key = bootstrap_master_key(config)
    if master_key is None:
        raise RuntimeError(
            'encrypted index build requested but no master key was resolved'
        )
    return derive_index_key(master_key)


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

    Called ahead of workspace resolution on purpose: the admission Stage-2
    embedder is the earliest session a build constructs, so the escalation check
    has to fire before the first `_resolve_workspace_config`, or a live build
    could load a model it was about to be told it has no room for. Under an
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
    providers = embedder_providers or _embedder_providers()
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
            version=1,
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
        from daecore.memory import MemoryStore

        snapshot = MemoryStore(config).read_identity_snapshot()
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


def _apply_inventory_delta(pcfg: Config, item, *, index_path: Path):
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

    normalized = str(item.normalized_path)
    if normalized.startswith('@absolute:'):
        abs_path = Path(normalized.removeprefix('@absolute:'))
    else:
        abs_path = Path(pcfg.repo_root) / normalized
    before = _file_sha256_for_delta(abs_path)
    result = delta_update_for_file(
        dataclasses.replace(pcfg, index_path=index_path),
        abs_path,
        bump_watermark=False,
    )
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
        return _apply_inventory_delta(pcfg, item, index_path=target)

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
    def _apply_delta(item, change_kind: str):
        pcfg = resolved_workspace_configs.get(item.workspace_id)
        if pcfg is None:
            raise ValueError(
                f'reconcile observed workspace {item.workspace_id!r}, which this '
                'publication did not resolve'
            )
        return _apply_inventory_delta(pcfg, item, index_path=served)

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
            for entry in registry.workspaces:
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
        return outcome


def build_global_index(
    config: Config,
    registry,
    *,
    workspace_config_overrides: dict[str, Config] | None = None,
    workspace_source_preimages: (
        dict[str, tuple[tuple[Path, str], ...]] | None
    ) = None,
    precommit_validator: Callable[[Path], None] | None = None,
    target_encryption_key: bytes | None = None,
) -> dict:
    """Build and publish one global generation under the lifecycle lease."""
    from daecore.storage import index_generations as gens

    with gens.generation_lease(config.index_path):
        return _build_global_index_leased(
            config,
            registry,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=workspace_source_preimages,
            precommit_validator=precommit_validator,
            target_encryption_key=target_encryption_key,
        )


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


def _build_global_index_leased(
    config: Config,
    registry,
    *,
    workspace_config_overrides: dict[str, Config] | None = None,
    workspace_source_preimages: (
        dict[str, tuple[tuple[Path, str], ...]] | None
    ) = None,
    precommit_validator: Callable[[Path], None] | None = None,
    target_encryption_key: bytes | None = None,
) -> dict:
    """Atomic global rebuild from the registry. Used by `daecore absorb` /
    `daecore refresh`.

    Builds a fresh GENERATION file side-by-side (warm-caching embeddings from
    the serving generation), refuses to install a 0-chunk result over a
    populated index, verifies the artifact with PRAGMA quick_check, then
    installs it with one atomic pointer flip (`storage.index_generations`).
    The serving index file is never renamed over or mutated, so a live daemon
    — a legitimate concurrent writer via its watcher and memory-outbox
    projections — can keep serving its open generation through the entire
    build; distinct generation filenames give each database its own WAL/SHM
    sidecars, which kills the swap-under-stale-sidecars corruption observed
    2026-07-07. A FULL rebuild reconstructs every registered workspace, so a
    previously-absorbed workspace can never be silently dropped.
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
    from daecore.storage import index_generations as gens

    src_path = Path(config.index_path)
    serving, _pointer_repair_required = _resolve_rebuild_source(src_path)
    target_encryption_key = _target_encryption_key_for_build(
        config,
        serving_path=serving,
        explicit_key=target_encryption_key,
    )
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))

    # Residency gate — BEFORE any workspace resolution so the admission Stage-2
    # embedder can never load ahead of a decision that would forbid it. COLD when
    # no populated index serves this root yet, else FULL; both escalate the same
    # way (decide() branches only DELTA out of escalation eligibility).
    build_class = (
        residency.BuildClass.COLD
        if not _existing_index_is_populated(str(serving))
        else residency.BuildClass.FULL
    )
    embedder_providers = _embedder_providers()
    residency_decision = _residency_gate(
        config,
        build_class,
        embedder_providers=embedder_providers,
    )
    classifier_providers = (
        query_path_providers()
        if residency_decision.mode
        is residency.ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER
        else None
    )
    embed_lease = _BuildEmbedderLease(
        model_id=config.embedder_model,
        providers=embedder_providers,
        seq_len=_embedder_seq_len(config.embedder_model),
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
            induction_artifacts_from_configs,
            resolved_config_sha256_from_configs,
            select_build_classifier,
            semantic_contract_for_build,
            source_revision_from_configs,
            stage_embedder_bundle,
        )
        from daecore.retrieval.build.metrics import BuildMetrics
        from daecore.retrieval.build.pipeline import (
            FACET_WINDOW_GROUPS,
            PreparedWorkspace,
            run_candidate_pipeline,
        )
        from daecore.retrieval.build.source import (
            auto_sources_enabled,
            run_incremental_induction,
        )

        build_metrics = BuildMetrics()
        admit_started = time.perf_counter()
        prepared: list[PreparedWorkspace] = []
        skipped: list[str] = []
        for entry in registry.workspaces:
            pcfg = (
                workspace_config_overrides.get(entry.workspace_id)
                if workspace_config_overrides is not None
                else None
            )
            if pcfg is None:
                pcfg = _resolve_workspace_config(
                    entry,
                    embedder_model=config.embedder_model,
                    embed_for_admission=True,
                    scope_label='all workspaces',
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
                include_auto=auto_sources_enabled(
                    pcfg,
                    allow_scanner_fallback=allow_empty,
                ),
            ))
        if skipped and not allow_empty:
            raise EmptyRebuildError(
                "registered workspace(s) could not be resolved completely; "
                "refusing to publish an index that would remove their content: "
                f"{skipped}. Restore the workspace roots or set "
                "DAECORE_ALLOW_EMPTY_REBUILD=1 to authorize destructive removal."
            )
        if skipped:
            print(
                f"  WARNING: {len(skipped)} registered workspace(s) skipped "
                f"(missing root or unbuildable config): {skipped}",
                file=sys.stderr,
            )

        # Induction changes parser semantics, so finish it before sealing the
        # candidate contract. The generated sidecars are then hashed into that
        # contract and any later edit forces quarantine instead of stale reuse.
        build_metrics.add_stage("admit", time.perf_counter() - admit_started)
        for item in prepared:
            with build_metrics.measure("parse"):
                run_incremental_induction(
                    item.config,
                    include_auto=item.include_auto,
                    max_groups=FACET_WINDOW_GROUPS,
                )
        admit_started = time.perf_counter()

        # Stage exact bundle bytes before sealing the contract without paying
        # inference-session construction. The pipeline constructs the model
        # lazily only when a corpus or memory vector is actually missing.
        embedder_bundle = (
            stage_embedder_bundle(config.embedder_model) if prepared else None
        )
        classifier = select_build_classifier(
            item.classifier for item in prepared
        )
        source_revision = source_revision_from_configs(
            (item.config for item in prepared),
            include_auto_by_workspace={
                str(item.entry.workspace_id): item.include_auto for item in prepared
            },
        )
        from daecore.storage.index_key import plain_sqlite_can_read

        encrypted_index = target_encryption_key is not None
        if serving.exists():
            encrypted_index = encrypted_index or not plain_sqlite_can_read(serving)

        def _current_semantic_contract():
            return semantic_contract_for_build(
                config,
                resolved_config_sha256=resolved_config_sha256_from_configs(
                    item.config for item in prepared
                ),
                classifier=classifier,
                encrypted_index=encrypted_index,
                embedder_bundle_path=embedder_bundle,
                parser_artifacts=induction_artifacts_from_configs(
                    item.config for item in prepared
                ),
            )

        contract = _current_semantic_contract()
        # The lease is built from `config.embedder_model` before the contract
        # exists; reusing its session across admission and the embed pass is only
        # correct if the sealed contract embeds with that same model. Assert it so
        # a future contract change can never silently embed through a mismatched
        # shared session.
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
            )
            result['skipped'] = skipped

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

            with build_metrics.measure("verify"):
                if workspace_source_preimages is not None:
                    for preimages in workspace_source_preimages.values():
                        _validate_source_preimages(preimages)
                drift_notes: list[str] = []
                for entry in registry.workspaces:
                    pcfg = resolved_workspace_configs.get(entry.workspace_id)
                    if pcfg is not None:
                        drift_notes += _publication_drift_notes(
                            pcfg,
                            inventory=(
                                pcfg.discovery.cascade
                                or not (Path(entry.root_path) / 'daecore.toml').exists()
                            ),
                        )
                _report_publication_drift(drift_notes)
                if precommit_validator is not None:
                    precommit_validator(target)
                if _current_semantic_contract().sha256 != contract.sha256:
                    raise BuildIdentityError(
                        "build semantic inputs changed after candidate admission; "
                        "retry the refresh against one stable artifact set"
                    )
            with build_metrics.measure("commit"):
                pointer = gens.commit_generation(
                    src_path,
                    target,
                )  # quick_check + atomic pointer flip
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
                print(
                    f"daecore: published build receipt cleanup deferred ({exc})",
                    file=sys.stderr,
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
            return build_global_index(config, registry)
        return build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=source_preimages,
        )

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
            return build_global_index(config, registry)
        return build_global_index(
            config, registry,
            workspace_config_overrides=workspace_config_overrides,
            workspace_source_preimages=source_preimages,
        )

    pcfg = workspace_config_override or _resolve_workspace_config(
        entry, embedder_model=effective_embedder, embed_for_admission=True,
    )
    if pcfg is None:
        return build_global_index(config, registry)
    discovered_names = _discovered_source_names(entry, pcfg)
    # Same opt-out the global core reads (~2582): lets an operator force a
    # populated→empty scoped wipe past the fail-closed empty-result guard below.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    # Watermark before the sources are read — see the global core.
    build_started_epoch = int(time.time())
    build_started_micro = time.time()
    with gens.generation_lease(src_path):
        try:
            _validate_source_preimages(expected_source_preimages)
            # ScannerUnavailableError propagates fail-closed, as in the full build.
            raw = _collect_chunks(pcfg)
            raw = _enrich_chunks_after_parse(pcfg, raw, full_corpus=True)
            for c in raw:
                c['workspace_id'] = workspace_id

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
                discovered_names=discovered_names, allow_empty=allow_empty,
                started_epoch=build_started_epoch,
                started_micro=build_started_micro,
            )
            _validate_source_preimages(expected_source_preimages)
            _report_publication_drift(_publication_drift_notes(
                pcfg,
                inventory=(
                    pcfg.discovery.cascade
                    or not (Path(entry.root_path) / 'daecore.toml').exists()
                ),
            ))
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
    if (
        entry is None
        or len(registry.workspaces) <= 1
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
        )

        expected_embedding_semantics = embedding_semantic_sha256_for_config(config)
    except Exception:  # noqa: BLE001 - uncertainty requires the safe full path
        return True
    return indexed_embedding_semantics != expected_embedding_semantics


def _build_workspace_rows_into(
    config: Config, target: Path, pcfg, raw: list[dict], *,
    workspace_id: str, entry, effective_embedder: str, effective_dim: int,
    discovered_names, allow_empty: bool,
    started_epoch: int | None = None, started_micro: float | None = None,
) -> dict:
    """The scoped delete+insert body, run against an uninstalled generation.

    ``started_*`` carry the caller's pre-source-read watermark; see the global
    core for why the stamp must predate the read rather than the commit.
    """
    conn = storage.open_db(str(target))
    try:
        storage.init_schema(conn, embed_dim=effective_dim)
        cache = _read_existing_embeddings(
            conn, embedder_model=effective_embedder, embed_dim=effective_dim,
        )
        facet_cache = _read_existing_facets(conn)
        ws_classifier = _load_ingest_classifier(pcfg)
        plan = _plan_facets(
            pcfg, raw, classifier=ws_classifier,
            facet_cache=facet_cache, workspace_id=workspace_id,
            discovered_source_names=discovered_names,
        )
        plans = [plan] if plan is not None else []

        chunk_ids = [
            storage.chunk_id(
                c['content'], c.get('source_path', ''), c.get('section_path'),
                workspace_id=workspace_id,
            )
            for c in raw
        ]
        seen: set[str] = set()
        ded_chunks: list[dict] = []
        ded_ids: list[str] = []
        for c, cid in zip(raw, chunk_ids, strict=True):
            if cid in seen:
                continue
            seen.add(cid)
            ded_chunks.append(c)
            ded_ids.append(cid)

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
        with Progress('  ingesting', ingest_total, stream=sys.stderr) as ingest:
            if ingest_total > 0:
                with _term_task('loading models', stream=sys.stderr) as _t:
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
                        ingest.update(done_embed_units)
                    pos += len(window)
                perf_embed_s = time.perf_counter() - t_embed

            t_classify = time.perf_counter()
            _run_classify(
                ws_classifier, plans, progress=ingest,
                progress_base=embed_progress_total,
                progress_span=classify_progress_total, governor=gov,
            )
            perf_classify_s = time.perf_counter() - t_classify
            for p in plans:
                _stamp_chunks_from_plan(p)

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
                # raise BEFORE any delete — the graph-ref population later in this
                # same tx is then simply never reached.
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
                    cur.execute(
                        'DELETE FROM chunk_references WHERE src_chunk_id = ?', (r['id'],),
                    )
                    cur.execute('DELETE FROM chunks WHERE id = ?', (r['id'],))

                for c, cid in zip(ded_chunks, ded_ids, strict=True):
                    emb = cache.get(cid) or new_emb[cid]
                    storage.insert_chunk(
                        conn, chunk=c, embedding=emb, now_epoch=now_epoch,
                    )
                storage.set_meta(conn, 'embedder_model', effective_embedder)
                storage.set_meta(conn, 'embedder_dim', str(effective_dim))
                storage.set_meta(
                    conn, 'embedder_max_seq',
                    str(_effective_embedder_max_seq(effective_embedder)),
                )
                storage.set_meta(conn, 'indexed_at', str(now_epoch))
                storage.set_meta(conn, 'indexed_at_micro', repr(watermark_micro))
                storage.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
                storage.set_meta(conn, 'config_hash', config.registry_signature or '')
                _record_ingest_perf(
                    conn, _ingest_perf_sig(effective_embedder, ws_classifier),
                    embed_ms=(perf_embed_s * 1000 / len(needs)) if needs else None,
                    embed_n=len(needs),
                    classify_ms=(
                        (perf_classify_s * 1000 / clf_total) if clf_total else None
                    ),
                    classify_n=clf_total,
                )
                try:
                    # Source manifest: written for a toml-LESS workspace (so the
                    # daemon/watcher reconstruct its convention-resolved sources
                    # without re-walking) AND for a toml-PRESENT workspace whose
                    # discovery cascade is ON. The watcher resolves a
                    # cascade workspace with embed_for_admission=False, which
                    # fails OPEN and admits a SUPERSET of the build's source set;
                    # pinning the build-time set here lets the watcher use it
                    # instead of re-resolving that oscillating superset.
                    _toml_present = (Path(entry.root_path) / 'daecore.toml').exists()
                    if not _toml_present or pcfg.discovery.cascade:
                        storage.set_meta(
                            conn, _ws_source_manifest_key(workspace_id),
                            json.dumps(_sources_to_manifest_data(pcfg.sources)),
                        )
                except Exception:  # noqa: BLE001 — manifest is an optimization
                    pass
                if pcfg.discovery.cascade or not (Path(entry.root_path) / 'daecore.toml').exists():
                    inventory = _frozen_discovery_inventory(pcfg)
                    storage.set_meta(
                        conn,
                        _ws_discovery_inventory_key(workspace_id),
                        json.dumps(inventory, sort_keys=True, separators=(',', ':')),
                    )

                # Graph refs populated INSIDE the corpus tx so the refresh is
                # atomic with the replacement: a ref-extraction failure after a
                # separate corpus commit would leave new chunks committed but
                # old refs deleted with no replacement (and the generation would
                # still flip, installing that half-state).
                # `_populate_references_locked` does NOT manage its own tx; if
                # it raises, the except below rolls the whole
                # delete/insert/refs unit back and the generation is discarded.
                n_refs = 0
                if pcfg.graph.enabled:
                    # Refs never cross a workspace boundary (full core invariant),
                    # so re-populating just this workspace's refs is complete.
                    n_refs = _populate_references_locked(
                        conn, ded_chunks, ded_ids, pcfg,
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
            'references': n_refs,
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
        print(
            f"  WARNING: could not record last index duration: {exc}",
            file=sys.stderr,
        )


def _existing_index_is_populated(db_path: str) -> bool:
    """RO probe: does an existing index file have ≥1 chunk row?

    Independent of snapshot success — the empty-rebuild guard MUST refuse
    to wipe a populated index even if `_maybe_snapshot_existing_index`
    returned None due to a snapshot copy failure (disk full, EBUSY).
    Treats corrupt/unreadable as "not populated" to avoid wedging a
    legitimate rebuild on a broken file.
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
        ro_conn = storage.open_db_readonly(db_path)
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
