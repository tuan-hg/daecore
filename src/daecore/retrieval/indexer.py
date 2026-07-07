"""Daecore indexer — build/refresh the SQLite + sqlite-vec index from a Config.

Reads `[[sources]]` from daecore.toml, dispatches each to its declared parser,
embeds via fastembed (or a LoRA bundle), writes to SQLite via storage.py.
Content-hash caching: chunks whose id (sha256(content + path + section))
already produced an embedding under the current model are reused verbatim.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from daecore import envconf, storage
from daecore.config import Config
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
from daecore.retrieval.recall_policy import (
    FACET_SOURCE_CONTENT_TYPE as _FACET_SOURCE_CONTENT_TYPE,
)
from daecore.retrieval.recall_policy import (
    TRAP_BASE_SHAPES as _TRAP_BASE_SHAPES,
)
from daecore.term import Progress
from daecore.term import task as _term_task

# Reverses `parsers.builtin._build_section_chunks`'s `(part N/M)` split so the
# facet classifier can operate on a whole logical section instead of a fragment.
_PART_SUFFIX_RE = re.compile(r'\s*\(part \d+/\d+\)\s*$')
_BARE_PART_RE = re.compile(r'^part \d+/\d+$')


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
    p = Path(config.index_path)
    if not p.exists():
        return False
    # Wrap the connection lifecycle in try/finally so an exception
    # between `open_db` and the `close` call doesn't leak the SQLite
    # handle. On Windows a leaked handle blocks the next index rebuild
    # because the file stays locked.
    conn = None
    try:
        conn = storage.open_db(str(config.index_path))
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


def _resolve_dml_embed_cap(seq_len: int | None = None) -> int:
    """The effective DirectML embed-batch cap from `DAECORE_DML_EMBED_BATCH`:
    0 (default) -> auto (VRAM tier, scaled for `seq_len`); >0 -> that explicit cap
    (absolute — a power user's pin is not seq-scaled); <0 -> 0 meaning 'disabled,
    no cap'. The VRAM probe (memoized, shells out) is reached ONLY in auto mode,
    so an explicit or disabled setting pays nothing."""
    raw = int(envconf.get('DAECORE_DML_EMBED_BATCH'))
    if raw > 0:
        return raw
    if raw < 0:
        return 0
    from daecore.inference.accelerator import detect_gpu_vram_gb
    return _auto_dml_embed_cap(detect_gpu_vram_gb(), seq_len=seq_len)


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
    embedding_cache: dict[str, list[float]] | None = None,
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
        return _maybe_cap_dml_batch(result, providers, model_id=effective)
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
    # treatment resident_session_options gives our own sessions — the cap
    # bounds the worst-case spin burn instead (see providers module).
    from daecore.inference.providers import resident_intra_op_threads
    result = TextEmbedding(
        effective, providers=providers,
        threads=resident_intra_op_threads(), **kwargs,
    )
    _emit_embed_init('factory_call', (time.perf_counter() - t) * 1000)
    _emit_embed_init('total', (time.perf_counter() - t_total) * 1000)
    return _maybe_cap_dml_batch(result, providers, model_id=effective)


def _collect_chunks(config: Config) -> list[dict]:
    """Walk every [[sources]] entry and return the flat chunk list.

    Chunks from auto-parser sources are scanned for injection patterns.
    Flagged chunks are routed to quarantine and excluded from the index.
    Non-auto sources are passed through unchanged.
    """
    raw: list[dict] = []
    for source in config.sources:
        chunks = collect_for_source(source, config.repo_root)
        if getattr(source, 'parser', None) == 'auto':
            chunks = _scan_and_filter_auto_chunks(chunks)
        raw.extend(chunks)
    return raw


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

    Shared by full-rebuild (`build_index`, `build_index_into`) and the
    delta path (`delta_update_for_file`). Without this seam, the three
    paths diverged: the delta path silently skipped classifier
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
        head = _source_path_to_abs(config, source_path).read_text(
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


def _load_ingest_classifier(config: Config):
    """The comprehension classifier for this ingest pass, or None.

    Sources are `embedding_eligible` by default, so this normally defers to the
    serving module's `available()` check: a workspace with no model bundle pays
    only the cheap directory probe and gets None (deterministic/NULL stamping).
    Returns None early only when every source has opted out.
    """
    if not any(getattr(s, 'embedding_eligible', False) for s in config.sources):
        return None
    from daecore.inference import comprehension_classifier as cc
    return cc.load_default()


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
    # (classifier_version + tau_version): a model or threshold upgrade leaves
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
            _bar.append(Progress('  ingesting (classify)', total))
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
    p = Path(config.index_path)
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

    Memory projections carry their own non-file scope and must not look like a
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
    # before insert (see the dedup block in `_build_global_index_core`). A parser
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

    db_path = str(config.index_path)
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
        new_embeddings: dict[str, list[float]] = {}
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
            # parallelism (see _build_global_index_core for the full why).
            # strict: ids and embeddings derive from the same to_insert list; a
            # short embed batch must raise, not mispair vectors against ids.
            for cid, emb in zip(
                insert_ids,
                model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None),
                strict=True,
            ):
                new_embeddings[cid] = emb.tolist()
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
    db_path = str(config.index_path)
    if not Path(db_path).exists():
        # Index vanished between the deltas and the bump — do not recreate an
        # empty file just to stamp a watermark; the caller already handles a
        # disappeared index by falling back to a full rebuild.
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
) -> dict[str, list[float]]:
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
    import numpy as np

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
        cache[r['id']] = np.frombuffer(blob, dtype=np.float32).tolist()
    return cache


def _read_existing_facets(conn) -> dict[str, object]:
    """Read ``{chunk_id: FacetStamps}`` of classifier-derived stamps from the
    existing index, for warm-rebuild reuse (see `_classify_and_stamp_facets`).

    Only classifier-derived rows are cached (``classifier_version`` NOT NULL);
    deterministic stamps (override / frontmatter / source-name) are cheap to
    recompute and carry no classifier_version. Reuse is gated downstream on the
    cached (classifier_version, tau_version) matching the live classifier, so a
    model or threshold upgrade invalidates every entry. Fail-soft: any read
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
) -> dict[str, list[float]]:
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
    import numpy as np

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
    out: dict[str, list[float]] = {}
    for r in rows:
        blob = r['embedding']
        if blob is None:
            continue
        out[r['content']] = np.frombuffer(blob, dtype=np.float32).tolist()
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
    raw: list[dict] = []
    for source in config.sources:
        if getattr(source, 'parser', None) == 'auto':
            continue
        raw.extend(collect_for_source(source, config.repo_root))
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
    for source in cfg.sources:
        try:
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

    Atomicity: same contract as ``build_index``. Snapshots the existing index
    to ``<db>.bak``; on any failure the snapshot is restored. The vector swap +
    embedder-meta update run in ONE transaction (vec0 DDL is transactional), so
    a mid-swap error rolls back to the prior vectors with no empty-vec window.

    Caveat (shared with a plain CLI ``refresh``):
    - A live daemon caches its searcher + embedder for the process lifetime and
      does NOT reload after this out-of-process swap; it serves the OLD
      embedder's vectors until it reconnects/restarts (the CLI prints this
      reminder). The operator deploy path stops the daemon before refresh, so
      it is unaffected.
    """
    started = time.perf_counter()
    db_path = str(config.index_path)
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

    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)
    backup_path = _maybe_snapshot_existing_index(db_path)
    try:
        result = _reembed_core(config, db_path, effective_embedder, effective_dim)
    except Exception:
        if backup_path is not None:
            _restore_index_snapshot(db_path, backup_path)
        raise

    duration_ms = (time.perf_counter() - started) * 1000
    result[LAST_INDEX_DURATION_MS_META] = duration_ms
    _record_last_index_duration(db_path, duration_ms)
    if backup_path is not None:
        try:
            backup_path.unlink()
        except OSError:
            pass
    return result


def _reembed_core(
    config: Config, db_path: str, effective_embedder: str, effective_dim: int,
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
        vectors: list[list[float]] = []
        with Progress('  re-embedding', len(texts)) as progress:
            # parallel=None → in-process (see _build_global_index_core).
            for k, emb in enumerate(
                model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None)
            ):
                vectors.append(emb.tolist())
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
            storage.set_meta(conn, 'indexed_at', str(now_epoch))
            storage.set_meta(conn, 'indexed_at_micro', repr(time.time()))
            storage.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
            # Match the full-build hash authority: a global index keys staleness
            # off registry_signature (see _build_global_index_core), a single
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


def _autodetect_workspace_config(
    root: Path, *, embedder_model: str | None = None, embed_for_admission: bool = False,
    scope_label: str | None = None,
):
    """Build a Config for a workspace root with no `daecore.toml` via the
    corpus-admission cascade (convention discovery).

    Runs `admission.classify_workspace` -- Stage-1 path/dump-sniff plus the
    Stage-2 one-class knowledge centroid -- over the walker-discovered files,
    then synthesizes a `[[sources]]` set directly from the admitted file set
    (one source per admitted directory+extension, `exclude_globs` pinning the
    resolved set to exactly the admit set). This REPLACES the old
    `run_auto_init` -> `emit_toml` -> `tomllib.loads` roundtrip: admission is a
    knowledge-vs-junk gate, not parser-shape inference, and it emits no
    `daecore.toml` (pure convention discovery; the registry records the
    workspace).

    `embed_for_admission` gates the Stage-2 centroid (the model cost). It is
    True ONLY on the index BUILD path, where knowledge-vs-junk filtering is the
    job. The recall-tool surface and the watcher's routing map resolve sources
    without embedding, leaving this False: Stage-2 fail-opens (admits every
    unsure file, loads no model). The registry-signature fold never calls this
    function for toml-less workspaces at all -- it uses a cheap sentinel
    instead (see `_resolve_workspace_config`). A no-embed
    pass over-admits slightly vs the build, but the index built WITH the embed is
    authoritative, so an over-listed source merely yields an empty recall tool or
    a no-op delta. When the embedder can't be loaded (or isn't requested),
    admission fails OPEN -- a doc is never dropped because the model was absent.

    When requested, the Stage-2 embedder is loaded lazily and ONLY when Stage-1
    leaves UNSURE files -- a workspace whose docs all sit under canonical
    knowledge roots admits at Stage-1 with no model cost even on the build path.

    Returns None only on an unexpected failure (the workspace then contributes
    no chunks rather than aborting the whole global build). A workspace that
    legitimately admits zero docs returns a Config with an empty source list.
    """
    from daecore import admission as _admission
    from daecore.config import loader as _loader

    # `_embed_fn` loads the embedder lazily INSIDE the call -- `classify_workspace`
    # invokes it only when Stage-1 leaves UNSURE files, so a workspace whose docs
    # all sit under canonical knowledge roots pays no model cost. A load failure
    # propagates and admission's fail-open (no-embedder branch) keeps every
    # unsure file rather than dropping it.
    #
    # The embedder is memoized across calls: `stage2_admit_unsure` invokes
    # `embed_fn` twice in one pass (centroid build, then the unsure samples), and
    # `make_embedder` is NOT cached -- it builds a fresh model every call (the
    # `factory_call` step, observed >1000s on Win11 cold disk). The whole point of
    # the lazy-load-only-on-UNSURE seam is to BOUND model-load cost to workspaces
    # that need Stage-2; loading the model twice per such workspace would double
    # exactly the cost this seam exists to contain. One instance per workspace.
    _model_holder: list = []

    def _embed_fn(texts: list[str]):
        if not _model_holder:
            _model_holder.append(make_embedder(
                providers=_embedder_providers(),
                model_id=embedder_model or storage.EMBED_MODEL,
            ))
        model = _model_holder[0]
        return list(model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None))

    try:
        if embed_for_admission:
            # Build path: the Stage-2 centroid gate may cold-load the embedder
            # (slow, GPU). Surface it so the per-workspace pass reads as work, not
            # a blank GPU hang. The non-build callers pass embed_for_admission
            # False, load no model, and stay silent (no spinner on the daemon
            # fold / recall / watcher paths). classify_workspace itself writes
            # nothing to stderr, so the spinner's carriage returns never fight it.
            # `scope_label` lets the --all/global build label this "all
            # workspaces" instead of each workspace's own dir name; the
            # single-workspace build leaves it None and names the workspace.
            with _term_task(
                f'detecting relevant files ({scope_label or root.name})',
                stream=sys.stderr,
            ):
                # `roots`/`overrides` stay unpassed (admission default `()`):
                # this is the TOML-LESS convention-discovery path -- there is
                # no `daecore.toml` for this workspace, so no `[[roots]]` /
                # `[[overrides]]` were ever declared to thread through here.
                # Authority legitimately stays 'unknown' for a toml-less
                # workspace; that is a real absence of signal, not a lane gap.
                # `embedder_fingerprint` mirrors the model_id `_embed_fn`
                # actually loads below, activating Stage-2's persistent
                # prototype-vector cache instead of the ephemeral fallback.
                report = _admission.classify_workspace(
                    root, embed_fn=_embed_fn,
                    embedder_fingerprint=embedder_model or storage.EMBED_MODEL,
                )
        else:
            report = _admission.classify_workspace(
                root, embed_fn=None,
                embedder_fingerprint=embedder_model or storage.EMBED_MODEL,
            )
        data = _admission.build_config_data(report)
        return _loader._build_config(data, None, root)
    except Exception as e:  # noqa: BLE001 — one bad workspace must not kill the build
        print(
            f"  daecore: autodetect failed for {root} ({e}); skipping workspace",
            file=sys.stderr,
        )
        return None


def _ws_source_manifest_key(workspace_id: str) -> str:
    """`daecore_meta` key holding a toml-less workspace's synthesized source set.

    Persisted at build time so the daemon-boot recall/watcher paths reconstruct
    the exact (embed-gated) source set without re-running the convention walk.
    """
    return f"workspace_source_manifest:{workspace_id}"


def _sources_to_manifest_data(sources) -> dict:
    """Serialize a resolved source tuple to a `_build_config`-ready `data` dict.

    Emits exactly the fields `loader._parse_source` reads, so a round-trip through
    `_build_config` reproduces the same SourceConfig set. `parser` is omitted (it
    is internal/always `auto`; emitting it would trip the parser-pin warning).
    """
    from daecore.config.schema import CONFIG_SCHEMA_VERSION
    out: list[dict] = []
    for s in sources:
        d: dict = {
            'name': s.name,
            'recursive': bool(s.recursive),
            'reconstitute': bool(s.reconstitute),
            'embedding_eligible': bool(s.embedding_eligible),
        }
        if s.path is not None:
            d['path'] = s.path
        if s.path_glob is not None:
            d['path_glob'] = s.path_glob
        if s.glob is not None:
            d['glob'] = s.glob
        if s.exclude_globs:
            d['exclude_globs'] = list(s.exclude_globs)
        if s.parser_options:
            d['parser_options'] = dict(s.parser_options)
        if s.purpose:
            d['purpose'] = s.purpose
        if s.examples:
            d['examples'] = list(s.examples)
        out.append(d)
    return {'schema_version': CONFIG_SCHEMA_VERSION, 'sources': out}


def _workspace_config_from_manifest(workspace_id: str, root: Path, index_path):
    """Reconstruct a toml-less workspace's RAW autodetect Config from the source
    manifest persisted at build (`set_meta`), skipping the convention os.walk.

    Returns None to fall back to autodetect on ANY miss -- no manifest yet
    (registered but never built, or a pre-upgrade index), an absent/unreadable
    index, an empty source set, or a deserialize error. The fallback is the
    load-bearing contract: a manifest miss must never break recall registration.
    """
    try:
        if not Path(index_path).exists():
            return None
        from daecore.config import loader as _loader
        conn = storage.open_db(str(index_path))
        try:
            raw = storage.get_meta(conn, _ws_source_manifest_key(workspace_id))
        finally:
            conn.close()
        if not raw:
            return None
        data = json.loads(raw)
        if not data.get('sources'):
            return None
        return _loader._build_config(data, None, Path(root))
    except Exception:  # noqa: BLE001 — manifest is an optimization; any failure falls back
        return None


def _declared_lane_suppressed_by_ignore(cfg: Config) -> Config:
    """`.daecoreignore` WINS over a declared `[[sources]]` entry (LOCKED).

    A declared source's "sovereign" status scopes only to bypassing the
    admission CASCADE (stages 1-3), not to `.daecoreignore` -- that specific
    interaction is not addressed elsewhere for a declared source. Ignore-first
    is the plain reading: `.daecoreignore` is the operator's emergency-brake
    / post-hoc correction primitive (operator-reviewable), and if it
    couldn't override a declared source, an operator who accidentally globs a
    huge dir into `[[sources]]` would have NO correction path short of
    editing the toml itself.

    THE SINGLE TESTED PRECEDENCE POINT: the `if _admission._is_ignored(...)`
    branch below is the only place this decision is made. To flip the
    precedence (declared wins over `.daecoreignore`), make this function a
    no-op (`return cfg` unconditionally) -- nothing else in the two-lane
    plumbing encodes this choice.

    A declared source's OWN `daecore.toml` never consults `.daecoreignore`
    today (only the toml-less/convention path does, via
    `admission.stage1_classify`) -- this function is what extends the
    ignore-file's reach to a declared source, by adding the suppressed paths
    to THAT source's own `exclude_globs` (so the rest of the source's glob
    keeps resolving normally). Every suppression prints a warning -- a
    *silent* exclude is never acceptable; a conflict between an operator's declared
    intent and their own `.daecoreignore` is exactly the kind of thing they
    must see, not lose track of.
    """
    import dataclasses
    import glob as _glob

    from daecore import admission as _admission

    root = cfg.repo_root
    rules = _admission.load_ignore_rules(root)
    if not rules:
        return cfg

    new_sources = []
    changed = False
    for source in cfg.sources:
        try:
            files = list(expand_paths(
                source.path, source.path_glob, source.glob, source.recursive,
                cfg.repo_root, exclude_globs=source.exclude_globs,
            ))
        except Exception:  # noqa: BLE001 -- resolution failures surface at
            # real chunk-collection time; this bookkeeping pass must not
            # crash the whole config resolve over an already-broken source.
            new_sources.append(source)
            continue

        suppressed_rel: list[str] = []
        for f in files:
            if not f.is_file():
                continue
            try:
                rel = f.resolve().relative_to(root).as_posix()
            except ValueError:
                continue
            # THE precedence check (see docstring): ignore wins.
            if _admission._is_ignored(rel, rules):
                suppressed_rel.append(rel)

        if suppressed_rel:
            changed = True
            for rel in suppressed_rel:
                print(
                    f"  daecore: .daecoreignore suppresses {rel!r} from "
                    f"declared source {source.name!r} (conflict: declared in "
                    "[[sources]] but matched by .daecoreignore -- ignore "
                    "wins)",
                    file=sys.stderr,
                )
            source = dataclasses.replace(
                source,
                exclude_globs=tuple(source.exclude_globs)
                + tuple(_glob.escape(rel) for rel in suppressed_rel),
            )
        new_sources.append(source)

    if not changed:
        return cfg
    return dataclasses.replace(cfg, sources=tuple(new_sources))


def _discovery_lane_report(
    root: Path, *, embedder_model: str, embed_for_admission: bool,
    scope_label: str | None,
    roots: Sequence = (),
    overrides: Sequence = (),
):
    """Run the admission cascade over `root` for the two-lane HYBRID lane.

    Returns an `admission.AdmissionReport`, or None on any failure -- a
    discovery-lane error must never take down the declared (sovereign) lane;
    the caller (`_merge_discovery_lane`) falls back to declared-only sources.

    Mirrors `_autodetect_workspace_config`'s lazy, memoized Stage-2 embed_fn
    (embed only on the real index-BUILD path; hot-path callers -- recall
    tool, watcher -- fail-open with no model load, same contract). Kept as
    its OWN small closure rather than shared with `_autodetect_workspace_config`
    so the toml-less convention path stays byte-for-byte unchanged: this
    hybrid lane is new, additive behavior gated behind `[discovery]
    cascade = true`, not a refactor of already-tested code.

    `roots` / `overrides`: the caller (`_merge_discovery_lane`) passes the
    SAME workspace's already-loaded `cfg.roots` / `cfg.overrides` -- the
    discovery lane sweeps the REMAINDER of that same repo, so a file it newly
    admits is stamped authority under the SAME declared `[[roots]]` /
    `[[overrides]]` zones the declared lane uses, instead of 'unknown'.
    `embedder_model` doubles as the Stage-2 prototype-cache fingerprint (see
    `admission.classify_workspace`), activating the persistent home cache
    instead of the ephemeral per-pass one.
    """
    from daecore import admission as _admission

    _model_holder: list = []

    def _embed_fn(texts: list[str]):
        if not _model_holder:
            _model_holder.append(make_embedder(
                providers=_embedder_providers(),
                model_id=embedder_model or storage.EMBED_MODEL,
            ))
        model = _model_holder[0]
        return list(model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None))

    fingerprint = embedder_model or storage.EMBED_MODEL
    try:
        if embed_for_admission:
            with _term_task(
                f'discovery lane: sweeping repo remainder ({scope_label or root.name})',
                stream=sys.stderr,
            ):
                return _admission.classify_workspace(
                    root, embed_fn=_embed_fn, roots=roots, overrides=overrides,
                    embedder_fingerprint=fingerprint,
                )
        return _admission.classify_workspace(
            root, embed_fn=None, roots=roots, overrides=overrides,
            embedder_fingerprint=fingerprint,
        )
    except Exception as e:  # noqa: BLE001 -- discovery lane is additive; a
        # bug or a walk failure here must never break the declared lane.
        print(
            f"  daecore: discovery lane failed for {root} ({e}); "
            "serving declared [[sources]] only",
            file=sys.stderr,
        )
        return None


def _merge_discovery_lane(
    cfg: Config, *, embedder_model: str, embed_for_admission: bool,
    scope_label: str | None, skip_discovery_lane: bool,
) -> Config:
    """Two-lane hybrid discovery.

    `cfg` is the declared (sovereign) Config just loaded from a present
    `daecore.toml`. When `cfg.discovery.cascade` is True, this ALSO sweeps
    the remainder of the repo (every path the declared `[[sources]]` don't
    already resolve to, minus `.daecoreignore`) through the SAME admission
    cascade a toml-less workspace uses (`admission.classify_workspace`), and
    merges any newly-admitted files into `cfg.sources` as additional
    synthetic sources. Declared sources are never touched in identity:
    discovery only ADDS paths the declared sources don't already cover.

    `skip_discovery_lane` is a SEPARATE kill switch from `cfg.discovery.
    cascade` -- it exists for ONE caller: `config.loader._compute_registry_
    signature`'s per-workspace fold, which runs on the `load_config` hot path
    (every CLI call, daemon startup) and, pre-existing, already special-cases
    a toml-LESS workspace with a cheap sentinel to avoid an expensive
    autodetect walk there (see that function's docstring). A toml-PRESENT
    workspace with `cascade = true` has the exact same cost problem (a full
    repo walk + Stage-1 sniff per workspace, per call) if this merge ran
    inside that fold, so the fold passes `skip_discovery_lane=True` and gets
    declared-only sources for its signature contribution -- the SAME
    per-doc-freshness deferral to the watcher / an explicit refresh the
    toml-less sentinel already relies on (KNOWN GAP, not a bug: a file the
    discovery lane would newly admit does not, by itself, invalidate the
    registry signature).

    `.daecoreignore` precedence (LOCKED): checked FIRST for BOTH
    lanes. The discovery lane already applies it internally (Stage-1,
    `admission.stage1_classify`). The declared lane normally never consults
    `.daecoreignore` at all; `_declared_lane_suppressed_by_ignore` (the
    single tested precedence point) applies it here.

    Passes this workspace's own `cfg.roots` / `cfg.overrides` through to the
    discovery lane so a remainder file it newly admits is authority-stamped
    under the same declared `[[roots]]` / `[[overrides]]` zones as the
    declared lane (previously always 'unknown' -- `classify_workspace` had
    no way to receive them here).

    Fails open to `cfg` unchanged on any internal error -- this whole lane is
    additive, layered onto an already-successfully-loaded declared config,
    and must never regress currently-working declared-only behavior.
    """
    if skip_discovery_lane or not cfg.discovery.cascade:
        return cfg

    import dataclasses

    from daecore import admission as _admission
    from daecore.config import loader as _loader

    try:
        cfg = _declared_lane_suppressed_by_ignore(cfg)

        report = _discovery_lane_report(
            cfg.repo_root, embedder_model=embedder_model,
            embed_for_admission=embed_for_admission, scope_label=scope_label,
            roots=cfg.roots, overrides=cfg.overrides,
        )
        if report is None or not report.admitted:
            return cfg

        declared_paths = set(_collect_source_files(cfg))

        # Declared wins identity: re-bucket any discovery-admitted file the
        # declared lane already resolves to as 'rejected' (reason: already
        # covered) BEFORE handing the report to the existing (read-only)
        # `build_config_data` -- re-bucketing (rather than a bare drop from
        # `.admitted`) makes ITS OWN exclude_globs computation correctly pin
        # a sibling discovery-admitted file's glob away from the
        # declared-covered one when they share a (dir, ext) group.
        remainder_admitted = []
        already_declared = []
        for v in report.admitted:
            abs_path = (cfg.repo_root / v.rel_path).resolve()
            if abs_path in declared_paths:
                already_declared.append(dataclasses.replace(
                    v, verdict='reject',
                    reason=f'{v.reason} (already covered by declared [[sources]])',
                ))
            else:
                remainder_admitted.append(v)

        if not remainder_admitted:
            return cfg

        filtered_report = dataclasses.replace(
            report,
            admitted=tuple(remainder_admitted),
            rejected=report.rejected + tuple(already_declared),
        )
        data = _admission.build_config_data(filtered_report)
        discovery_cfg = _loader._build_config(data, None, cfg.repo_root)

        # Cross-lane source-name collision guard: `build_config_data` only
        # de-dups names WITHIN the discovery set it just built, and
        # `_build_config` only validates uniqueness within that SAME call --
        # neither knows about the declared lane's names. A declared source
        # named "docs" (path="docs", glob="*.md") plus a discovery-admitted
        # `docs/notes.txt` (a different ext, so NOT declared-covered)
        # independently synthesizes ANOTHER source also named "docs"
        # (`_source_name_for_dir` returns the bare dir name) -- two
        # `[[sources]]` entries named "docs" collide on the minted
        # `recall_docs` MCP tool. Re-run the SAME collision-break convention
        # `build_config_data` uses internally (`_cap_source_name` with a
        # numeric salt), seeded with the declared names, so a discovery
        # source that collides gets suffixed instead of silently shadowing
        # (or being shadowed by) a declared one.
        used_names = {s.name for s in cfg.sources}
        deduped_sources = []
        for src in discovery_cfg.sources:
            name = src.name
            if name in used_names:
                base, n = name, 2
                while name in used_names:
                    name = _admission._cap_source_name(f'{base}_{n}', salt=str(n))
                    n += 1
                src = dataclasses.replace(src, name=name)
            used_names.add(name)
            deduped_sources.append(src)

        return dataclasses.replace(cfg, sources=cfg.sources + tuple(deduped_sources))
    except Exception as e:  # noqa: BLE001 -- this whole lane is additive; any
        # bug here must fail open to the declared (sovereign) config, never
        # take it down.
        print(
            f"  daecore: discovery-lane merge errored for {cfg.repo_root} "
            f"({e}); serving declared [[sources]] only",
            file=sys.stderr,
        )
        return cfg


def _discovered_source_names(entry, pcfg: Config) -> frozenset[str]:
    """Names in `pcfg.sources` the two-lane discovery cascade added for this
    workspace, as opposed to an operator-declared `[[sources]]` entry.

    Re-parses `entry`'s `daecore.toml` (a cheap, side-effect-free TOML read --
    no filesystem walk, no embedding; `daecore.config.load_config` does
    nothing beyond parsing + dataclass construction) rather than threading an
    out-parameter through `_resolve_workspace_config`: that function's plain
    single-`Config` return is relied on by test doubles that stub it with a
    narrower signature (e.g. `tests/indexing/test_scoped_absorb.py`'s
    `_fake_resolve`), so widening its parameter list is a wider, less-reviewable
    blast radius than this redundant, additive re-read. `_merge_discovery_lane`
    never renames or drops a declared source's identity ("Declared sources are
    never touched in identity"), and any name collision is already broken on
    the discovery side (`_cap_source_name` salt loop), so a plain set
    difference against the freshly re-parsed declared names recovers exactly
    the names `_merge_discovery_lane` would have added -- byte-identical to
    resolving it from inside `_resolve_workspace_config` itself.

    Returns an empty set for a toml-less workspace (no `[[sources]]` were ever
    declared there, so "discovered vs declared" is not the two-lane-cascade
    distinction this exists for -- see `_stamp_chunks_from_plan`) and on any
    re-parse failure (mirrors `_resolve_workspace_config`'s own bad-toml
    fallback to the toml-less/autodetect path, where nothing is "declared"
    either).
    """
    toml_path = Path(entry.root_path) / 'daecore.toml'
    if not toml_path.exists():
        return frozenset()
    try:
        from daecore.config import load_config as _load_config
        declared_cfg = _load_config(toml_path, repo_root=Path(entry.root_path))
    except Exception:  # noqa: BLE001 -- mirrors _resolve_workspace_config's own
        # bad-toml fallback (autodetect): nothing is "declared" in that case.
        return frozenset()
    declared_names = {s.name for s in declared_cfg.sources}
    return frozenset(s.name for s in pcfg.sources if s.name not in declared_names)


def _resolve_workspace_config(
    entry, *, embedder_model: str, embed_for_admission: bool = False,
    manifest_index_path=None, scope_label: str | None = None,
    skip_discovery_lane: bool = False,
):
    """Resolve one registered workspace's indexing Config.

    Loads the repo's `daecore.toml` when present (merging in a second
    discovery-lane sweep per `cfg.discovery.cascade` -- see
    `_merge_discovery_lane`), else autodetects sources. Stamps `workspace_id`,
    pins `repo_root` to the registered root, and aligns `embedder_model` with
    the global model so cached embeddings + the shared index agree. Returns
    None when the root is gone or no config could build.

    `embed_for_admission` forwards to the autodetect path: default False (no
    Stage-2 model cost -- the signature-fold, recall-tool, and watcher callers);
    the index build passes True for the real knowledge-vs-junk centroid gate.

    `manifest_index_path`, when set, lets a workspace reconstruct its source set
    from the manifest persisted at the last build -- the daemon-boot recall/watcher
    callers pass the live index here. A toml-LESS workspace skips the os.walk
    autodetect; a toml-PRESENT CASCADE workspace skips the fail-open discovery
    re-resolution and reuses the build-pinned declared+discovered set, keeping
    only the toml's Config-level fields. The build path leaves it None (it is the
    manifest's WRITER, and re-reading a stale/absent manifest would defeat the
    embed-gated resolve). A manifest miss falls back (autodetect / live merge), so
    this is purely an optimization.

    `scope_label` overrides the autodetect spinner's name: the --all/global build
    passes "all workspaces" so it reads as one scope; the single-workspace build
    leaves it None and the spinner names the workspace dir.

    `skip_discovery_lane`, when True, disables the two-lane hybrid discovery
    merge (`_merge_discovery_lane`) for a toml-PRESENT workspace regardless of
    `cfg.discovery.cascade` -- ONLY `config.loader._compute_registry_signature`'s
    per-workspace fold passes this (True), for the same cost reason that fold
    already gives a toml-less workspace a cheap sentinel instead of a live
    autodetect: a full repo walk per registered workspace on every CLI call /
    daemon startup would be a real regression. Every other caller leaves this
    False (the default) and gets the full hybrid merge when `cascade` is on.
    """
    import dataclasses

    from daecore.config import load_config
    root = Path(entry.root_path)
    if not root.is_dir():
        print(
            f"  daecore: workspace root missing, skipping: {root}",
            file=sys.stderr,
        )
        return None

    def _toml_less_config():
        if manifest_index_path is not None:
            mcfg = _workspace_config_from_manifest(entry.workspace_id, root, manifest_index_path)
            if mcfg is not None:
                return mcfg
        return _autodetect_workspace_config(
            root, embedder_model=embedder_model, embed_for_admission=embed_for_admission,
            scope_label=scope_label,
        )

    toml_path = root / 'daecore.toml'
    if toml_path.exists():
        try:
            cfg = load_config(toml_path, repo_root=root)
        except Exception as e:  # noqa: BLE001
            print(
                f"  daecore: bad daecore.toml at {root} ({e}); autodetecting",
                file=sys.stderr,
            )
            cfg = _toml_less_config()
        else:
            # Watcher/hot-path oscillation guard. A hot-path caller
            # (the watcher) passes `manifest_index_path` and resolves with
            # embed_for_admission=False. Re-running `_merge_discovery_lane`
            # under that flag fails OPEN (Stage-2 skipped → every Stage-1-unsure
            # file admitted), producing a SUPERSET of the build's source set, so
            # a live edit to a file the build confidently EXCLUDED gets
            # delta-indexed until the next full rebuild re-excludes it. When the
            # build wrote a pinned manifest for this cascade workspace, reuse
            # that build-time source set (declared + discovered, exact
            # exclude_globs) instead — the SAME build-pinned contract the
            # toml-LESS path already gets via `_toml_less_config`. The toml's
            # own Config-level fields (graph / roots / overrides / discovery)
            # are preserved; only `sources` is swapped. `skip_discovery_lane`
            # (the registry-signature fold) keeps declared-only, never pinned.
            pinned_sources = None
            if (
                manifest_index_path is not None
                and not skip_discovery_lane
                and cfg.discovery.cascade
            ):
                mcfg = _workspace_config_from_manifest(
                    entry.workspace_id, root, manifest_index_path,
                )
                if mcfg is not None:
                    pinned_sources = mcfg.sources
            if pinned_sources is not None:
                cfg = dataclasses.replace(cfg, sources=pinned_sources)
            else:
                # Two-lane hybrid discovery: a present daecore.toml's
                # [[sources]] stay sovereign, but
                # `_merge_discovery_lane` ALSO sweeps the repo remainder when
                # `cfg.discovery.cascade` is True (default). The build path
                # (manifest_index_path=None) is the manifest's WRITER and always
                # takes this branch. A manifest MISS (cold index / pre-upgrade)
                # falls here too — today's behavior exactly, no regression.
                cfg = _merge_discovery_lane(
                    cfg, embedder_model=embedder_model,
                    embed_for_admission=embed_for_admission,
                    scope_label=scope_label,
                    skip_discovery_lane=skip_discovery_lane,
                )
    else:
        cfg = _toml_less_config()
    if cfg is None:
        return None
    return dataclasses.replace(
        cfg,
        workspace_id=entry.workspace_id,
        repo_root=root,
        embedder_model=embedder_model,
        is_global=False,
    )


def _default_ram_pct_fn():
    """System-wide used-RAM percent probe (psutil), or None when psutil is
    absent. System-wide (not process RSS) because the cap protects the whole
    machine -- other processes' usage counts toward the danger the user fears."""
    try:
        import psutil
    except Exception:  # noqa: BLE001 — psutil optional; governor degrades to no-op
        return None
    return lambda: psutil.virtual_memory().percent


def _ingest_ram_cap_pct() -> float:
    try:
        return float(envconf.get('DAECORE_INGEST_MAX_RAM_PCT'))
    except Exception:  # noqa: BLE001
        return 95.0


class _IngestRamGovernor:
    """Last-resort guard against an ingest-driven 100%-RAM freeze.

    Reactive governor for the embed (and, via ``pace``, classify) segments of the
    build. The cap (default 95%) is the slowdown threshold ITSELF, not a comfort
    margin: BELOW it the build runs at full batch so the GPU stays fully utilized
    at normal speed; only at/above it does the batch shrink to claw back headroom
    before the machine hits the 100% wall. The batch grows back once usage falls 5
    points under the cap (hysteresis, no flapping). The 5-point gap between the
    cap and 100% is the in-flight spike buffer -- intentionally narrow so the
    common case is full-speed, not a wide always-on throttle.

    What it bounds: the transient forward-pass activation spike. What it does NOT
    bound: the resident O(N) baseline (`all_chunks` content + the accumulating
    `new_emb` vectors), which is live data no governor can reclaim. If the resident
    set alone exceeds the cap it stays throttled at the floor -- a deliberate crawl
    (slow beats a frozen machine), and `gc.collect()` is skipped there because it
    cannot free live data anyway (the resident-bound trap). Batch-shrink, not
    gc/sleep, is the real lever; the sleep is only a brief yield. Forward progress
    is guaranteed by a bounded wait count, never by waiting for RAM to recede.

    Disabled (full batch, no waits, ~zero overhead) when psutil is unavailable, no
    probe is wired, or the cap is outside (0, 100). GPU embedding spikes VRAM,
    invisible to system-RAM%, so the governor is a near-no-op on the GPU path.
    """

    def __init__(
        self, max_batch: int, *, cap_pct: float | None = None,
        ram_pct_fn=None, floor_batch: int = 1, max_waits: int = 3,
        sleep_s: float = 0.5, note_fn=None,
    ):
        self.max_batch = max(1, int(max_batch))
        self.floor_batch = max(1, min(int(floor_batch), self.max_batch))
        self.batch_size = self.max_batch
        cap = cap_pct if cap_pct is not None else _ingest_ram_cap_pct()
        self._probe = ram_pct_fn if ram_pct_fn is not None else _default_ram_pct_fn()
        self.cap = float(cap)
        self.enabled = bool(self._probe) and 0.0 < self.cap < 100.0
        # The cap IS the slowdown line (default 95%): throttle only at/above it,
        # full batch below. Grow back 5 pts under for hysteresis.
        self.shrink_at = self.cap
        self.grow_at = max(1.0, self.cap - 5.0)
        self._max_waits = max(1, int(max_waits))
        self._sleep_s = max(0.0, float(sleep_s))
        self._note_fn = note_fn

    def _safe_pct(self):
        try:
            return float(self._probe())
        except Exception:  # noqa: BLE001 — a flaky probe disables the governor, never crashes ingest
            return None

    def _emit_note(self, text: str) -> None:
        """Push the live throttle status to the progress bar's note sink (shown
        in place on the SAME bar line). A raw print here would inject a newline
        mid-bar and freeze it; the sink updates the existing line instead. Empty
        text clears the note (healthy RAM). Never raises into ingest."""
        if self._note_fn is None:
            return
        try:
            self._note_fn(text)
        except Exception:  # noqa: BLE001 — a note sink must never break ingest
            pass

    def before_batch(self) -> int:
        """Size + pace the NEXT embed batch from current system RAM. Shrinks (and
        briefly yields) while in the danger band, grows back with headroom, holds
        otherwise. Bounded by `max_waits` so it always makes forward progress."""
        if not self.enabled:
            return self.batch_size
        import gc
        import time as _t
        for _ in range(self._max_waits):
            pct = self._safe_pct()
            if pct is None:
                self.enabled = False
                self._emit_note('')
                return self.batch_size
            if pct >= self.shrink_at:
                shrank = self.batch_size > self.floor_batch
                if shrank:
                    self.batch_size = max(self.floor_batch, self.batch_size // 2)
                self._emit_note(f'throttling · RAM {pct:.0f}% · batch {self.batch_size}')
                # gc only when we just shed batch headroom — at the floor the
                # remaining pressure is live data gc can't reclaim, so a full-heap
                # collection every batch is pure tax (the resident-bound crawl).
                if shrank:
                    gc.collect()
                if self._sleep_s:
                    _t.sleep(self._sleep_s)
                if self.batch_size <= self.floor_batch:
                    return self.batch_size  # at floor: can't shrink more, proceed
                continue
            if pct < self.grow_at and self.batch_size < self.max_batch:
                self.batch_size = min(self.max_batch, self.batch_size * 2)
            self._emit_note('')  # healthy RAM: clear any throttle notice
            return self.batch_size
        return self.batch_size

    def pace(self) -> None:
        """Pace-only throttle (no resize) for the classify pass: when RAM is in
        the danger band, briefly yield so a long classify run does not sustain
        pressure. No batch resize -> identical batch composition -> bit-identical
        facet stamps (reproducible index). Bounded by `max_waits`."""
        if not self.enabled:
            return
        import gc
        import time as _t
        for _ in range(self._max_waits):
            pct = self._safe_pct()
            if pct is None:
                self.enabled = False
                self._emit_note('')
                return
            if pct >= self.shrink_at:
                self._emit_note(f'throttling · RAM {pct:.0f}% · pacing classify')
                # gc on every pressured iteration is INTENTIONAL here: pace() never
                # resizes the batch (no resident-bound crawl risk), runs per
                # classify-batch (not the tight embed-batch loop), and is bounded
                # by max_waits -- unlike before_batch(), which guards gc behind
                # `if shrank:` to avoid a full-heap scan at the floor.
                gc.collect()
                if self._sleep_s:
                    _t.sleep(self._sleep_s)
                continue
            self._emit_note('')  # healthy RAM: clear any throttle notice
            return


def _build_global_index_core(
    config: Config,
    registry,
    db_path: str,
    *,
    cache_source_path: str | None = None,
    allow_scanner_fallback: bool = False,
) -> dict:
    """Build the shared multi-workspace index at `db_path` (NO snapshot/swap).

    Each registered workspace's sources are resolved (repo `daecore.toml` or
    autodetect), facet-stamped with that workspace's OWN config (so per-workspace
    `[[overrides]]` / `[[roots]]` apply correctly), and tagged with its
    `workspace_id`. Chunk ids are workspace-scoped so two repos with an identical
    file at the same relative path don't collide.

    Reads the warm embedding cache from `cache_source_path` (the live index)
    when set and != `db_path`, so an out-of-place temp build reuses embeddings
    instead of cold re-embedding every workspace; in-place builds read the cache
    from `db_path` before the reset.

    `allow_scanner_fallback`: fail-closed scanner gate. When a workspace's
    auto-parser sources can't be scanned (the injection scanner is unavailable),
    `ScannerUnavailableError` is RE-RAISED unless this is True — only the
    `DAECORE_ALLOW_EMPTY_REBUILD` opt-out path (via `build_global_index`) sets it,
    in which case that workspace falls back to its non-auto sources only. The
    warmup path (`build_index_into`) leaves it False so the orchestrator, not the
    core, decides whether to warm with an unscanned bundle. Without this gate the
    core would silently index a partial (un-scanned) corpus.

    Callers own atomicity (temp-build + atomic swap) and the empty-rebuild
    guard — see `build_global_index`. Graph references are populated per-workspace
    after the corpus insert (no-op for workspaces with graph disabled).
    """
    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)

    # Read ALL THREE warm caches BEFORE the per-workspace loop (which classifies
    # each workspace) — the single core's read-caches-first shape. The facet
    # cache MUST exist when classify runs inside the loop, and the in-place
    # reset wipes the chunks table, so every cache (embeddings, facets, memory
    # vectors) is read before reset_corpus. Out-of-place (production temp+swap):
    # one cache_conn off cache_source_path. In-place: open db_path, read, reset.
    out_of_place = cache_source_path is not None and cache_source_path != db_path
    cache: dict[str, list[float]] = {}
    facet_cache: dict[str, object] = {}
    mem_cache: dict[str, list[float]] = {}
    # Prior per-(workspace, source) corpus counts, read from the SAME pre-reset
    # index the warm caches come from, so the per-source data-loss guard
    # can tell "this declared source previously contributed N rows" from "it was
    # always empty". {} when there is no prior index (first build) — the guard
    # then never fires.
    prev_source_counts: dict[str, dict[str, int]] = {}
    if out_of_place and Path(cache_source_path).exists():
        cache_conn = storage.open_db(cache_source_path)
        try:
            cache = _read_existing_embeddings(
                cache_conn, embedder_model=effective_embedder,
                embed_dim=effective_dim,
            )
            facet_cache = _read_existing_facets(cache_conn)
            mem_cache = _read_existing_memory_embeddings(
                cache_conn, embedder_model=effective_embedder,
                embed_dim=effective_dim,
            )
            prev_source_counts = _read_source_counts(cache_conn)
        finally:
            try:
                cache_conn.close()
            except Exception:
                pass

    # The per-source data-loss guard shares the whole-index guard's operator override.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    conn = storage.open_db(db_path)
    try:
        storage.init_schema(conn, embed_dim=effective_dim)
        if not out_of_place:
            # In-place: warm all three caches from the live index, then reset.
            cache = _read_existing_embeddings(
                conn, embedder_model=effective_embedder, embed_dim=effective_dim,
            )
            facet_cache = _read_existing_facets(conn)
            mem_cache = _read_existing_memory_embeddings(
                conn, embedder_model=effective_embedder, embed_dim=effective_dim,
            )
            prev_source_counts = _read_source_counts(conn)
            storage.reset_corpus(conn)
            storage.init_schema(conn, embed_dim=effective_dim)

        per_workspace: list[tuple[str, int]] = []
        skipped: list[str] = []
        all_chunks: list[dict] = []
        cfg_by_wsid: dict[str, Config] = {}
        # Synthesized source manifests for toml-LESS workspaces, written inside
        # the main insert transaction below so they ride the same atomic commit /
        # temp-build swap as the chunks -- NOT mid-loop, which would both collide
        # with the explicit BEGIN and de-atomize the manifest from its corpus.
        manifest_by_wsid: dict[str, str] = {}
        # Facet PLANS (deterministic resolve + warm-cache hits, NO GPU) gathered
        # per workspace so the unified `ingesting` bar can be sized before any
        # model loads. `classifier` is the shared global singleton (load_default)
        # captured from the first non-opted-out workspace — every workspace's
        # eligible sections classify together in one batched pass later.
        facet_plans: list[dict] = []
        classifier = None
        for entry in registry.workspaces:
            pcfg = _resolve_workspace_config(
                entry, embedder_model=effective_embedder, embed_for_admission=True,
                scope_label='all workspaces',
            )
            if pcfg is None:
                skipped.append(entry.workspace_id)
                continue
            discovered_names = _discovered_source_names(entry, pcfg)
            try:
                raw = _collect_chunks(pcfg)
            except ScannerUnavailableError:
                # Fail-closed: do not silently index a workspace's non-auto
                # sources while its auto-parser content goes unscanned. Only the
                # explicit DAECORE_ALLOW_EMPTY_REBUILD opt-out (threaded as
                # allow_scanner_fallback) proceeds with the partial set.
                if not allow_scanner_fallback:
                    raise
                raw = _collect_chunks_no_auto(pcfg)
            raw = _enrich_chunks_after_parse(pcfg, raw, full_corpus=True)
            for c in raw:
                c['workspace_id'] = entry.workspace_id
            # Fail-closed PER-SOURCE data-loss guard. A full rebuild also
            # replaces every workspace's rows, so a declared source that silently
            # collapsed to zero matches (while the discovery lane keeps the
            # workspace non-empty) would be dropped here just as in the scoped
            # path. Refuse (unless DAECORE_ALLOW_EMPTY_REBUILD) before the swap.
            # Raising aborts the temp build with the live index untouched (the
            # out-of-place temp+swap the production flows use).
            _guard_declared_source_data_loss(
                pcfg, prev_source_counts.get(entry.workspace_id, {}),
                workspace_id=entry.workspace_id, allow_empty=allow_empty,
                other_chunk_count=len(raw),
            )
            # Plan the facet pass now (no GPU): resolve deterministic facets and
            # warm-cache hits so the bar knows this workspace's classify work
            # (len(plan['clf_idx'])) up front; the GPU pass runs once, later,
            # across all workspaces. Workspace-aware facet-cache key: the stored
            # chunk id is workspace-scoped, so the lookup must thread this
            # workspace's id or it never hits (silent dead cache).
            ws_classifier = _load_ingest_classifier(pcfg)
            plan = _plan_facets(
                pcfg, raw, classifier=ws_classifier,
                facet_cache=facet_cache, workspace_id=entry.workspace_id,
                discovered_source_names=discovered_names,
            )
            if plan is not None:
                facet_plans.append(plan)
            if ws_classifier is not None:
                classifier = ws_classifier
            per_workspace.append((entry.workspace_id, len(raw)))
            cfg_by_wsid[entry.workspace_id] = pcfg
            # Collect the synthesized source manifest; the write happens in the
            # insert transaction below (atomic with the corpus). Written for a
            # toml-LESS workspace AND for a toml-PRESENT workspace whose discovery
            # cascade is ON: the watcher resolves a cascade workspace with
            # embed_for_admission=False, which fails OPEN and admits a SUPERSET of
            # the build's source set; pinning the build-time set here lets the
            # watcher reuse it instead of re-resolving that oscillating superset.
            # A plain toml-PRESENT (cascade OFF) workspace re-parses its toml
            # deterministically, so it needs none. Best-effort: a serialize
            # failure must never fail the build (readers fall back on any miss).
            try:
                _toml_present = (Path(entry.root_path) / 'daecore.toml').exists()
                if not _toml_present or pcfg.discovery.cascade:
                    manifest_by_wsid[entry.workspace_id] = json.dumps(
                        _sources_to_manifest_data(pcfg.sources),
                    )
            except Exception:  # noqa: BLE001 — manifest is an optimization
                pass
            all_chunks.extend(raw)
            print(
                f"  workspace {entry.display_name} ({entry.workspace_id}): "
                f"{len(raw)} chunks",
                file=sys.stderr,
            )
        if skipped:
            print(
                f"  WARNING: {len(skipped)} registered workspace(s) skipped "
                f"(missing root or unbuildable config): {skipped}",
                file=sys.stderr,
            )

        chunk_ids = [
            storage.chunk_id(
                c['content'], c.get('source_path', ''), c.get('section_path'),
                workspace_id=c.get('workspace_id'),
            )
            for c in all_chunks
        ]

        # Dedupe by the workspace-scoped id (first-write-wins, matching
        # _build_global_index_core); cross-workspace collisions are already avoided by
        # the workspace_id namespace, so this only collapses intra-workspace dups.
        seen: set[str] = set()
        ded_chunks: list[dict] = []
        ded_ids: list[str] = []
        for c, cid in zip(all_chunks, chunk_ids, strict=True):
            if cid in seen:
                continue
            seen.add(cid)
            ded_chunks.append(c)
            ded_ids.append(cid)

        needs = [i for i, cid in enumerate(ded_ids) if cid not in cache]
        clf_total = sum(len(p['clf_idx']) for p in facet_plans)
        # Pre-read the memory store (fail-soft) so its embed misses fold into the
        # SAME `ingesting` bar; a store-open failure here just zeroes the memory
        # segment (the projection below also fails soft).
        mem_records, mem_needs = _plan_memory_embed(config, mem_cache)
        embed_progress_units = {
            i: _estimate_embed_progress_units(
                ded_chunks[i].get('content') or '', effective_embedder,
            )
            for i in needs
        }
        embed_progress_total = sum(embed_progress_units.values())
        classify_progress_total = _estimate_classify_progress_units(clf_total)
        mem_progress_units = _memory_embed_progress_units(
            mem_records, mem_cache, effective_embedder,
        )
        mem_progress_total = sum(mem_progress_units.values())

        new_emb: dict[str, list[float]] = {}
        embedder = None
        n_refs = 0
        n_memory = 0
        ingest_total = (
            embed_progress_total + classify_progress_total + mem_progress_total
        )
        # One bar across embed -> classify -> memory. Both models are co-loaded
        # up front (operator choice: single peak-VRAM residency, one progress
        # line). The bar uses estimated compute-cost units rather than raw item
        # counts so longest-first embedding does not make ETA pessimistic. A zero
        # total renders nothing — a fully warm rebuild stays silent.
        with Progress('  ingesting', ingest_total, stream=sys.stderr) as ingest:
            if ingest_total > 0:
                with _term_task('loading models', stream=sys.stderr) as _t:
                    detail = []
                    if needs or mem_needs:
                        embedder = make_embedder(
                            providers=_embedder_providers(),
                            model_id=effective_embedder,
                        )
                        detail.append(effective_embedder)
                    if clf_total and classifier is not None:
                        # Force GPU residency now so both models are co-loaded
                        # (idempotent on the real classifier; stubs without
                        # `_load` have no model and lazy-classify in-process).
                        _force = getattr(classifier, '_load', None)
                        if callable(_force):
                            _force()
                        _cv = getattr(classifier, 'version', None)
                        detail.append(str(_cv) if _cv else 'comprehension')
                    _t.stop(detail=' + '.join(detail) if detail else None)

            # Embed segment first (operator choice). parallel=None -> in-process;
            # fastembed's spawn workers can't see the runtime-registered custom
            # encoder (gte) and 1 worker gives no parallelism.
            #
            # The RAM governor sizes each embed batch from live system memory so
            # the forward-pass spike stays under the soft cap on a small machine,
            # and slows the pass when memory is tight (see _IngestRamGovernor). One
            # instance is shared with the classify segment below (pace-only there).
            gov = _IngestRamGovernor(EMBED_BATCH_SIZE, note_fn=ingest.set_note)
            perf_embed_s = 0.0
            if needs:
                # Longest-first: the adaptive DML wrapper length-groups each
                # window, so a pre-sorted stream forms homogeneous batches even
                # across the governor's window slices. Order-free here —
                # results land in a dict keyed by chunk id.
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
                        new_emb[ded_ids[window[off]]] = emb.tolist()
                        done_embed_units += embed_progress_units.get(window[off], 1)
                        ingest.update(done_embed_units)
                    pos += len(window)
                perf_embed_s = time.perf_counter() - t_embed

            # Classify segment: one batched pass across every workspace's pending
            # sections, advancing the shared bar; then stamp ALL chunks (a plan
            # with no GPU work still carries deterministic / cached facets). The
            # governor PACES (no resize) between the classifier's forward passes —
            # resizing could shift a borderline facet stamp, so the index stays
            # reproducible while still yielding when memory is tight.
            t_classify = time.perf_counter()
            _run_classify(
                classifier, facet_plans, progress=ingest,
                progress_base=embed_progress_total,
                progress_span=classify_progress_total,
                governor=gov,
            )
            perf_classify_s = time.perf_counter() - t_classify
            for plan in facet_plans:
                _stamp_chunks_from_plan(plan)

            now_epoch = int(time.time())
            from uuid import uuid4 as _uuid4

            from daecore.config.schema import _effective_embedder_max_seq
            cur = conn.cursor()
            cur.execute('BEGIN')
            try:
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
                storage.set_meta(conn, 'indexed_at_micro', repr(time.time()))
                storage.set_meta(conn, 'rebuild_nonce', _uuid4().hex)
                storage.set_meta(conn, 'config_hash', config.registry_signature or '')
                _record_ingest_perf(
                    conn, _ingest_perf_sig(effective_embedder, classifier),
                    embed_ms=(perf_embed_s * 1000 / len(needs)) if needs else None,
                    embed_n=len(needs),
                    classify_ms=(
                        (perf_classify_s * 1000 / clf_total) if clf_total else None
                    ),
                    classify_n=clf_total,
                )
                # toml-less source manifests, atomic with the corpus insert (set_meta
                # inside the already-open explicit tx needs no BEGIN of its own).
                for _wsid, _manifest in manifest_by_wsid.items():
                    storage.set_meta(conn, _ws_source_manifest_key(_wsid), _manifest)
                conn.commit()
            except Exception:
                conn.rollback()
                raise

            # Per-workspace graph references — grouped by workspace_id so refs
            # never cross a workspace boundary and each workspace's own graph
            # patterns + repo_root apply. No-op for graph-disabled workspaces.
            if any(pc.graph.enabled for pc in cfg_by_wsid.values()):
                refs_by_pid: dict[str, list[int]] = {}
                for i, c in enumerate(ded_chunks):
                    refs_by_pid.setdefault(c.get('workspace_id') or '', []).append(i)
                for pid, idxs in refs_by_pid.items():
                    pcfg = cfg_by_wsid.get(pid)
                    if pcfg is None:
                        continue
                    n_refs += _populate_references(
                        conn,
                        [ded_chunks[i] for i in idxs],
                        [ded_ids[i] for i in idxs],
                        pcfg,
                    )

            # Memory projection (final segment of the SAME bar) — root-user/global
            # (config, NOT a pcfg). Reuses the co-loaded embedder so it never
            # reloads; advances the shared bar over the memory misses. Fail-soft:
            # a projection failure costs only memory-side freshness, never the build.
            n_memory = _project_memory_records(
                conn, config, embedding_cache=mem_cache, records=mem_records,
                embedder=embedder, progress=ingest,
                progress_base=embed_progress_total + classify_progress_total,
                progress_units_by_content=mem_progress_units,
            )
            if embedder is not None:
                del embedder
        n = storage.get_chunk_count(conn)
        return {
            'chunk_count': n,
            'workspaces': len(per_workspace),
            'memory_rows': n_memory,
            'references': n_refs,
            'embedded': len(needs),
            'cached': len(ded_ids) - len(needs),
            'skipped': len(skipped),
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _atomic_swap_index(temp_path: Path, src_path: Path) -> None:
    """Install the freshly built index over the live one with one atomic rename.

    POSIX renames over an open file fine; Windows does NOT — a serving daemon
    holds `src_path` open (SQLite opens it without FILE_SHARE_DELETE), so the
    rename raises ``PermissionError`` (WinError 5). In that one case, stop the
    daemon under the update lock — so the launcher cannot respawn it into the
    swap window; it relaunches lazily afterward and the relay reattaches the host
    transparently — then retry until the OS releases the handle. The POSIX path
    and the daemon-not-running Windows path never enter the retry. On ultimate
    failure the rebuilt index is preserved at `temp_path` (the caller does not
    clear it on the swap path), so no work is lost.
    """
    try:
        temp_path.replace(src_path)
        return
    except PermissionError:
        if os.name != 'nt':
            raise  # POSIX has no open-file-rename block — a denial here is real

    # Windows + a live daemon holds src_path. Hold the update lock (the launcher
    # refuses to respawn while it exists), stop the daemon, and retry the swap
    # until the handle drops. The daemon relaunches on the next MCP call.
    from daecore.cli.update_commands import _stop_daemon, _update_lock_path
    lock = _update_lock_path()
    print(
        '  daecore: the index is being served; stopping the daemon to install '
        'the rebuild (it relaunches on the next call)...',
        file=sys.stderr,
    )
    try:
        lock.write_text(json.dumps({'pid': os.getpid()}), encoding='utf-8')
    except OSError:
        pass
    try:
        _stop_daemon()
        last: PermissionError | None = None
        for _ in range(40):  # ~8s: process exit + Windows handle-release lag
            try:
                temp_path.replace(src_path)
                return
            except PermissionError as e:
                last = e
                time.sleep(0.2)
        raise RuntimeError(
            f'could not install the rebuilt index over {src_path}: it stayed '
            f'locked after the daemon was stopped. The rebuilt index is kept at '
            f'{temp_path} — stop every process using the index and move it into '
            f'place, or re-run refresh with the daemon stopped.'
        ) from last
    finally:
        try:
            lock.unlink()
        except OSError:
            pass


def build_global_index(config: Config, registry) -> dict:
    """Atomic global rebuild from the registry. Used by `daecore absorb` /
    `daecore refresh`.

    Builds into a temp file (warm-caching embeddings from the live index), then
    refuses to swap a 0-chunk result over a populated index, then atomic-swaps.
    The live index is UNTOUCHED until the swap, so an embed failure mid-build
    (model download, OOM, Ctrl-C) or a registry whose roots all vanished cannot
    wipe an existing corpus. A FULL rebuild reconstructs every registered
    workspace, so a previously-absorbed workspace can never be silently dropped.
    `DAECORE_ALLOW_EMPTY_REBUILD=1` forces an empty swap.
    """
    import dataclasses

    src_path = Path(config.index_path)
    temp_path = src_path.with_suffix(src_path.suffix + '.rebuild')
    if temp_path.exists():
        try:
            temp_path.unlink()
        except OSError as e:
            raise RuntimeError(
                f"daecore: cannot clear orphan rebuild file {temp_path}: {e}"
            ) from e

    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    try:
        result = _build_global_index_core(
            dataclasses.replace(config, index_path=temp_path),
            registry,
            str(temp_path),
            cache_source_path=str(src_path),
            # The empty-rebuild opt-out also relaxes the per-workspace scanner
            # gate (proceed with non-auto sources when the scanner is missing).
            allow_scanner_fallback=allow_empty,
        )
    except BaseException:
        # Atomicity: the live index was never touched (temp+swap), so a mid-build
        # failure leaves it byte-unchanged. Clear the partial temp so an orphan
        # `.rebuild` can't accrete (the next build also clears it, but cleaning
        # up on the failing path keeps the workspace tidy). BaseException so a
        # KeyboardInterrupt mid-embed is cleaned too.
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass
        raise

    if (
        result.get('chunk_count', 0) == 0
        and _existing_index_is_populated(str(src_path))
        and not allow_empty
    ):
        try:
            temp_path.unlink()
        except OSError:
            pass
        raise EmptyRebuildError(
            "global rebuild produced 0 chunks across all registered workspaces "
            "but the existing index is non-empty — refusing to wipe it. Check "
            "the registered workspace roots for moved/empty repos. Set "
            "DAECORE_ALLOW_EMPTY_REBUILD=1 to force."
        )

    _atomic_swap_index(temp_path, src_path)  # atomic swap; bounces a serving daemon on Windows
    return result


def build_workspace_index(config: Config, registry, workspace_id: str) -> dict:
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
    """
    src_path = Path(config.index_path)
    entry = next(
        (e for e in registry.workspaces if e.workspace_id == workspace_id), None,
    )
    if (entry is None or len(registry.workspaces) <= 1
            or not src_path.exists()
            or not _existing_index_is_populated(str(src_path))):
        return build_global_index(config, registry)

    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)
    probe = storage.open_db(str(src_path))
    try:
        idx_model = storage.get_meta(probe, 'embedder_model')
    finally:
        probe.close()
    if idx_model and idx_model != effective_embedder:
        # Whole index is stale under a new embedder — only a full rebuild is correct.
        return build_global_index(config, registry)

    pcfg = _resolve_workspace_config(
        entry, embedder_model=effective_embedder, embed_for_admission=True,
    )
    if pcfg is None:
        return build_global_index(config, registry)
    discovered_names = _discovered_source_names(entry, pcfg)
    # Same opt-out the global core reads (~2582): lets an operator force a
    # populated→empty scoped wipe past the fail-closed empty-result guard below.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    raw = _collect_chunks(pcfg)  # ScannerUnavailableError propagates (fail-closed), as in the full build
    raw = _enrich_chunks_after_parse(pcfg, raw, full_corpus=True)
    for c in raw:
        c['workspace_id'] = workspace_id

    conn = storage.open_db(str(src_path))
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
        new_emb: dict[str, list[float]] = {}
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
                        new_emb[ded_ids[window[off]]] = emb.tolist()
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

            now_epoch = int(time.time())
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
                # Per-source prior counts (corpus rows we are about to replace),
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
                storage.set_meta(conn, 'indexed_at_micro', repr(time.time()))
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

                # Graph refs populated INSIDE the corpus tx so the refresh
                # is atomic with the replacement. The shared live index has no
                # temp+swap (unlike the global core), so a ref-extraction failure
                # AFTER a separate corpus commit would leave new chunks committed
                # but old refs deleted with no replacement. `_populate_references_locked`
                # does NOT manage its own tx; if it raises, the except below rolls
                # the whole delete/insert/refs unit back to the pre-absorb state.
                n_refs = 0
                if pcfg.graph.enabled:
                    # Refs never cross a workspace boundary (full core invariant),
                    # so re-populating just this workspace's refs is complete.
                    n_refs = _populate_references_locked(
                        conn, ded_chunks, ded_ids, pcfg,
                    )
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


def build_index_into(config: Config, dest_path: str) -> dict:
    """Build a fresh index at `dest_path` over ALL registered workspaces,
    reusing embeddings from `config.index_path` (the live index) via the
    content-hash cache.

    Out-of-place sibling of `build_global_index`: routes the SOLE build core
    into `dest_path` instead of the live index, warm-caching from the live
    index. No snapshot/restore and no empty-rebuild guard — caller manages
    atomicity (typical use: background rebuild + `os.replace(dest_path,
    config.index_path)` once the live searcher has released its handle) and
    decides whether to swap an empty index in. A full rebuild from the registry
    reconstructs every workspace, so a warmup swap can never silently drop one.

    Raises ScannerUnavailableError when an auto-parser source is present and the
    scanner is unavailable. DAECORE_ALLOW_EMPTY_REBUILD is NOT consulted here
    (`allow_scanner_fallback=False`) — the warmup orchestrator is the right
    place to decide whether to fall back; the user must not be silently warmed
    with an unscanned bundle.
    """
    import dataclasses

    from daecore.workspace.registry import load_registry

    registry = load_registry()
    if registry is None or not registry.workspaces:
        raise EmptyRebuildError(
            "no workspace registered — nothing to build into a warmup index. "
            "Run `daecore absorb` first."
        )
    started = time.perf_counter()
    # Point the core's config at dest_path (mirror build_global_index's
    # temp-build replace) and capture cache_source_path from the ORIGINAL live
    # index first, so the out-of-place build reads the warm cache from the live
    # index while writing into dest_path.
    cache_source = str(config.index_path)
    result = _build_global_index_core(
        dataclasses.replace(config, index_path=Path(dest_path)),
        registry, dest_path,
        cache_source_path=cache_source,
        allow_scanner_fallback=False,
    )
    duration_ms = (time.perf_counter() - started) * 1000
    result[LAST_INDEX_DURATION_MS_META] = duration_ms
    _record_last_index_duration(dest_path, duration_ms)
    return result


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
    import sqlite3 as _sqlite3
    p = Path(db_path)
    if not p.exists():
        return False
    try:
        ro_conn = _sqlite3.connect(
            f'file:{db_path}?mode=ro', uri=True, check_same_thread=False,
        )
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
    except _sqlite3.Error:
        return False


def _maybe_snapshot_existing_index(db_path: str) -> Path | None:
    """Snapshot db_path to db_path.bak if the existing index has chunks.

    Returns the backup path on success, None when nothing to snapshot
    (file missing, empty, or unreadable). Best-effort: a snapshot failure
    falls back to "no safety net" rather than blocking the rebuild.

    Uses ``VACUUM INTO`` (not a file copy): it produces a fully-checkpointed,
    self-contained snapshot even when another process (a live daemon) holds the
    index open with un-checkpointed ``-wal`` frames. A plain copy of the main
    ``.db`` would lose those frames — the ``.bak`` then opens as "no such table:
    chunks", and the restore-on-failure net would swap an EMPTY index over the
    live one. VACUUM INTO reads a consistent WAL snapshot, so it is correct
    under a concurrent reader/writer. (sqlite_vec must be loaded for the schema
    replay to recreate the ``vec_chunks`` vec0 table — ``storage.open_db`` does
    that.)
    """
    import sqlite3 as _sqlite3
    p = Path(db_path)
    if not p.exists():
        return None
    try:
        ro_conn = _sqlite3.connect(
            f'file:{db_path}?mode=ro', uri=True, check_same_thread=False,
        )
        try:
            row = ro_conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            if not row:
                return None
            count = ro_conn.execute('SELECT COUNT(*) FROM chunks').fetchone()[0]
            if count == 0:
                return None
        finally:
            ro_conn.close()
    except _sqlite3.Error:
        return None

    backup_path = p.with_suffix(p.suffix + '.bak')
    # VACUUM INTO refuses to overwrite an existing target; clear any stale .bak.
    if backup_path.exists():
        try:
            backup_path.unlink()
        except OSError:
            pass
    try:
        snap_conn = storage.open_db(db_path)
        try:
            snap_conn.execute('VACUUM INTO ?', (str(backup_path),))
        finally:
            snap_conn.close()
    except (_sqlite3.Error, OSError) as e:
        print(
            f"  WARNING: could not snapshot {p.name} -> {backup_path.name}: {e}; "
            f"refresh will proceed without atomic safety",
            file=sys.stderr,
        )
        return None
    print(
        f"  snapshot: {p.name} -> {backup_path.name} ({count} chunks); "
        f"will restore on failure",
        file=sys.stderr,
    )
    return backup_path


def _restore_index_snapshot(db_path: str, backup_path: Path) -> None:
    """Restore db_path from backup. Caller is unwinding an exception.

    Clears the destination's stale WAL/SHM sidecars before swapping the
    snapshot in. The failed in-place rebuild had already reset the corpus and
    written into a WAL; a leftover ``-wal`` would re-attach to the restored
    snapshot on next open and surface the index as empty — the exact mechanism
    that stranded a 0-chunk live index after a hung refresh.

    On Windows the destination may be locked if the conn wasn't closed
    cleanly; in that case the .bak survives and the user is told to
    move it back manually.
    """
    import shutil
    p = Path(db_path)
    try:
        if p.exists():
            p.unlink()
        for suffix in ('-wal', '-shm'):
            try:
                Path(str(p) + suffix).unlink()
            except FileNotFoundError:
                pass
        shutil.move(str(backup_path), str(p))
    except OSError as e:
        print(
            f"  WARNING: could not restore {p.name} from {backup_path.name}: {e}; "
            f"manually move {backup_path.name} back to {p.name} when safe",
            file=sys.stderr,
        )
        return
    print(
        f"  restored: {p.name} from {backup_path.name} "
        f"(build failed; original index preserved)",
        file=sys.stderr,
    )


def _plan_memory_embed(
    config: Config, embedding_cache: dict[str, list[float]] | None = None,
) -> tuple[list, int]:
    """Read the memory store and count how many live records will actually embed.

    Lets the global core fold the memory-embed misses into the unified
    `ingesting` bar by sizing the segment up front. Mirrors
    `project_all_records`' gates exactly (TERMINAL_STATES skip + raw-content
    cache key) so the count never drifts from the work later done. Fail-soft: a
    store-open failure returns ([], 0) and the projection itself also degrades
    soft — the bar simply carries no memory segment.
    """
    try:
        from daecore.memory import MemoryStore
        from daecore.memory.policy import TERMINAL_STATES
        records = MemoryStore(config).list_records()
        cache = embedding_cache or {}
        n = sum(
            1 for r in records
            if r.state not in TERMINAL_STATES and r.content not in cache
        )
        return records, n
    except Exception as e:  # noqa: BLE001 — fail-soft, mirrors _project_memory_records
        # A store read/decrypt failure here must NOT be silent: the empty result
        # makes _project_memory_records early-return without its own skip print,
        # so a rebuild would atomically swap in an index with ZERO memory rows
        # (recall degraded to lexical) and no operator signal. Emit the same skip
        # message the projection would — exactly once, since records=[] then
        # short-circuits the projection's reader.
        print(
            f"  memory-record projection skipped ({e}); memory recall "
            f"degrades to the lexical fallback until the next refresh",
            file=sys.stderr,
        )
        return [], 0


def _project_memory_records(
    conn, config: Config, *,
    embedding_cache: dict[str, list[float]] | None = None,
    records: list | None = None,
    embedder=None,
    progress=None,
    progress_base: int = 0,
    progress_units_by_content: dict[str, int] | None = None,
) -> int:
    """Re-project every live memory record into the freshly built index.

    The rebuild wiped the chunks table (memory rows included), and the
    memory STORE — not the index — is their source of truth, so the rebuild
    re-derives them the same way it re-derives corpus rows from docs.

    `records` (pre-read by the caller via `_plan_memory_embed`) avoids a second
    store decrypt; None falls back to reading the store here. `embedding_cache`
    (raw content -> prior embedding) lets an unchanged record reuse its vector
    instead of re-embedding — a fully warm memory set never touches the embedder.

    `embedder` is the corpus pass's co-loaded model, reused so the memory phase
    never reloads; None lazy-loads on the first miss. `progress` (+`progress_base`)
    folds the memory-embed misses into the caller's shared cost-weighted
    `ingesting` bar; without it a private `ingesting (memory)` bar is owned (the
    standalone path).

    Fail-soft: a projection failure costs memory-side index freshness only
    (recall falls back to the lexical scorer), never the build. Commits its
    own transaction; runs after the corpus commit so a failure here cannot
    roll back corpus rows.
    """
    try:
        from daecore.memory import index_projection
        if records is None:
            from daecore.memory import MemoryStore
            records = MemoryStore(config).list_records()
        if not records:
            return 0
        # Reuse the co-loaded embedder; else lazy-build on the first miss only.
        holder: dict[str, object] = {'m': embedder}

        def _embed(texts):
            model = holder.get('m')
            if model is None:
                with _term_task('loading embedder', stream=sys.stderr) as _t:
                    model = make_embedder(
                        providers=_embedder_providers(),
                        model_id=config.embedder_model,
                    )
                    _t.stop(detail=config.embedder_model)
                holder['m'] = model
            # parallel=None -> in-process (see _build_global_index_core): the spawn
            # worker can't see the custom-encoder registration, so projecting
            # memory records under gte would otherwise crash.
            emb_iter = model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=None)
            out = []
            if progress is not None:
                # Advance the caller's shared cost-weighted `ingesting` bar over
                # the misses.
                done_units = 0
                units_by_content = progress_units_by_content or {}
                for text, emb in zip(texts, emb_iter, strict=True):
                    out.append(emb)
                    done_units += units_by_content.get(
                        text,
                        _estimate_embed_progress_units(text, config.embedder_model),
                    )
                    progress.update(progress_base + done_units)
            else:
                with Progress('  ingesting (memory)', len(texts)) as p:
                    for done, emb in enumerate(emb_iter):
                        out.append(emb)
                        p.update(done + 1)
            return out

        try:
            count = index_projection.project_all_records(
                conn, records, _embed, embedding_cache=embedding_cache,
            )
        finally:
            # Only drop a locally-loaded embedder; a caller-supplied (co-loaded)
            # one is the caller's to free.
            if embedder is None and holder.get('m') is not None:
                del holder['m']
        conn.commit()
        return count
    except Exception as e:  # noqa: BLE001
        print(
            f"  memory-record projection skipped ({e}); memory recall "
            f"degrades to the lexical fallback until the next refresh",
            file=sys.stderr,
        )
        return 0


def _populate_references(conn, raw_chunks, chunk_ids, config: Config) -> int:
    """Build the reference registry, extract refs per chunk, bulk-insert.

    Owns its own BEGIN/commit — the global rebuild calls this AFTER its corpus
    tx has already committed (the temp+swap makes that whole path atomic). The
    scoped per-workspace absorb instead needs ref population to be atomic WITH
    its in-place corpus replacement, so it calls `_populate_references_locked`
    directly inside its open tx rather than this wrapper.
    """
    if not config.graph.enabled or not config.graph.patterns:
        return 0

    cur = conn.cursor()
    cur.execute('BEGIN')
    try:
        n_inserted = _populate_references_locked(conn, raw_chunks, chunk_ids, config)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return n_inserted


def _populate_references_locked(conn, raw_chunks, chunk_ids, config: Config) -> int:
    """Reference-population body with NO transaction management — the caller
    owns the open transaction.

    Lets the scoped per-workspace absorb run ref population inside the SAME tx
    as its corpus delete+insert, so a ref-extraction failure rolls the whole
    replacement back: no committed-corpus + deleted-refs partial state on the
    shared live index. References FK to chunks inserted earlier in the same tx
    (visible without an intervening commit).
    """
    if not config.graph.enabled or not config.graph.patterns:
        return 0

    from daecore.graph import extract as graph_extract

    indexed_files: list[Path] = []
    for source in config.sources:
        indexed_files.extend(expand_paths(
            source.path,
            source.path_glob,
            source.glob,
            source.recursive,
            config.repo_root,
            exclude_globs=source.exclude_globs,
        ))

    registry = graph_extract.build_reference_registry(
        config.repo_root, indexed_files,
    )
    print(f"  reference registry: {len(registry)} keys", file=sys.stderr)
    compiled = graph_extract.compile_patterns(config.graph)

    n_inserted = 0
    for chunk, cid in zip(raw_chunks, chunk_ids, strict=True):
        refs = graph_extract.extract_references(
            chunk['content'], registry, compiled,
        )
        own_path = chunk.get('source_path') or ''
        refs = [(d, t, c) for d, t, c in refs if d != own_path]
        n_inserted += storage.insert_references(conn, cid, refs)

    print(f"  chunk_references rows: {n_inserted} edges inserted", file=sys.stderr)
    return n_inserted
