"""Daecore indexer — build/refresh the SQLite + sqlite-vec index from a Config.

Reads `[[sources]]` from daecore.toml, dispatches each to its declared parser,
embeds via fastembed (or a LoRA bundle), writes to SQLite via storage.py.
Content-hash caching: chunks whose id (sha256(content + path + section))
already produced an embedding under the current model are reused verbatim.
"""
from __future__ import annotations

import logging
import re
import sys
import time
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
    order, so the sort is a no-op there), but `recompute_prototypes_from_index`
    and the corpus-wide delta re-classify read chunks back `ORDER BY rowid` —
    and rowid order diverges from part order after a partial-part delta
    re-insert (the changed part gets a new, higher rowid while the unchanged
    part keeps its old, lower one). Sorting here keeps reassembled section text
    identical across all three callers regardless of how chunks were fed in.

    ONLY genuine multi-part splits reassemble. A chunk with no `section_path`
    (bullet entries, JSONL records, an unsplit preamble) is its own logical
    unit, keyed uniquely so distinct bullets are never merged — `bullet_lessons`
    emits no section_path, so empty-base grouping would otherwise collapse a
    whole lessons.md into one unit. Returns groups in first-encounter order;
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
    if stored_config_hash != config.index_signature():
        # Either an older index that pre-dates the config-hash field, or
        # genuine drift. Either way, rebuild — the cache layer reuses
        # embeddings for unchanged chunks, so the cost is bounded.
        if stored_config_hash is not None:
            print(
                f"daecore: config changed since last index "
                f"({stored_config_hash} -> {config.index_signature()}); "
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
        return result
    t = time.perf_counter()
    from fastembed import TextEmbedding
    _emit_embed_init('fastembed_import', (time.perf_counter() - t) * 1000)
    t = time.perf_counter()
    result = TextEmbedding(effective, providers=providers)
    _emit_embed_init('factory_call', (time.perf_counter() - t) * 1000)
    _emit_embed_init('total', (time.perf_counter() - t_total) * 1000)
    return result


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


def _facet_section_vectors(groups: list[list[dict]], emb_by_id: dict, embedder_model: str):
    """Per-section vector in the prototype representation. A single-chunk section
    reuses its stored index vector (== embed(content), free); a multi-part
    section is re-embedded from the reassembled text so it matches how the
    prototypes were built (the probe joined the section's parts). Returns a list
    aligned to `groups`.
    """
    import numpy as np

    section_vecs: list = [None] * len(groups)
    reembed_idx: list[int] = []
    reembed_text: list[str] = []
    for i, group in enumerate(groups):
        if len(group) == 1:
            c = group[0]
            cid = storage.chunk_id(
                c['content'], c.get('source_path', ''), c.get('section_path'),
            )
            v = emb_by_id.get(cid)
            if v is not None:
                section_vecs[i] = np.asarray(v, dtype=np.float64)
                continue
        # Multi-part section (or a single chunk whose vector wasn't supplied):
        # re-embed the reassembled text to match the prototype representation.
        reembed_idx.append(i)
        reembed_text.append("\n\n".join((c.get('content') or '') for c in group))
    if reembed_idx:
        model = make_embedder(providers=_embedder_providers(), model_id=embedder_model)
        try:
            for i, emb in zip(
                reembed_idx,
                model.embed(reembed_text, batch_size=EMBED_BATCH_SIZE, parallel=1),
                strict=False,
            ):
                section_vecs[i] = np.asarray(emb, dtype=np.float64)
        finally:
            del model
    return section_vecs


def _classify_and_stamp_facets(
    config: Config,
    chunks: list[dict],
    emb_by_id: dict,
    *,
    build: bool,
    prototypes=None,
    record_kind_prototypes=None,
) -> "object | None":
    """Stamp facet columns (content_type / lifecycle_state / authority /
    facet_confidence / action_vector / record_kind / record_kind_confidence) on
    `chunks` in place — the ingest classify pass. Returns the content_type
    prototypes used (so the full-build caller can persist them in the index DB
    meta, atomic with the corpus).

    Deterministic facets (override > frontmatter > built-in path signal) always
    apply. A full rebuild (`build=True`) builds per-corpus prototypes from the
    deterministically-labeled routable sections (requires ≥2 routable classes —
    nearest-centroid needs something to discriminate against); the delta path
    passes pre-loaded `prototypes`. Sections with no deterministic signal are
    embedding-classified against the prototypes, or abstain to NULL when none
    match (or none exist) — abstaining keeps a chunk general-recall-only, never
    mis-routed (RFC §11). `action_vector` is set only when `content_type` is
    non-null (an abstained section is NULL/NULL).

    record_kind (orthogonal {incident, learning} axis) is resolved the same
    two-tier way: a deterministic source seed (`label_record_kind`) always
    applies; otherwise, when the section's resolved content_type is experiential
    (or None), the section embedding classifies against `record_kind_prototypes`.
    A full build (`build=True`) builds those prototypes in-pass from the seeded
    sections and uses them immediately (they are not persisted; the delta path
    passes `record_kind_prototypes=None` and stamps record_kind deterministically
    only, so on a log-seeded corpus there are no embedding-classified record_kind
    rows for a delta to reconcile). A confident non-experiential content_type
    (decision/rule) is never embedding-stamped with a record_kind.

    LIMITATION: because record_kind prototypes are not persisted, the delta path
    cannot reproduce an embedding-derived record_kind. On a corpus with an
    `embedding_eligible` source an incremental update would therefore diverge
    from a full rebuild and mis-route recall_errors/recall_lessons; persisting
    and threading record_kind prototypes through the delta (mirroring the
    content_type prototypes) — or failing the incremental path closed to a full
    rebuild — is required before any source is made embedding_eligible.
    """
    if not chunks:
        return prototypes
    from daecore.memory.coordinates import ContentType, DEFAULT_ACTION_VECTOR
    from daecore.retrieval import facet_classifier as _fc

    groups = group_logical_sections(chunks)

    # Sources whose chunks may be EMBEDDING-classified, for BOTH facet axes
    # (content_type and record_kind). The deterministic signals (path/frontmatter
    # /override for content_type; errors-resolved/lessons paths for record_kind)
    # are ungated and stamp regardless; this set gates only the embedding
    # generalization. Default-empty (no source opted in) → deterministic-only,
    # because the mean-centroid classifier measured ~4% precision on non-
    # canonical chunks (SEMANTIC_EVAL_*) — it would only add distractors. A
    # source opts in once a classifier good enough to earn it exists.
    eligible_sources = {
        s.name for s in config.sources if getattr(s, 'embedding_eligible', False)
    }

    from daecore.retrieval.corpus_date import resolve_corpus_date

    fm_cache: dict = {}
    date_cache: dict = {}
    det = []
    rk_seeds: list[str | None] = []
    corpus_dates: list[str | None] = []
    for group in groups:
        first = group[0]
        sp = first.get('source_path')
        doc_fm, doc_head = _doc_frontmatter(config, sp, fm_cache)
        det.append(_fc.resolve_deterministic_facets(
            sp,
            first.get('section_path'),
            first.get('content') or '',
            doc_fm,
            config.overrides,
            config.roots,
        ))
        # record_kind deterministic seed (source-log based; spans active +
        # archive). None for non-log sections — they defer to the embedding
        # tier (gated by content_type eligibility) in the stamp loop.
        rk_seeds.append(_fc.label_record_kind(sp, first.get('content') or ''))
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

    need_vectors = build or prototypes is not None
    section_vecs = (
        _facet_section_vectors(groups, emb_by_id, config.embedder_model)
        if need_vectors
        else [None] * len(groups)
    )

    if build:
        labeled_vectors: dict[str, list] = {}
        for d, v in zip(det, section_vecs):
            if d.content_type in _fc.ROUTABLE_CLASSES and v is not None:
                labeled_vectors.setdefault(d.content_type, []).append(v)
        # ≥2 routable classes required: nearest-centroid is meaningless with a
        # single centroid (everything is "nearest" to the only class), so fewer
        # → no embedding classification, deterministic facets only. The caller
        # persists the returned prototypes in the index DB meta (atomic with the
        # corpus), so there is no separate sidecar file to drift out of sync.
        prototypes = (
            _fc.build_prototypes_from_vectors(
                labeled_vectors, embedder_model=config.embedder_model,
            )
            if len(labeled_vectors) >= 2
            else None
        )
        # record_kind prototypes from the deterministic source seeds, built
        # in-pass and used immediately (not persisted; rebuilt per full build).
        # Same ≥2-class minimum: incident AND learning must both be seeded for
        # nearest-centroid to have a runner-up.
        rk_labeled_vectors: dict[str, list] = {}
        for rk, v in zip(rk_seeds, section_vecs):
            if rk in _fc.RECORD_KINDS and v is not None:
                rk_labeled_vectors.setdefault(rk, []).append(v)
        record_kind_prototypes = (
            _fc.build_prototypes_from_vectors(
                rk_labeled_vectors, classes=_fc.RECORD_KINDS,
                embedder_model=config.embedder_model,
            )
            if len(rk_labeled_vectors) >= 2
            else None
        )

    for group, d, v, rk_seed, corpus_date in zip(
        groups, det, section_vecs, rk_seeds, corpus_dates
    ):
        content_type = d.content_type
        facet_confidence = None
        if (
            content_type is None
            and prototypes is not None
            and v is not None
            and group[0].get('source') in eligible_sources
        ):
            res = _fc.classify_vector(v, prototypes)
            if res.content_type is not None:
                content_type = res.content_type
                facet_confidence = res.confidence
        action_vector = None
        if content_type is not None:
            try:
                action_vector = DEFAULT_ACTION_VECTOR[ContentType(content_type)].value
            except (ValueError, KeyError):
                action_vector = None
        # record_kind: deterministic source seed wins; otherwise embedding-
        # classify, but ONLY when the resolved content_type is experiential (or
        # None). A confident decision/rule is never embedding-stamped — the
        # pollution gate that keeps non-experiential chunks out of
        # recall_errors/recall_lessons.
        record_kind = rk_seed
        record_kind_confidence = None
        if (
            record_kind is None
            and record_kind_prototypes is not None
            and v is not None
            and group[0].get('source') in eligible_sources
            and (
                content_type is None
                or content_type in _fc.RECORD_KIND_ELIGIBLE_CONTENT_TYPES
            )
        ):
            # rk_res.content_type holds the record_kind label here — FacetResult
            # is axis-agnostic (it scores against the prototype set's classes).
            rk_res = _fc.classify_vector(v, record_kind_prototypes)
            if rk_res.content_type is not None:
                record_kind = rk_res.content_type
                record_kind_confidence = rk_res.confidence
        for c in group:
            c['content_type'] = content_type
            c['lifecycle_state'] = d.lifecycle
            c['authority'] = d.authority
            c['facet_confidence'] = facet_confidence
            c['action_vector'] = action_vector
            c['record_kind'] = record_kind
            c['record_kind_confidence'] = record_kind_confidence
            c['corpus_date'] = corpus_date
    return prototypes


def _part_order_key(section_path: str | None) -> int:
    """Sort key recovering a multi-part section's original part order from its
    `(part N/M)` suffix (or a bare `part N/M`), so a re-embed reassembles parts
    in parser-emission order regardless of DB row order. A single-part section
    (no suffix) sorts to 0 — it is its own group anyway.
    """
    sp = section_path or ''
    m = re.search(r'part (\d+)/\d+', sp)
    return int(m.group(1)) if m else 0


def recompute_prototypes_from_index(conn, config: Config):
    """Rebuild the facet prototypes from the WHOLE current index, in the same
    representation `build_index` uses. Returns a `FacetPrototypes` or None when
    fewer than two routable classes have a deterministic exemplar.

    Shared by the full rebuild and the delta path so both produce byte-identical
    centroids. Exemplars are the DETERMINISTICALLY-labeled sections only
    (`content_type IS NOT NULL AND facet_confidence IS NULL` — deterministic
    facets carry NULL confidence; embedding-classified carry a cosine). Building
    from embedding-classified sections would be circular (the classifier feeding
    its own prototypes), so they are excluded.

    Representation parity with `_facet_section_vectors`: a single-chunk labeled
    section reuses its stored index vector (== embed(content)); a multi-part
    section is re-embedded from the reassembled section text (the parts joined
    in order). The embedder is loaded ONLY when a multi-part labeled section is
    actually present, so the common single-chunk-only case pays no model cost.
    """
    import numpy as np
    from daecore.retrieval import facet_classifier as _fc

    effective_embedder = config.embedder_model
    stored_vecs = _read_existing_embeddings(
        conn,
        embedder_model=effective_embedder,
        embed_dim=storage.infer_embed_dim(effective_embedder),
    )
    rows = conn.execute(
        "SELECT id, source_path, section_path, content, content_type "
        "FROM chunks "
        "WHERE content_type IS NOT NULL AND facet_confidence IS NULL "
        "ORDER BY rowid"
    ).fetchall()

    # Group the deterministic-exemplar chunks into logical sections exactly as
    # the ingest classify pass does, so a split section is one exemplar (its
    # reassembled vector), never one per fragment.
    chunk_dicts = [
        {
            'id': r['id'],
            'source_path': r['source_path'],
            'section_path': r['section_path'],
            'content': r['content'],
            'content_type': r['content_type'],
        }
        for r in rows
        if r['content_type'] in _fc.ROUTABLE_CLASSES
    ]
    groups = group_logical_sections(chunk_dicts)

    labeled_vectors: dict[str, list] = {}
    reembed_groups: list[tuple[str, list[dict]]] = []
    for group in groups:
        cls = group[0]['content_type']
        if len(group) == 1:
            cid = group[0]['id']
            v = stored_vecs.get(cid)
            if v is not None:
                labeled_vectors.setdefault(cls, []).append(
                    np.asarray(v, dtype=np.float64)
                )
                continue
        # Multi-part section (or a single chunk whose stored vector was missing):
        # defer to a batched re-embed of the reassembled section text. The group
        # is already in part order — `group_logical_sections` sorts fragments by
        # part number, so this reassembles identically to the full-rebuild path
        # even though these rows were read `ORDER BY rowid`.
        reembed_groups.append((cls, group))

    if reembed_groups:
        model = make_embedder(
            providers=_embedder_providers(), model_id=effective_embedder,
        )
        try:
            texts = [
                "\n\n".join((c.get('content') or '') for c in group)
                for _cls, group in reembed_groups
            ]
            for (cls, _group), emb in zip(
                reembed_groups,
                model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=1),
                strict=False,
            ):
                labeled_vectors.setdefault(cls, []).append(
                    np.asarray(emb, dtype=np.float64)
                )
        finally:
            del model

    # ≥2 routable classes required — a single centroid has no runner-up to
    # discriminate against (matches the full-rebuild minimum). Below it, return
    # None so the caller clears the meta rather than leaving stale centroids.
    if len(labeled_vectors) < 2:
        return None
    return _fc.build_prototypes_from_vectors(
        labeled_vectors, embedder_model=effective_embedder,
    )


def _reclassify_non_deterministic_against_prototypes(
    conn, config: Config, prototypes,
) -> bool:
    """Re-stamp every classifier-derived chunk in the WHOLE index against a
    freshly recomputed prototype set, so the corpus's facet columns end up
    identical to a full rebuild of the same final corpus.

    Called on the delta path only when the deterministic-exemplar set moved
    (which recomputes the centroids). New centroids can flip a classified chunk
    to a different class or to abstain, AND can make a previously-abstained
    chunk newly classify — so the re-stamp set is everything that is NOT
    deterministic: `content_type IS NULL OR facet_confidence IS NOT NULL`.
    Deterministic chunks (`content_type IS NOT NULL AND facet_confidence IS
    NULL`) are authoritative and never touched here. `prototypes=None` (the
    final corpus dropped below the 2-class minimum) is a valid input: every
    non-deterministic section then abstains to NULL, matching a full rebuild
    that built no centroids.

    Reuses the ingest classify pass (`_classify_and_stamp_facets`, build=False)
    over the reconstructed sections rather than hand-rolling the classify loop,
    so the delta and the full rebuild route through identical logic. Single-
    chunk sections reuse their stored index vector; only a multi-part non-
    deterministic section pays a re-embed (the embedder loads lazily inside
    `_facet_section_vectors`, and only when such a section is present).

    Returns True if any chunk's facet-FILTER columns (content_type /
    lifecycle_state / authority) moved — the caller folds this into the
    `facets_restamped` cache-invalidation signal so the live searcher's
    facet-rowid cache is dropped for EVERY re-classified row, not just the
    edited file's. Must run inside the delta transaction, before the freshness
    watermark bumps, so the index is never marked fresh while stale.
    """
    rows = conn.execute(
        "SELECT id, source, source_path, section_path, content, "
        "content_type, lifecycle_state, authority, facet_confidence, "
        "action_vector, corpus_date, record_kind, record_kind_confidence "
        "FROM chunks "
        "WHERE content_type IS NULL OR facet_confidence IS NOT NULL "
        "ORDER BY rowid"
    ).fetchall()
    if not rows:
        return False

    # Snapshot the old columns BEFORE classify mutates the chunk dicts in place,
    # so the change comparison below is against the pre-reclassify state.
    old_by_id = {
        r['id']: (
            r['content_type'], r['lifecycle_state'], r['authority'],
            r['facet_confidence'], r['action_vector'], r['corpus_date'],
        )
        for r in rows
    }
    # The delta does not re-classify the orthogonal record_kind axis; it carries
    # the stored record_kind back into the update. A DETERMINISTIC seed
    # (record_kind_confidence IS NULL) is authoritative and always carried
    # unchanged. An EMBEDDING-derived record_kind (confidence IS NOT NULL) is kept
    # only while the freshly re-classified content_type still satisfies the
    # pollution gate (None or experiential); if the re-classify flips it to a
    # confident decision/rule, a full rebuild would leave record_kind NULL, so it
    # is dropped here to match (see the carry-back below). Newly classifying a
    # previously-NULL record_kind on delta — the opposite direction — is deferred
    # to the delta-durability pass: an empty set on a log-seeded corpus, where the
    # deterministic seed covers every log chunk.
    rk_by_id = {
        r['id']: (r['record_kind'], r['record_kind_confidence']) for r in rows
    }
    chunk_dicts = [
        {
            'id': r['id'],
            'source': r['source'],
            'source_path': r['source_path'],
            'section_path': r['section_path'],
            'content': r['content'],
        }
        for r in rows
    ]

    # Supply stored single-chunk vectors so the classify pass only re-embeds a
    # genuine multi-part section (matches the full-rebuild representation while
    # paying the embedder cost solely for split sections). emb_by_id is keyed by
    # chunk_id exactly as `_classify_and_stamp_facets` / `_facet_section_vectors`
    # expect; a missing key (multi-part) falls through to the re-embed branch.
    emb_by_id: dict[str, list[float]] = {}
    if prototypes is not None:
        stored_vecs = _read_existing_embeddings(
            conn,
            embedder_model=config.embedder_model,
            embed_dim=storage.infer_embed_dim(config.embedder_model),
        )
        for c in chunk_dicts:
            v = stored_vecs.get(c['id'])
            if v is not None:
                emb_by_id[c['id']] = v

    _classify_and_stamp_facets(
        config, chunk_dicts, emb_by_id, build=False, prototypes=prototypes,
    )

    from daecore.retrieval import facet_classifier as _fc
    now_epoch = int(time.time())
    filter_moved = False
    for c in chunk_dicts:
        cid = c['id']
        new_cols = (
            c.get('content_type'), c.get('lifecycle_state'), c.get('authority'),
            c.get('facet_confidence'), c.get('action_vector'), c.get('corpus_date'),
        )
        if new_cols == old_by_id[cid]:
            continue
        # Drop an embedding-derived record_kind whose content_type just
        # re-classified out of the pollution gate (a full rebuild would leave it
        # NULL); a deterministic seed survives.
        record_kind, record_kind_confidence = _fc.carried_record_kind(
            *rk_by_id[cid], c.get('content_type'),
        )
        storage.update_chunk_facets(
            conn,
            cid,
            content_type=c.get('content_type'),
            lifecycle_state=c.get('lifecycle_state'),
            authority=c.get('authority'),
            facet_confidence=c.get('facet_confidence'),
            action_vector=c.get('action_vector'),
            corpus_date=c.get('corpus_date'),
            record_kind=record_kind,
            record_kind_confidence=record_kind_confidence,
            now_epoch=now_epoch,
        )
        old_filters = old_by_id[cid][:3]
        if new_cols[:3] != old_filters:
            filter_moved = True
    return filter_moved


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


def _indexed_source_paths(config: Config) -> set[str]:
    """Source paths currently present in the SQLite index."""

    conn = storage.open_db(str(config.index_path))
    try:
        rows = conn.execute(
            "SELECT DISTINCT source_path FROM chunks "
            "WHERE source_path IS NOT NULL AND source_path <> ''"
        ).fetchall()
        return {str(row['source_path']) for row in rows}
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _source_path_to_abs(config: Config, source_path: str) -> Path:
    stored = Path(source_path)
    if stored.is_absolute():
        return stored
    return Path(config.repo_root) / stored


def _incremental_fallback_reason(config: Config) -> str | None:
    """Return why incremental refresh is unsafe, or None when safe."""

    p = Path(config.index_path)
    if not p.exists():
        return 'missing_index'

    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)
    conn = None
    try:
        conn = storage.open_db(str(config.index_path))
        storage.verify_schema(
            conn,
            embed_dim=effective_dim,
            embedder_model=effective_embedder,
        )
        stored_config_hash = storage.get_meta(conn, 'config_hash')
    except (storage.SchemaMismatchError, storage.EmbedderMismatchError) as exc:
        return f'schema_or_embedder_drift:{type(exc).__name__}'
    except Exception as exc:  # noqa: BLE001
        return f'unreadable_index:{type(exc).__name__}'
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    current_hash = config.index_signature()
    if stored_config_hash != current_hash:
        return 'config_hash_changed'
    return None


def _chunk_count_for_index(config: Config) -> int:
    conn = storage.open_db(str(config.index_path))
    try:
        return storage.get_chunk_count(conn)
    finally:
        try:
            conn.close()
        except Exception:
            pass


def build_index_incremental(config: Config) -> dict:
    """Apply source-file deltas against the existing index.

    This is the CLI-facing incremental refresh planner. It only runs when
    the on-disk index was built under the current schema, embedder, and
    config signature. Unsafe cases fall back to `build_index`, which keeps
    the existing snapshot/restore guardrails.
    """

    started = time.perf_counter()
    fallback_reason = _incremental_fallback_reason(config)
    if fallback_reason is not None:
        result = build_index(config)
        result.setdefault('mode', 'full')
        result['fallback_reason'] = fallback_reason
        return result

    current_sources = _current_source_file_map(config)
    indexed_sources = _indexed_source_paths(config)

    changed: dict[str, Path] = {}
    for src in files_modified_since_indexed(config):
        try:
            source_path = normalize_source_path(src, config.repo_root)
        except OSError:
            continue
        if source_path in current_sources:
            changed[source_path] = current_sources[source_path]

    for source_path in sorted(set(current_sources) - indexed_sources):
        changed[source_path] = current_sources[source_path]

    deleted = sorted(indexed_sources - set(current_sources))

    inserted_count = 0
    deleted_count = 0
    unchanged_count = 0
    updated_files = 0
    unchanged_files = 0
    deleted_files = 0
    actions: list[dict] = []
    chunk_count = _chunk_count_for_index(config)

    for source_path in sorted(changed):
        result = delta_update_for_file(
            config, changed[source_path], bump_watermark=False,
        )
        actions.append(result)
        if result.get('action') == 'no_index':
            full = build_index(config)
            full.setdefault('mode', 'full')
            full['fallback_reason'] = 'index_disappeared'
            return full
        if result.get('action') in {'created', 'modified'}:
            updated_files += 1
        elif result.get('action') == 'no_chunks':
            unchanged_files += 1
        inserted_count += int(result.get('inserted', 0) or 0)
        deleted_count += int(result.get('deleted', 0) or 0)
        unchanged_count += int(result.get('unchanged', 0) or 0)
        chunk_count = int(result.get('chunk_count', chunk_count) or chunk_count)

    for source_path in deleted:
        result = delta_update_for_file(
            config, _source_path_to_abs(config, source_path), bump_watermark=False,
        )
        actions.append(result)
        if result.get('action') == 'deleted':
            deleted_files += 1
        deleted_count += int(result.get('deleted', 0) or 0)
        unchanged_count += int(result.get('unchanged', 0) or 0)
        chunk_count = int(result.get('chunk_count', chunk_count) or chunk_count)

    if not changed and not deleted:
        chunk_count = _chunk_count_for_index(config)
    else:
        # All per-file deltas committed with the watermark deferred. Advance
        # it once now, after BOTH the changed and deleted loops succeeded —
        # any mid-batch raise propagates out of this function before reaching
        # here, leaving the old watermark so the retry re-discovers every
        # still-modified file. A touched-but-unchanged file took the
        # `no_chunks` path (no chunk writes) yet still counts as processed
        # here, so its mtime is covered by this bump and it is not
        # re-discovered on every subsequent refresh.
        _bump_index_watermark(config)

    duration_ms = (time.perf_counter() - started) * 1000
    _record_last_index_duration(str(config.index_path), duration_ms)

    embedded_count = inserted_count
    cached_count = max(chunk_count - embedded_count, 0)
    return {
        'mode': 'incremental',
        'chunk_count': chunk_count,
        'cached': cached_count,
        'embedded': embedded_count,
        'inserted': inserted_count,
        'deleted': deleted_count,
        'unchanged': unchanged_count,
        'updated_files': updated_files,
        'unchanged_files': unchanged_files,
        'deleted_files': deleted_files,
        'actions': actions,
        LAST_INDEX_DURATION_MS_META: duration_ms,
    }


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
    re-discover every still-modified file (the chunk/facet/prototype writes
    still commit per file regardless — only the watermark is deferred).

    Caller responsibility:
      - Hold `_rebuild_lock` to serialize against full rebuilds.
      - Result-cache invalidation is the caller's concern (see
        server._apply_delta_event).
    """
    abs_path = Path(abs_path)
    repo_root = Path(config.repo_root)
    file_exists = abs_path.exists() and abs_path.is_file()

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
    # before insert (see the dedup block in `_build_index_core`). A parser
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
            )
            if _cid in _seen_ids:
                continue
            _seen_ids.add(_cid)
            _deduped.append(_c)
        parsed_chunks = _deduped

    new_ids = [
        storage.chunk_id(
            c['content'], c.get('source_path', ''), c.get('section_path'),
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
        # Old DETERMINISTIC content_type per chunk (a routable content_type with
        # NULL facet_confidence). These chunks were facet-prototype exemplars;
        # tracking them lets the delta detect when its diff changes the
        # corpus-wide exemplar set and so must recompute the prototype centroids
        # (see the prototype-recompute trigger below).
        from daecore.retrieval.facet_classifier import (
            ROUTABLE_CLASSES as _ROUTABLE_CLASSES,
        )
        old_exemplar_type = {
            r['id']: r['content_type']
            for r in rows
            if r['content_type'] in _ROUTABLE_CLASSES
            and r['facet_confidence'] is None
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
            model = make_embedder(providers=providers, model_id=effective_embedder)
            texts = [c['content'] for c in to_insert]
            insert_ids = [
                storage.chunk_id(
                    c['content'], c.get('source_path', ''), c.get('section_path'),
                )
                for c in to_insert
            ]
            for cid, emb in zip(insert_ids, model.embed(texts, batch_size=EMBED_BATCH_SIZE, parallel=1), strict=False):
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
        # Deterministic facets always apply; embedding routing reuses the
        # per-corpus prototypes stored in THIS index's meta, so they are always
        # consistent with the live corpus (no separate sidecar that could
        # describe a non-live build). An index predating the facet build has no
        # prototypes -> routed facets stay NULL until the next full rebuild
        # reconciles them (graceful).
        #
        # Unchanged chunks reuse their stored vectors (read from the index, NOT
        # re-embedded): a frontmatter edit must never pay the embedding cost.
        # Supplying them keeps the prototype branch of _facet_section_vectors
        # off the re-embed path. emb_by_id is keyed by chunk_id, matching how
        # both new_embeddings and the stored-vector cache key their entries.
        unchanged_facet_ids: set[str] = set()
        facets_restamped = False
        if file_exists and parsed_chunks:
            from daecore.retrieval import facet_classifier as _facet
            _delta_protos = None
            try:
                _proto_json = storage.get_meta(conn, 'facet_prototypes')
                if _proto_json:
                    _delta_protos = _facet.loads_prototypes(_proto_json)
            except (ValueError, KeyError):
                _delta_protos = None

            emb_by_id: dict[str, list[float]] = dict(new_embeddings)
            if unchanged and _delta_protos is not None:
                stored_vecs = _read_existing_embeddings(
                    conn,
                    embedder_model=effective_embedder,
                    embed_dim=storage.infer_embed_dim(effective_embedder),
                )
                for cid in unchanged:
                    if cid in stored_vecs:
                        emb_by_id[cid] = stored_vecs[cid]

            _classify_and_stamp_facets(
                config, parsed_chunks, emb_by_id,
                build=False, prototypes=_delta_protos,
            )
            unchanged_facet_ids = unchanged

        # Decide whether this delta changes the corpus-wide DETERMINISTIC
        # exemplar set — the only thing the facet prototypes are built from.
        # The full rebuild reconciles prototypes, but a delta marks the index
        # fresh and so suppresses that rebuild; without recomputing here, an
        # insert/delete of a deterministically-typed section (or a frontmatter
        # `type:` transition on an unchanged one) would leave the stored
        # centroids describing the OLD corpus -> unbounded drift.
        #
        # A chunk is a deterministic exemplar iff its content_type is routable
        # AND facet_confidence is NULL (embedding-classified chunks carry a
        # cosine and must never feed their own prototypes — that is circular).
        # `parsed_chunks` were just stamped in place above, so their freshly
        # resolved facets are read here.
        new_exemplar_type: dict[str, str] = {}
        for c, cid in zip(parsed_chunks, new_ids, strict=True):
            if (
                c.get('content_type') in _ROUTABLE_CLASSES
                and c.get('facet_confidence') is None
            ):
                new_exemplar_type[cid] = c['content_type']
        deleted_exemplar = bool(to_delete & old_exemplar_type.keys())
        inserted_exemplar = any(cid in new_exemplar_type for cid in new_id_set - existing_id_set)
        # An unchanged chunk whose deterministic content_type appeared,
        # disappeared, or moved (e.g. frontmatter `type:` flip) shifts the set.
        unchanged_exemplar_moved = any(
            old_exemplar_type.get(cid) != new_exemplar_type.get(cid)
            for cid in unchanged
        )
        exemplar_set_changed = (
            deleted_exemplar or inserted_exemplar or unchanged_exemplar_moved
        )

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
                cur.execute(
                    'DELETE FROM chunk_references WHERE dst_source_path = ?',
                    (source_path_str,),
                )

            now_epoch = int(time.time())
            for chunk in to_insert:
                cid = storage.chunk_id(
                    chunk['content'],
                    chunk.get('source_path', ''),
                    chunk.get('section_path'),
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
                        lifecycle_state=c.get('lifecycle_state'),
                        authority=c.get('authority'),
                        facet_confidence=c.get('facet_confidence'),
                        action_vector=c.get('action_vector'),
                        corpus_date=c.get('corpus_date'),
                        record_kind=c.get('record_kind'),
                        record_kind_confidence=c.get('record_kind_confidence'),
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

            # Auto-repair the facet prototypes when this delta changed the
            # deterministic-exemplar set. The inserts/deletes/restamps above are
            # already visible on this connection, so the recompute reads the
            # FINAL corpus state and rebuilds centroids in the same
            # representation as the full rebuild. Persisted here — inside the
            # transaction, before the watermark bump — so the index is never
            # marked fresh while the centroids describe a stale corpus. When the
            # final corpus has <2 routable classes the recompute returns None;
            # the meta is overwritten with '' so a now-stale centroid set is
            # cleared rather than left to mis-route (mirrors the full rebuild).
            if exemplar_set_changed:
                from daecore.retrieval.facet_classifier import (
                    dumps_prototypes as _dumps_prototypes,
                )
                _recomputed = recompute_prototypes_from_index(conn, config)
                storage.set_meta(
                    conn, 'facet_prototypes',
                    _dumps_prototypes(_recomputed) if _recomputed is not None else '',
                )
                # Re-stamping the centroids alone is not enough: the edited
                # file's chunks were just stamped with the OLD prototypes, and
                # every OTHER file's classifier-derived chunk still carries a
                # label from the pre-recompute centroids. Re-classify the whole
                # corpus's non-deterministic chunks against the NEW prototypes
                # so the delta's facet columns match a full rebuild exactly.
                # `_recomputed` may be None (corpus fell below 2 routable
                # classes) — pass it through so those rows abstain, mirroring a
                # full rebuild that builds no centroids. A FILTER-column move on
                # any re-classified row (including other files') must invalidate
                # the searcher's facet-rowid cache, so fold it into the signal.
                if _reclassify_non_deterministic_against_prototypes(
                    conn, config, _recomputed,
                ):
                    facets_restamped = True

            # Bump freshness watermarks so `_index_is_stale` doesn't
            # flag the index for rebuild on next process start. Preserve
            # `config_hash` — only changes when the config itself does.
            # Deferred (bump_watermark=False) for batch callers: bumping
            # here per file would mark the index fresh PAST a later file's
            # mtime, so if that file then fails the restart sweep skips it
            # while the index looks current. The chunk/facet/prototype
            # writes above still commit per file — only the watermark waits
            # for the whole batch to succeed.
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

    Cache is invalidated (returned empty) if the stored embedder model or
    dim doesn't match the current one — old vectors aren't comparable.

    Explicit `embedder_model` / `embed_dim` parameters honor
    `Config.embedder_model`. Defaults to env-time constants when no
    Config is threaded through (rare).
    """
    import numpy as np
    eff_model = embedder_model or storage.EMBED_MODEL
    eff_dim = embed_dim if embed_dim is not None else storage.EMBED_DIM
    try:
        old_model = storage.get_meta(conn, 'embedder_model')
        old_dim = storage.get_meta(conn, 'embedder_dim')
    except Exception:
        return {}
    if old_model != eff_model or old_dim != str(eff_dim):
        if old_model is not None:
            print(
                f"  cache invalidated: {old_model}/{old_dim} -> "
                f"{eff_model}/{eff_dim}",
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


def build_index(config: Config) -> dict:
    """Parse, embed, and write to SQLite with content-hash caching.

    Atomicity: snapshots the existing index to `<db>.bak` before the
    destructive `reset_corpus` / `init_schema` sequence. On any failure
    (model load, embed, write) the snapshot is restored, preserving the
    user's working index. On success the snapshot is discarded.

    Empty-rebuild guard: if `_collect_chunks` returns zero chunks AND an
    existing non-empty index is on disk, the rebuild is refused before
    anything destructive runs. Without this guard a typo'd source path
    or a too-restrictive glob would silently replace a working index
    with an empty one. Override with `DAECORE_ALLOW_EMPTY_REBUILD=1`.

    Scanner-unavailable guard: if the injection scanner cannot be imported
    and auto-parser sources are present, ScannerUnavailableError is raised
    before any destructive operation runs. Override with
    `DAECORE_ALLOW_EMPTY_REBUILD=1` to build using only non-auto-parser
    sources (explicit opt-out for testing or known-broken environments).

    Performance contract:
      - Cold rebuild: re-embeds every chunk in batches of EMBED_BATCH_SIZE.
        Bounded RAM, monotonic SQLite writes.
      - Warm rebuild: chunks whose id already produced an embedding under
        the same EMBED_MODEL/EMBED_DIM are reused verbatim.
    """
    started = time.perf_counter()
    db_path = str(config.index_path)
    try:
        raw = _collect_chunks(config)
    except ScannerUnavailableError:
        if bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD')):
            # User explicitly opted into proceeding without scannable content.
            # Collect only non-auto-parser sources to avoid admitting
            # unscanned chunks while still building a partial index.
            raw = _collect_chunks_no_auto(config)
        else:
            raise
    # Single shared enrichment seam — runs induction (full-corpus
    # pattern mining + sidecar emit) and the LoRA prose-span classifier.
    # The delta path uses the same helper with `full_corpus=False` so
    # an edited file gets the same per-chunk metadata as a rebuild.
    raw = _enrich_chunks_after_parse(config, raw, full_corpus=True)

    existing_populated = _existing_index_is_populated(db_path)
    backup_path = _maybe_snapshot_existing_index(db_path)

    # Empty-rebuild guard: if an existing populated index is on disk
    # AND the rebuild would produce zero chunks, refuse before doing anything
    # destructive. Decoupled from snapshot success: snapshot can fail
    # (disk full, EBUSY) while the existing index is still populated;
    # in that case the wipe still MUST be refused.
    allow_empty = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    if not raw and existing_populated and not allow_empty:
        if backup_path is not None:
            try:
                backup_path.unlink()
            except OSError:
                pass
        raise EmptyRebuildError(
            "0 chunks parsed from your sources, but the existing index "
            "is non-empty. Refusing to wipe a working index. "
            "Likely causes: a typo in a `[[sources]].path`, a too-"
            "restrictive `glob`, or a moved file. Run `daecore stats` "
            "and check `[[sources]]` in your daecore.toml. To force the "
            "wipe (e.g. you actually want to clear the index), set "
            "DAECORE_ALLOW_EMPTY_REBUILD=1."
        )

    try:
        result = _build_index_core(config, raw, db_path)
    except Exception:
        if backup_path is not None:
            _restore_index_snapshot(db_path, backup_path)
        raise

    duration_ms = (time.perf_counter() - started) * 1000
    result[LAST_INDEX_DURATION_MS_META] = duration_ms
    _record_last_index_duration(db_path, duration_ms)

    # Success: discard the snapshot. (The earlier try/except/else shape
    # never reached `else` because the return in `try` short-circuits it.)
    if backup_path is not None:
        try:
            backup_path.unlink()
        except OSError:
            pass
    return result


def build_index_into(config: Config, dest_path: str) -> dict:
    """Build a fresh index at `dest_path`, reusing embeddings from
    `config.index_path` (the live index) via the content-hash cache.

    No snapshot/restore — caller manages atomicity (typical use:
    background rebuild + `os.replace(dest_path, config.index_path)`
    once the live searcher has released its handle).

    The empty-rebuild guard does NOT apply here: caller decides whether
    to swap in an empty index. Out-of-place builds are typically used
    by the warmup path which has separate skip-rebuild semantics.

    Raises ScannerUnavailableError when an auto-parser source is present
    and the scanner is unavailable. DAECORE_ALLOW_EMPTY_REBUILD is NOT
    consulted here — the warmup orchestrator is the right place to decide
    whether to fall back. Out-of-place builds have separate semantics and
    the user should not be silently warmed with an unscanned bundle.
    """
    started = time.perf_counter()
    raw = _collect_chunks(config)
    raw = _enrich_chunks_after_parse(config, raw, full_corpus=True)
    result = _build_index_core(
        config, raw, dest_path,
        cache_source_path=str(config.index_path),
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
    """Copy db_path to db_path.bak if the existing index has chunks.

    Returns the backup path on success, None when nothing to snapshot
    (file missing, empty, or unreadable). Best-effort: a snapshot failure
    falls back to "no safety net" rather than blocking the rebuild.
    """
    import shutil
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
    try:
        shutil.copy2(p, backup_path)
    except OSError as e:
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

    On Windows the destination may be locked if the conn wasn't closed
    cleanly; in that case the .bak survives and the user is told to
    move it back manually.
    """
    import shutil
    p = Path(db_path)
    try:
        if p.exists():
            p.unlink()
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


def _build_index_core(
    config: Config,
    raw: list[dict],
    db_path: str,
    cache_source_path: str | None = None,
) -> dict:
    """Destructive build body. Caller wraps for atomicity (see build_index).

    `cache_source_path`: when set and != db_path, read the warm-rebuild
    embedding cache from that path instead of `db_path`. Used by
    `build_index_into` for the atomic-swap pattern — db_path is a fresh
    temp file and the cache lives in the live index.

    Owns the SQLite connection lifecycle so the file is closed before
    `_restore_index_snapshot` may need to overwrite it on Windows.
    """
    # Resolve effective model/dim from Config (env > toml > default).
    effective_embedder = config.embedder_model
    effective_dim = storage.infer_embed_dim(effective_embedder)

    pre_cache: dict[str, list[float]] = {}
    out_of_place = (
        cache_source_path is not None and cache_source_path != db_path
    )
    if out_of_place and Path(cache_source_path).exists():
        cache_conn = storage.open_db(cache_source_path)
        try:
            pre_cache = _read_existing_embeddings(
                cache_conn,
                embedder_model=effective_embedder,
                embed_dim=effective_dim,
            )
        finally:
            try:
                cache_conn.close()
            except Exception:
                pass

    conn = storage.open_db(db_path)
    try:
        storage.init_schema(conn, embed_dim=effective_dim)
        if out_of_place:
            # db_path is a fresh temp file; cache came from elsewhere.
            cache = pre_cache
        else:
            # In-place: read cache from the same conn, then reset.
            cache = _read_existing_embeddings(
                conn, embedder_model=effective_embedder, embed_dim=effective_dim,
            )
            storage.reset_corpus(conn)
            storage.init_schema(conn, embed_dim=effective_dim)

        if not raw:
            # `reset_corpus` wiped the chunks but NOT daecore_meta, so any
            # prototypes from a prior populated build survive in an index that
            # now holds zero chunks. The populated path below always
            # (over)writes `facet_prototypes`; this early return skips it, so a
            # later delta would load centroids describing a corpus that no
            # longer exists. Clear them explicitly (and commit — set_meta does
            # not self-commit and this return is outside the populated path's
            # transaction) so an empty index carries no centroids.
            storage.set_meta(conn, 'facet_prototypes', '')
            conn.commit()
            return {'chunk_count': 0, 'cached': 0, 'embedded': 0, 'references': 0}

        chunk_ids = [
            storage.chunk_id(c['content'], c.get('source_path', ''), c.get('section_path'))
            for c in raw
        ]

        # Dedupe by chunk_id: two bullets with identical content + path + section
        # collapse to one chunk. Without this the second insert hits the FTS5/vec0
        # rowid uniqueness constraint. First-write-wins matches the live indexer's
        # ON CONFLICT(id) DO UPDATE semantics on the chunks table.
        seen: set[str] = set()
        deduped_raw: list[dict] = []
        deduped_ids: list[str] = []
        for chunk, cid in zip(raw, chunk_ids, strict=True):
            if cid in seen:
                continue
            seen.add(cid)
            deduped_raw.append(chunk)
            deduped_ids.append(cid)
        if len(deduped_raw) != len(raw):
            print(
                f"  dedup: dropped {len(raw) - len(deduped_raw)} duplicate "
                f"chunk(s) (same content+path+section)",
                file=sys.stderr,
            )
        raw = deduped_raw
        chunk_ids = deduped_ids

        needs_embed_idx = [i for i, cid in enumerate(chunk_ids) if cid not in cache]
        cached_count = len(raw) - len(needs_embed_idx)
        print(
            f"  chunks: {len(raw)}; cached: {cached_count}; re-embedding: "
            f"{len(needs_embed_idx)} (batch_size={EMBED_BATCH_SIZE})",
            file=sys.stderr,
        )

        new_embeddings: dict[str, list[float]] = {}
        if needs_embed_idx:
            providers = _embedder_providers()
            if providers:
                print(f"  embedder providers: {providers}", file=sys.stderr)
            model = make_embedder(providers=providers, model_id=effective_embedder)
            texts_to_embed = [raw[i]['content'] for i in needs_embed_idx]
            emb_iter = model.embed(texts_to_embed, batch_size=EMBED_BATCH_SIZE, parallel=1)
            for idx_into_needs, emb in enumerate(emb_iter):
                i = needs_embed_idx[idx_into_needs]
                new_embeddings[chunk_ids[i]] = emb.tolist()
            del model

        # Stamp facet columns before the insert so insert_chunk persists them.
        # Reuses the vectors just embedded/cached (single-chunk sections cost
        # nothing; only multi-part sections re-embed). Builds per-corpus
        # prototypes internally to embedding-classify the unlabeled sections of
        # THIS pass; the centroids persisted for future deltas are re-derived
        # from the inserted chunks below via `recompute_prototypes_from_index`.
        emb_by_id = {
            cid: (cache.get(cid) or new_embeddings.get(cid)) for cid in chunk_ids
        }
        _classify_and_stamp_facets(config, raw, emb_by_id, build=True)

        now_epoch = int(time.time())
        # Sub-second timestamp + per-rebuild UUID so the UI's
        # `index_signature` can distinguish back-to-back refreshes.
        # Whole-second `indexed_at` is kept for legacy callers
        # (chunks.updated_at, _index_is_stale's mtime comparison) since
        # those expect epoch seconds.
        from uuid import uuid4 as _uuid4
        now_micro = repr(time.time())
        rebuild_nonce = _uuid4().hex
        cur = conn.cursor()
        cur.execute('BEGIN')
        try:
            for chunk, cid in zip(raw, chunk_ids, strict=True):
                emb = cache.get(cid) or new_embeddings[cid]
                storage.insert_chunk(
                    conn, chunk=chunk, embedding=emb, now_epoch=now_epoch,
                )
            storage.set_meta(conn, 'embedder_model', effective_embedder)
            storage.set_meta(conn, 'embedder_dim', str(effective_dim))
            storage.set_meta(conn, 'indexed_at', str(now_epoch))
            storage.set_meta(conn, 'indexed_at_micro', now_micro)
            storage.set_meta(conn, 'rebuild_nonce', rebuild_nonce)
            # Facet prototypes live in the index meta so they commit + swap
            # atomically with the corpus they describe (no sidecar to drift if
            # a build aborts or a swap fails). Always (over)written — empty when
            # a rebuild drops below the 2-class minimum — because `reset_corpus`
            # wipes chunks but NOT daecore_meta, so a stale value would otherwise
            # survive an in-place reindex. The delta path reads it back.
            #
            # Recompute from the just-inserted chunks via the SAME function the
            # delta path uses, so a full rebuild and a auto-repairing delta of the
            # identical corpus produce byte-identical centroids (no representation
            # drift between the two write paths). `_classify_and_stamp_facets`
            # already built equivalent prototypes for THIS pass's
            # embedding-classification of unlabeled sections; this re-derivation
            # only governs what is persisted for future deltas.
            from daecore.retrieval.facet_classifier import dumps_prototypes
            persisted_prototypes = recompute_prototypes_from_index(conn, config)
            storage.set_meta(
                conn, 'facet_prototypes',
                dumps_prototypes(persisted_prototypes)
                if persisted_prototypes is not None else '',
            )
            # Record the config signature so `_index_is_stale` can
            # invalidate when daecore.toml changes (sources, parsers,
            # embedder_model, graph patterns).
            storage.set_meta(conn, 'config_hash', config.index_signature())
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        n_refs = _populate_references(conn, raw, chunk_ids, config)

        n = storage.get_chunk_count(conn)
        return {
            'chunk_count': n,
            'cached': cached_count,
            'embedded': len(needs_embed_idx),
            'references': n_refs,
        }
    finally:
        try:
            conn.close()
        except Exception:
            pass


def _populate_references(conn, raw_chunks, chunk_ids, config: Config) -> int:
    """Build the reference registry, extract refs per chunk, bulk-insert."""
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
    cur = conn.cursor()
    cur.execute('BEGIN')
    try:
        for chunk, cid in zip(raw_chunks, chunk_ids, strict=True):
            refs = graph_extract.extract_references(
                chunk['content'], registry, compiled,
            )
            own_path = chunk.get('source_path') or ''
            refs = [(d, t, c) for d, t, c in refs if d != own_path]
            n_inserted += storage.insert_references(conn, cid, refs)
        conn.commit()
    except Exception:
        conn.rollback()
        raise

    print(f"  chunk_references rows: {n_inserted} edges inserted", file=sys.stderr)
    return n_inserted
