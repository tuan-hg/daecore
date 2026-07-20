"""Workspace source-set resolution for indexing.

Resolves each registered workspace's indexing Config: loads a declared
`daecore.toml` when present, autodetects sources via the corpus-admission
cascade when absent, merges the two-lane hybrid discovery sweep
(`[discovery] cascade`), applies `.daecoreignore` precedence over declared
sources, and persists/reads the per-workspace source manifest that lets
hot paths (recall tools, watcher) reuse the build-pinned source set
without re-running discovery.

Embedder access and build-pipeline helpers resolve through
`daecore.retrieval.indexer` at call time, so a monkeypatched
`indexer.<name>` is honored regardless of which module hosts the caller.
"""
from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from pathlib import Path

from daecore import storage
from daecore.config import Config
from daecore.parsers import expand_paths
from daecore.storage.index_generations import index_exists
from daecore.term import task as _term_task


def _autodetect_workspace_config(
    root: Path, *, embedder_model: str | None = None, embed_for_admission: bool = False,
    scope_label: str | None = None, persistent_admission_cache: bool = True,
    embed_lease=None,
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
    from daecore.retrieval import indexer as _ix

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
    #
    # On the index-build path a shared `embed_lease` collapses this per-workspace
    # memo into the ONE build-local embedder session the pipeline embed pass also
    # uses, so admission and embed never hold two sessions at once (residency).
    _model_holder: list = []

    def _embed_fn(texts: list[str]):
        if embed_lease is not None:
            return list(embed_lease.embed(texts, batch_size=_ix.EMBED_BATCH_SIZE))
        if not _model_holder:
            _model_holder.append(_ix.make_embedder(
                providers=_ix._embedder_providers(),
                model_id=embedder_model or storage.EMBED_MODEL,
            ))
        model = _model_holder[0]
        return list(model.embed(texts, batch_size=_ix.EMBED_BATCH_SIZE, parallel=None))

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
                    embedder_fingerprint=(
                        embedder_model or storage.EMBED_MODEL
                        if persistent_admission_cache else None
                    ),
                    capture_content_snapshot=True,
                )
        else:
            report = _admission.classify_workspace(
                root, embed_fn=None,
                embedder_fingerprint=embedder_model or storage.EMBED_MODEL,
            )
        snapshot_store = report.content_snapshot_store
        if not embed_for_admission and snapshot_store is not None:
            snapshot_store.close()
            snapshot_store = None
        data = _admission.build_config_data(report)
        import dataclasses
        resolved = dataclasses.replace(
            _loader._build_config(data, None, root),
            discovery_inventory=report.discovery_inventory,
            discovery_snapshot_required=embed_for_admission,
            discovery_content_snapshot_store=snapshot_store,
        )
        return _ix._freeze_build_source_plan(resolved)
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
    (registered but never built, or a pre-update index), an absent/unreadable
    index, an empty source set, or a deserialize error. The fallback is the
    load-bearing contract: a manifest miss must never break recall registration.
    """
    try:
        if not index_exists(index_path):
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
    persistent_admission_cache: bool = True,
    embed_lease=None,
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
    from daecore.retrieval import indexer as _ix

    _model_holder: list = []

    def _embed_fn(texts: list[str]):
        if embed_lease is not None:
            return list(embed_lease.embed(texts, batch_size=_ix.EMBED_BATCH_SIZE))
        if not _model_holder:
            _model_holder.append(_ix.make_embedder(
                providers=_ix._embedder_providers(),
                model_id=embedder_model or storage.EMBED_MODEL,
            ))
        model = _model_holder[0]
        return list(model.embed(texts, batch_size=_ix.EMBED_BATCH_SIZE, parallel=None))

    fingerprint = (
        embedder_model or storage.EMBED_MODEL
        if persistent_admission_cache else None
    )
    try:
        if embed_for_admission:
            with _term_task(
                f'discovery lane: sweeping repo remainder ({scope_label or root.name})',
                stream=sys.stderr,
            ):
                return _admission.classify_workspace(
                    root, embed_fn=_embed_fn, roots=roots, overrides=overrides,
                    embedder_fingerprint=fingerprint,
                    capture_content_snapshot=True,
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
    persistent_admission_cache: bool = True,
    embed_lease=None,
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
    from daecore.retrieval import indexer as _ix

    try:
        cfg = _declared_lane_suppressed_by_ignore(cfg)

        report = _discovery_lane_report(
            cfg.repo_root, embedder_model=embedder_model,
            embed_for_admission=embed_for_admission, scope_label=scope_label,
            roots=cfg.roots, overrides=cfg.overrides,
            persistent_admission_cache=persistent_admission_cache,
            embed_lease=embed_lease,
        )
        if report is None:
            return cfg
        snapshot_store = report.content_snapshot_store
        if not embed_for_admission and snapshot_store is not None:
            snapshot_store.close()
            snapshot_store = None
        cfg = dataclasses.replace(
            cfg,
            discovery_inventory=report.discovery_inventory,
            discovery_snapshot_required=embed_for_admission,
            discovery_content_snapshot_store=snapshot_store,
        )
        if not report.admitted:
            return cfg

        declared_paths = set(_ix._collect_source_files(cfg))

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
    persistent_admission_cache: bool = True,
    embed_lease=None,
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
    from daecore.retrieval import indexer as _ix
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
        return _ix._autodetect_workspace_config(
            root, embedder_model=embedder_model, embed_for_admission=embed_for_admission,
            scope_label=scope_label,
            persistent_admission_cache=persistent_admission_cache,
            embed_lease=embed_lease,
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
                # takes this branch. A manifest MISS (cold index / pre-update)
                # falls here too — today's behavior exactly, no regression.
                cfg = _merge_discovery_lane(
                    cfg, embedder_model=embedder_model,
                    embed_for_admission=embed_for_admission,
                    scope_label=scope_label,
                    skip_discovery_lane=skip_discovery_lane,
                    persistent_admission_cache=persistent_admission_cache,
                    embed_lease=embed_lease,
                )
    else:
        cfg = _toml_less_config()
    if cfg is None:
        return None
    resolved = dataclasses.replace(
        cfg,
        workspace_id=entry.workspace_id,
        repo_root=root,
        embedder_model=embedder_model,
        is_global=False,
    )
    if embed_for_admission:
        if resolved.discovery_content_snapshot_store is None:
            from daecore.auto_init.walker import DiscoveryContentSnapshotStore

            resolved = dataclasses.replace(
                resolved,
                discovery_content_snapshot_store=DiscoveryContentSnapshotStore(),
            )
        resolved = _ix._freeze_build_source_plan(resolved)
    return resolved
