"""Whether the published index is current: staleness, the changed-file sweep, compatibility
and drift checks, and readers of existing embeddings and facets."""
from __future__ import annotations

import dataclasses
import os
import stat
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from daecore import term
from daecore.config import Config
from daecore.parsers import expand_paths
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import discovery
from daecore.retrieval.build import source as build_source
from daecore.storage.index import chunk_projection, connections, metadata, model_policy, profiles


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
        discovery.validated_build_source_plan(config)
    except discovery.DiscoveryInputsDriftedError as exc:
        notes.append(str(exc))
    if inventory:
        try:
            discovery._validated_discovery_inventory(config)
        except discovery.DiscoveryInputsDriftedError as exc:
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


def indexed_at_threshold(conn) -> float | None:
    """Return the most precise indexed-at timestamp available."""

    indexed_at_micro = metadata.get_meta(conn, 'indexed_at_micro')
    indexed_at = metadata.get_meta(conn, 'indexed_at')
    for raw in (indexed_at_micro, indexed_at):
        if not raw:
            continue
        try:
            return float(raw)
        except ValueError:
            continue
    return None


def index_is_stale(config: Config) -> bool:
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
    from daecore.storage.index.pointer import resolve_index_path

    p = resolve_index_path(Path(config.index_path))
    if not p.exists():
        return False
    # Wrap the connection lifecycle in try/finally so an exception
    # between `open_db` and the `close` call doesn't leak the SQLite
    # handle. On Windows a leaked handle blocks the next index rebuild
    # because the file stays locked.
    conn = None
    try:
        conn = connections.open_db_readonly(str(config.index_path), allow_wal=True)
        index_epoch = indexed_at_threshold(conn)
        stored_config_hash = metadata.get_meta(conn, 'config_hash')
    except Exception:  # noqa: BLE001 - an unreadable index is stale; the rebuild reports why
        return True
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - the answer is known; a failed close of a read-only handle cannot change it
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
        return build_source.normalize_source_path(resolved, repo_root), resolved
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
    from daecore.storage.index.pointer import resolve_index_path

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
    conn = connections.open_db(str(config.index_path))
    indexed: set[str] | None
    degraded: list[str] = []
    try:
        try:
            threshold = indexed_at_threshold(conn)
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
        except Exception:  # noqa: BLE001 untriaged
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


def current_source_file_map(config: Config) -> dict[str, Path]:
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
        conn = connections.open_db_readonly(str(config.index_path), allow_wal=True)
    except Exception as exc:  # noqa: BLE001 untriaged
        return f"the served index cannot be read ({exc})"
    try:
        from daecore.schema_versions import INDEX_SCHEMA_VERSION

        version = metadata.get_meta(conn, "schema_version")
        if version != str(INDEX_SCHEMA_VERSION):
            return f"the served index uses index schema {version}, not {INDEX_SCHEMA_VERSION}"
        threshold = indexed_at_threshold(conn)
        rows = conn.execute(
            "SELECT COALESCE(workspace_id, ''), source_path, MAX(written_at) "
            "FROM chunks WHERE memory_id IS NULL "
            "AND source_path IS NOT NULL AND source_path <> '' "
            "GROUP BY 1, 2"
        ).fetchall()
    finally:
        conn.close()
    if rows and threshold is None:
        return "the index freshness watermark cannot be read"
    indexed: dict[str, dict[str, float]] = {}
    for workspace_id, source_path, written_at in rows:
        indexed.setdefault(str(workspace_id), {})[str(source_path)] = float(
            written_at or 0
        )
    if "" in indexed:
        return f"{len(indexed[''])} indexed source file(s) belong to no workspace"
    dropped = set(indexed) - set(enabled)
    if dropped:
        return f"{len(dropped)} indexed workspace(s) are no longer enabled"
    for workspace_id, entry in enabled.items():
        try:
            workspace_config = workspace_resolution.resolve_workspace_config(
                entry,
                embedder_model=config.embedder_model,
                manifest_index_path=config.index_path,
                manifest_only=True,
            )
        except Exception as exc:  # noqa: BLE001 untriaged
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


def _build_contract_meta_values(geometry) -> dict[str, str]:
    """Contracts a per-file update must share with the index it writes into.

    Passage geometry decides where passages are cut; the resolver contract
    decides what a document's outline and anchors are. Neither can be mixed
    within one generation, so a mismatch needs a whole-index rebuild.
    """
    from daecore.chunking import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
    from daecore.documents import RESOLVER_CONTRACT_VERSION

    return {
        "chunking_contract_version": str(CHUNKING_CONTRACT_VERSION),
        "geometry_version": GEOMETRY_VERSION,
        "passage_counter_sha256": geometry.counter.identity,
        "passage_total_tokens": str(geometry.max_total_tokens),
        "resolver_contract_version": str(RESOLVER_CONTRACT_VERSION),
    }


def _build_contract_meta_mismatches(conn, geometry) -> dict[str, tuple[str | None, str]]:
    expected = _build_contract_meta_values(geometry)
    return {
        key: (metadata.get_meta(conn, key), value)
        for key, value in expected.items()
        if metadata.get_meta(conn, key) != value
    }


def embed_compat_mismatch(conn) -> str | None:
    """Why live chunk inserts may not embed into this index, or ``None``.

    The delta path embeds with the ACTIVE profile's corpus realization; those
    vectors may enter the served generation only when its complete execution
    identity matches the active corpus writer. Compatibility alone permits a
    query/corpus pairing; it does not permit mixing corpus realizations inside
    one generation.
    """
    stored = metadata.get_meta(conn, "embed_compat_contract")
    stored_provider = metadata.get_meta(conn, "corpus_embed_provider")
    stored_corpus = metadata.get_meta(conn, "corpus_embed_realization")
    stored_query = metadata.get_meta(conn, "query_embed_realization")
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
        conn = connections.open_db(db_path)
        try:
            stored_model = metadata.get_meta(conn, "embedder_model")
            stored_dim = metadata.get_meta(conn, "embedder_dim")
            if not stored_model or stored_dim is None:
                return "the existing index has no complete embedder layout identity"
            profiles.verify_schema(
                conn,
                embed_dim=int(stored_dim),
                embedder_model=stored_model,
            )
            from daecore.storage.index.lexical import require_coverage

            require_coverage(conn)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - uncertainty requires a full rebuild
        return f"the existing index layout is not current ({type(exc).__name__}: {exc})"
    return None


def _reembed_geometry_drift(db_path: str, geometry) -> str | None:
    try:
        conn = connections.open_db(db_path)
        try:
            mismatches = _build_contract_meta_mismatches(conn, geometry)
        finally:
            conn.close()
    except Exception as exc:  # noqa: BLE001 - uncertainty requires a full rebuild
        return (
            "the existing passage geometry and document rules cannot be verified "
            f"({type(exc).__name__}: {exc})"
        )
    if mismatches:
        return f"the existing passage geometry or document rules are not current ({mismatches})"
    return None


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
    from daecore.config import effective_embedder_max_seq
    eff_model = embedder_model or model_policy.EMBED_MODEL
    eff_dim = embed_dim if embed_dim is not None else model_policy.EMBED_DIM
    eff_max_seq = effective_embedder_max_seq(eff_model)
    try:
        old_model = metadata.get_meta(conn, 'embedder_model')
        old_dim = metadata.get_meta(conn, 'embedder_dim')
        old_max_seq = metadata.get_meta(conn, 'embedder_max_seq')
    except Exception:  # noqa: BLE001 untriaged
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
    from daecore.storage.index.search_atoms import chunk_vector_relation

    try:
        relation = chunk_vector_relation(conn)
        rows = conn.execute(
            "SELECT chunks.id, v.embedding_ref "
            f"FROM chunks JOIN {relation} v ON chunks.rowid = v.rowid"
        ).fetchall()
    except Exception:  # noqa: BLE001 untriaged
        return {}
    from daecore.storage.index.payloads import payloads

    rows = [row for row in rows if row['embedding_ref'] is not None]
    vectors = payloads(conn).read(row['embedding_ref'] for row in rows)
    return {row['id']: vector for row, vector in zip(rows, vectors, strict=True)}


def read_existing_facets(
    conn,
    *,
    workspace_id: str | None = None,
    source_path: str | None = None,
) -> dict[str, object]:
    """Read ``{chunk_id: FacetStamps}`` of classifier-derived stamps from the
    existing index, for warm-rebuild reuse (see `classify_and_stamp_facets`).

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
    from daecore.inference.roles.classifier import FacetStamps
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
            "tau_version, content_ref, source_path, section_path, workspace_id "
            f"FROM chunks WHERE {where} UNION ALL "
            "SELECT id, content_types, facet_posteriors, classifier_version, "
            "tau_version, content_ref, source_path, section_path, workspace_id "
            f"FROM chunk_parents WHERE {where}",
            [*params, *params],
        ).fetchall()
    except Exception:  # noqa: BLE001 - unreadable serving facets mean the build classifies afresh
        return {}
    from daecore.storage.index.payloads import hydrate_text_rows

    out: dict[str, object] = {}
    for r in hydrate_text_rows(conn, rows):
        stamp = FacetStamps(
            content_types=tuple(chunk_projection.decode_content_types(r['content_types'])),
            posteriors=chunk_projection.decode_posteriors(r['facet_posteriors']),
            classifier_version=r['classifier_version'],
            tau_version=r['tau_version'],
        )
        out[r['id']] = stamp
        # Overflow storage ids bind logical atom identity. Facet planning runs
        # on canonical units before passage projection, so retain the legacy
        # content key as a cache alias for that pre-projection boundary.
        out[chunk_projection.chunk_id(
            r['content'],
            r['source_path'] or '',
            r['section_path'],
            workspace_id=r['workspace_id'],
        )] = stamp
    return out
