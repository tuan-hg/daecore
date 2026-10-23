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

from daecore import file_probe, term
from daecore.config import Config
from daecore.file_hash import sha256_file
from daecore.retrieval.build import discovery
from daecore.retrieval.build import source as build_source
from daecore.storage.database import DB_ERRORS
from daecore.storage.index import chunk_projection, connections, metadata, model_policy
from daecore.storage.index.errors import SchemaMismatchError


def publication_drift_notes(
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
            discovery.validated_discovery_inventory(config)
        except discovery.DiscoveryInputsDriftedError as exc:
            notes.append(str(exc))
    return notes


def _report_publication_drift(notes: list[str]) -> None:
    if not notes:
        return
    term.step(
        'warn',
        'Workspace sources changed during indexing',
        detail=(
            f'{term.count(len(notes), "source change")}; publishing the admitted snapshot; '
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
    """Cheap config and modification-time hints for serving resource decisions.

    False is not proof that source bytes match. Startup replay, sync and install
    use the per-file content sweep; ordinary serving never hashes every source.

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
    # Wrap the connection lifecycle in try/finally so an exception
    # between `open_db` and the `close` call doesn't leak the SQLite
    # handle. On Windows a leaked handle blocks the next index rebuild
    # because the file stays locked.
    conn = None
    try:
        if not file_probe.path_exists(p):
            return False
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
                'Index configuration changed',
                detail=(
                    f'{stored_config_hash} -> {expected_hash}; index marked stale'
                ),
                stream=sys.stderr,
            )
        return True
    for source in config.sources:
        for src in discovery.paths_for_source(config, source):
            try:
                if file_probe.path_is_file(src) and src.stat().st_mtime > index_epoch:
                    return True
            except OSError:
                continue
    return False


def _walk_source_files(
    config: Config,
    *,
    timings: dict[str, float] | None = None,
) -> Iterator[tuple[str, Path, os.stat_result]]:
    """Yield ``(source name, path as enumerated, stat)`` in source priority order.

    One walk owns enumeration for the startup sweep and the setup planner, so
    they cannot disagree about which files exist.
    Identity (resolving the path and normalizing it to the stored
    ``source_path`` form) is the consumer's step, so a caller that only needs
    the files newer than a watermark pays it for those files alone. When
    ``timings`` is given, the wall time spent in ``stat`` accumulates under
    ``stat_ms`` so a sweep can tell enumeration cost from per-file stat cost.
    """
    for source in config.sources:
        for src in discovery.paths_for_source(config, source):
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
                yield source.name, src, observed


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
    stat), and ``compare_ms`` (reading the inventory and comparing file bytes).
    ``degraded`` names the index reads that failed (``watermark``,
    ``inventory``, ``content``), so a sweep that could only run part of its comparison is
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
    managed runtime replacement. Each file's parser hash owns content freshness;
    a sibling delta or workspace publication cannot advance that evidence.
    Files the index has never seen are new; paths the
    index still knows but which are gone from disk recover deletions. The
    index knows a path when it holds chunks for it or a parser entry for it:
    a file that parses to zero chunks is remembered through its ingestion
    entry, so it is not re-detected as new and re-parsed at every start.
    Returned deleted paths need not exist — the delta engine uses their stored
    workspace-relative identity to remove the old rows and entries.
    """
    from daecore.storage.index.pointer import resolve_index_path

    if not file_probe.path_exists(resolve_index_path(Path(config.index_path))):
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
    # A command beside a serving daemon reads too, so read the committed WAL snapshot.
    conn = connections.open_db_readonly(str(config.index_path), allow_wal=True)
    indexed: dict[str, dict[str, str | None]] | None
    degraded: list[str] = []
    try:
        conn.execute('BEGIN')
        try:
            threshold = indexed_at_threshold(conn)
        except Exception:  # noqa: BLE001 - a missing watermark is not a missing inventory
            threshold = None
            degraded.append('watermark')
        try:
            indexed = _indexed_source_fingerprints(conn, workspace_id=config.workspace_id)
        except Exception:  # noqa: BLE001 - an unreadable inventory leaves it unknown
            indexed = None
            degraded.append('inventory')
    finally:
        try:
            conn.close()
        except DB_ERRORS:
            pass
    compare_ms = (time.perf_counter() - t_compare) * 1000.0

    timings: dict[str, float] = {'stat_ms': 0.0}
    t_walk = time.perf_counter()
    current = _current_source_identities(config, timings=timings)
    walk_ms = (time.perf_counter() - t_walk) * 1000.0

    t_compare = time.perf_counter()
    changed: dict[str, Path] = {}
    for source_path, (path, observed, owner) in current.items():
        if indexed is not None and config.workspace_id is not None:
            expected = indexed.get(source_path, {}).get(owner)
            if expected is not None:
                try:
                    digest = sha256_file(path)
                    after = path.stat()
                    stable = all(getattr(observed, field) == getattr(after, field) for field in (
                        'st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns'))
                    if stable and digest == expected:
                        continue
                except OSError:
                    if 'content' not in degraded:
                        degraded.append('content')
            changed.setdefault(os.path.normcase(str(path)), path)
        elif threshold is not None and observed.st_mtime > threshold:
            changed.setdefault(os.path.normcase(str(path)), path)
    root = Path(config.repo_root).resolve()
    for source_path in (indexed or {}).keys() - current.keys():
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


def index_contracts_current(config: Config) -> bool:
    """Whether the served index exists, is not stale, and was cut by this runtime's document rules.

    Passage geometry belongs to the configuration's hard boundary; these are
    the parser, chunking, resolver and facet rules a release can change. An index
    from before a rule change stays behind until a whole rebuild stamps it.
    """
    from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION
    from daecore.parsers import PARSER_CONTRACT_VERSION
    from daecore.retrieval.recall_policy import FACET_CONTRACT_VERSION
    from daecore.storage.index.pointer import resolve_index_path

    if not file_probe.path_exists(resolve_index_path(Path(config.index_path))) or index_is_stale(config):
        return False
    expected = {
        'chunking_contract_version': str(CHUNKING_CONTRACT_VERSION),
        'parser_contract_version': str(PARSER_CONTRACT_VERSION),
        'resolver_contract_version': str(RESOLVER_CONTRACT_VERSION),
        'facet_contract_version': str(FACET_CONTRACT_VERSION),
    }
    conn = connections.open_db_readonly(str(config.index_path), allow_wal=True)
    try:
        return all(metadata.get_meta(conn, key) == value for key, value in expected.items())
    finally:
        conn.close()


def workspace_matches_index(config: Config, *, sweep: SweepReport | None = None) -> bool:
    """Whether one workspace's current files are exactly what the served index holds.

    ``config`` is the workspace's configuration pinned to the served index. Its
    source files must show no change since indexing, its admission receipt must
    come from this runtime's policy, and its discovery candidates must match
    the inventory the index stored, by content.
    """
    # Installation also needs the census count; reuse its sweep instead of
    # walking and hashing every file twice.
    if config.workspace_id is None:
        return False
    if sweep is None:
        sweep = files_changed_since_indexed(config)
    if sweep.paths or sweep.degraded:
        return False
    report = getattr(config, 'admission_report', None)
    if report is not None and discovery.admission_identity_drift(report, config.embedder_model):
        return False
    conn = connections.open_db_readonly(str(config.index_path), allow_wal=True)
    try:
        stored = metadata.get_meta(conn, discovery.ws_discovery_inventory_key(str(config.workspace_id)))
    finally:
        conn.close()
    return discovery.discovery_inventory_drift(config, stored) is None


def _current_source_identities(
    config: Config, *, timings: dict[str, float] | None = None,
) -> dict[str, tuple[Path, os.stat_result, str]]:
    """Current source files keyed by stored ``source_path`` form.

    Each value is the file, its stat observation and owning source name. Overlapping sources keep
    first-source-wins identity, exactly as indexing resolves them.
    """
    current: dict[str, tuple[Path, os.stat_result, str]] = {}
    for owner, src, observed in _walk_source_files(config, timings=timings):
        identity = _source_identity(src, config.repo_root)
        if identity is not None:
            current.setdefault(identity[0], (identity[1], observed, owner))
    return current


def current_source_file_map(config: Config) -> dict[str, Path]:
    """Return current indexed source files keyed by stored source_path form."""
    return {
        source_path: path
        for source_path, (path, _observed, _owner) in _current_source_identities(config).items()
    }


def _indexed_source_fingerprints(conn, *, workspace_id: str | None) -> dict[str, dict[str, str | None]]:
    """Read every known file and its settled parser hash in one workspace batch.

    Chunk-bearing corpus paths and parser entries count, including zero-chunk
    files. An unreadable, malformed, or unsupported parse has no settled hash:
    a lock or a truncated
    write can clear without the file's mtime moving, and an unsupported
    verdict can be a property of the installation (a size limit, an optional
    parser extra) rather than of the file, so the next start re-attempts it.
    Missing or unsettled hashes within the owning source require replay.
    Other overlapping source receipts do not override first-source ownership.
    ``None`` means no trustworthy workspace
    scope and returns no paths. Memory rows are excluded: their provenance is
    not a file.
    """
    if workspace_id is None:
        return {}
    params = (str(workspace_id),)
    sql = (
        "SELECT DISTINCT source_path FROM chunks "
        "WHERE memory_id IS NULL AND source_path IS NOT NULL "
        "AND source_path <> '' AND COALESCE(workspace_id, '') = ?"
    )
    paths: dict[str, dict[str, str | None]] = {
        str(row['source_path']): {} for row in conn.execute(sql, params).fetchall()}
    # `workspace_id` is NOT NULL and leads the primary key here, so the plain
    # equality is a key range rather than the expression scan the nullable
    # chunks column needs above.
    sql = (
        "SELECT source_path, source_name, input_content_sha256, parser_disposition FROM ingestion_report_entries "
        "WHERE entry_kind = 'parser' "
        "AND workspace_id = ?"
    )
    for row in conn.execute(sql, params).fetchall():
        digest = row['input_content_sha256'] if row['parser_disposition'] in {'parsed', 'empty'} else None
        # The primary key permits one parser receipt per workspace/source/path.
        paths.setdefault(str(row['source_path']), {})[str(row['source_name'])] = digest
    return paths


def build_contract_meta_values(geometry) -> dict[str, str]:
    """Contracts a per-file update must share with the index it writes into.

    Passage geometry decides where passages are cut; the resolver contract
    decides what a document's outline and anchors are. Facet rules decide which
    records classify together. These cannot be mixed within one generation,
    so a mismatch needs a whole-index rebuild.
    """
    from daecore.chunking.contract import CHUNKING_CONTRACT_VERSION, GEOMETRY_VERSION
    from daecore.documents.text import RESOLVER_CONTRACT_VERSION
    from daecore.retrieval.recall_policy import FACET_CONTRACT_VERSION

    return {
        "chunking_contract_version": str(CHUNKING_CONTRACT_VERSION),
        "geometry_version": GEOMETRY_VERSION,
        "passage_counter_sha256": geometry.counter.identity,
        "passage_total_tokens": str(geometry.max_total_tokens),
        "resolver_contract_version": str(RESOLVER_CONTRACT_VERSION),
        "facet_contract_version": str(FACET_CONTRACT_VERSION),
    }


def _build_contract_meta_mismatches(conn, geometry) -> dict[str, tuple[str | None, str]]:
    expected = build_contract_meta_values(geometry)
    return {
        key: (metadata.get_meta(conn, key), value)
        for key, value in expected.items()
        if metadata.get_meta(conn, key) != value
    }


def _read_existing_embeddings(
    conn,
    embedder_model: str | None = None,
    embed_dim: int | None = None,
) -> dict[str, bytes]:
    """Read {chunk_id: embedding} from the existing index for cache reuse.

    Cache is invalidated (returned empty) if the stored embedder model,
    dim, or dense sequence-budget geometry (`embedder_max_seq`) doesn't
    match the current one — old vectors aren't comparable. A clamp change
    (e.g. `RETRIEVAL_PASSAGE_TOTAL_TOKENS` 512->1024) alters neither model id nor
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
    except DB_ERRORS:  # an unreadable old index reuses nothing
        return {}
    if (
        old_model != eff_model
        or old_dim != str(eff_dim)
        or old_max_seq != str(eff_max_seq)
    ):
        if old_model is not None:
            term.step(
                'info',
                'Vector cache invalidated',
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
    except (SchemaMismatchError, *DB_ERRORS):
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
    recompute and carry no classifier_version. A different or missing facet
    contract discards the cache. Reuse is also gated downstream on the
    cached (classifier_version, tau_version) matching the live classifier, so a
    model or threshold update invalidates every entry. A full rebuild reads the
    whole index; a single-file delta narrows the read to its own workspace and
    source path so an edit re-classifies only the sections it changed.
    Fail-soft: any read error returns an empty cache, so the caller just
    re-classifies.
    """
    from daecore.inference.roles.classifier import FacetStamps
    from daecore.retrieval.recall_policy import FACET_CONTRACT_VERSION
    where = "classifier_version IS NOT NULL"
    params: list[str] = []
    if source_path is not None:
        where += " AND source_path = ?"
        params.append(source_path)
    if workspace_id:
        where += " AND workspace_id = ?"
        params.append(workspace_id)
    try:
        if metadata.get_meta(conn, 'facet_contract_version') != str(FACET_CONTRACT_VERSION):
            return {}
        rows = conn.execute(
            "SELECT id, content_types, facet_posteriors, classifier_version, "
            "tau_version, content_ref, source_path, section_path, workspace_id, "
            "json_extract(metadata, '$.classification_group') AS classification_group "
            f"FROM chunks WHERE {where} UNION ALL "
            "SELECT id, content_types, facet_posteriors, classifier_version, "
            "tau_version, content_ref, source_path, section_path, workspace_id, "
            "json_extract(metadata, '$.classification_group') AS classification_group "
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
        out[build_source.facet_cache_key(r['id'], r['section_path'], r['classification_group'])] = stamp
        # Overflow storage ids bind logical atom identity. Facet planning runs
        # on canonical units before passage projection, so the stamp is also
        # keyed by the canonical unit's content id for that boundary.
        canonical_id = chunk_projection.chunk_id(
            r['content'],
            r['source_path'] or '',
            r['section_path'],
            workspace_id=r['workspace_id'],
        )
        out[build_source.facet_cache_key(canonical_id, r['section_path'], r['classification_group'])] = stamp
    return out
