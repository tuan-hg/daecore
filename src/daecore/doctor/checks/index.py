"""Index, ingest, and source-discovery doctor checks."""

from __future__ import annotations

import json
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding, doctor_status_rank
from daecore.storage.index_generations import resolve_index_path


def _index_snapshot_path(config) -> Path:
    """Exact Doctor-run snapshot, including a pre-generation legacy file."""
    if getattr(config, '_doctor_index_pinned', False):
        return Path(config.index_path)
    return resolve_index_path(Path(config.index_path))


def _check_index(config) -> DoctorFinding:
    base = Path(getattr(config, '_doctor_index_base', config.index_path))
    from daecore import storage
    from daecore.retrieval.strategy import assess_index_scale

    try:
        profile = storage.read_index_profile(
            base,
            snapshot=getattr(config, '_doctor_index_snapshot', None),
        )
    except Exception as exc:  # noqa: BLE001 — this row owns profile readability.
        return DoctorFinding(
            'index',
            'FAIL',
            f'active index profile could not be read: {type(exc).__name__}: {exc}',
        )
    p = profile.resolved_index_path
    if not profile.exists:
        return DoctorFinding(
            'index', 'WARN', f'{p} does not exist — run `daecore refresh` to build it'
        )
    try:
        size_mb = p.stat().st_size / (1024 * 1024)
    except OSError as e:
        return DoctorFinding('index', 'FAIL', f'cannot stat {p}: {e}')
    profile = {
        'index_path': str(base),
        'resolved_index_path': str(p),
        'generation': profile.generation,
        'index_config_hash': profile.index_config_hash,
        'embedder_model': profile.embedder_model,
        'embedder_dim': profile.embedder_dim,
        'schema': profile.schema_version,
        'chunk_count': profile.chunk_count,
    }
    scale = assess_index_scale(profile['chunk_count'])
    profile['scale_status'] = scale.status
    if scale.notice is not None:
        return DoctorFinding(
            'index',
            'WARN',
            f'{p} ({size_mb:.1f} MB) — {scale.notice}',
            payload=profile,
        )
    return DoctorFinding('index', 'OK', f'{p} ({size_mb:.1f} MB)', payload=profile)


def _check_schema(config) -> DoctorFinding:
    from daecore import storage
    p = _index_snapshot_path(config)
    if not p.exists():
        return DoctorFinding('schema', 'SKIP', 'no index yet')
    try:
        conn = storage.open_db(str(p))
    except Exception as e:
        return DoctorFinding('schema', 'FAIL', f'open_db failed: {e}')
    try:
        try:
            stored_version = storage.get_meta(conn, 'schema_version')
        except Exception as e:
            return DoctorFinding('schema', 'FAIL', f'meta read failed: {e}')
        # Fail-closed: if daecore.storage stops exposing SCHEMA_VERSION as a
        # module-level constant the check has nothing to compare against.
        # Default-to-stored would silently always pass; surface the bug.
        if not hasattr(storage, 'SCHEMA_VERSION'):
            return DoctorFinding(
                'schema', 'FAIL',
                'daecore.storage missing SCHEMA_VERSION — package corruption?',
            )
        if stored_version is None:
            return DoctorFinding('schema', 'FAIL', 'no schema_version recorded — corrupt index')
        # Route all schema state through the typed read-path classifier.
        # Persistent schema mismatch is a refusal/failure; current-layout lane
        # faults may remain warnings when one retrieval lane is serviceable.
        model = getattr(config, 'embedder_model', None) or storage.EMBED_MODEL
        report = storage.check_version_drift(
            conn, embed_dim=storage.infer_embed_dim(model), embedder_model=model,
        )
        if report.severity == 'fail':
            return DoctorFinding('schema', 'FAIL', report.message)
        if report.severity == 'warn':
            return DoctorFinding('schema', 'WARN', report.message)
        return DoctorFinding(
            'schema', 'OK', f'v{stored_version} ({storage.get_chunk_count(conn)} chunks)',
        )
    finally:
        conn.close()


def _check_ingestion_report(config) -> DoctorFinding:
    """Verify the current generation's stored ingestion explanation."""

    from daecore import storage

    p = _index_snapshot_path(config)
    if not p.exists():
        return DoctorFinding('ingestion-report', 'SKIP', 'no index')
    try:
        conn = storage.open_db(str(p))
    except Exception as exc:  # noqa: BLE001 - doctor reports, never crashes
        return DoctorFinding(
            'ingestion-report',
            'FAIL',
            f'open_db failed: {exc}',
        )
    try:
        # A non-current schema is already a FAIL with its own remediation (the
        # schema check); reading generation tables under it would only leak a
        # raw OperationalError as a second FAIL for the same root cause.
        stored_schema = storage.get_meta(conn, 'schema_version')
        if stored_schema is not None and str(stored_schema) != str(storage.SCHEMA_VERSION):
            return DoctorFinding(
                'ingestion-report',
                'SKIP',
                f'blocked by non-current schema v{stored_schema} (see the '
                'schema check); `daecore refresh` rebuilds report evidence',
            )
        summaries = storage.read_ingestion_report_summaries(conn)
        if not summaries:
            return DoctorFinding(
                'ingestion-report',
                'FAIL',
                'current index has no ingestion reports; run `daecore refresh`',
            )
        incomplete = [item.workspace_id for item in summaries if not item.complete]
        if incomplete:
            return DoctorFinding(
                'ingestion-report',
                'FAIL',
                'incomplete ingestion report for workspace(s): '
                + ', '.join(incomplete),
            )
        try:
            verified = [
                storage.verify_ingestion_report(conn, item.workspace_id)
                for item in summaries
            ]
        except storage.IngestionReportIntegrityError as exc:
            return DoctorFinding('ingestion-report', 'FAIL', str(exc))

        chunk_workspaces = {
            str(row[0] or '')
            for row in conn.execute(
                "SELECT DISTINCT workspace_id FROM chunks "
                "WHERE memory_id IS NULL"
            )
        }
        report_workspaces = {item.workspace_id for item in verified}
        missing = sorted(chunk_workspaces - report_workspaces)
        if missing:
            return DoctorFinding(
                'ingestion-report',
                'FAIL',
                'indexed corpus rows have no ingestion report for workspace(s): '
                + ', '.join(missing),
            )

        payload = {
            'workspaces': len(verified),
            'admission_candidates': sum(
                item.admission_candidates for item in verified
            ),
            'parser_files': sum(item.parser_files for item in verified),
            'zero_chunk_files': sum(item.zero_chunk_files for item in verified),
            'emitted_chunks': sum(item.emitted_chunks for item in verified),
        }
        if payload['zero_chunk_files']:
            # Stays a WARN: the named report identifies the files, and an
            # operator can fix or exclude them. A corpus that legitimately
            # holds such files reads it as a standing note.
            return DoctorFinding(
                'ingestion-report',
                'WARN',
                f"{payload['zero_chunk_files']} zero-chunk parser outcome(s); "
                'run `daecore reports ingestion` for file evidence',
                payload=payload,
            )
        workspace_label = 'workspace' if len(verified) == 1 else 'workspaces'
        return DoctorFinding(
            'ingestion-report',
            'OK',
            f"{len(verified)} {workspace_label}, "
            f"{payload['parser_files']} parser file(s), report hashes verified",
            payload=payload,
        )
    except Exception as exc:  # noqa: BLE001 - one check cannot crash doctor
        return DoctorFinding(
            'ingestion-report',
            'FAIL',
            f'ingestion report read failed: {type(exc).__name__}: {exc}',
        )
    finally:
        conn.close()


def _check_embed_geometry(config) -> DoctorFinding:
    """Flag when the built index's dense embedding geometry no longer matches
    the configured effective sequence budget (``max_seq_len``).

    A change to the retrieval clamp (e.g. ``DENSE_SEQUENCE_BUDGET`` 512->1024)
    re-geometries every dense vector, but the embedder model id AND dim are
    unchanged -- so neither the index's ``embedder_model`` / ``embedder_dim``
    meta nor the warm-rebuild cache (``_read_existing_embeddings``, which keys on
    model-id/dim) observes it. ``Config.index_signature()`` folds the resolved
    clamp into ``daecore_meta.config_hash``, so a clamp change flips the stored
    config_hash; this check surfaces that drift and points at the efficient
    remediation: ``daecore refresh --reembed-only`` re-embeds every chunk at
    the new clamp WITHOUT re-walking the corpus. A plain ``daecore refresh``
    also re-embeds the affected chunks once it detects the drift, but it
    re-walks/re-parses/re-classifies first, so it is heavier.

    The stored config_hash covers the whole index-affecting config, so this WARN
    also lights up on a source / override / induce change -- the wording names
    both actions (reembed for a geometry-only change, plain refresh otherwise).

    Outcomes:
      - SKIP -- no index yet, or the index predates the config_hash meta
        (legacy; the ``schema`` / ``index`` checks cover that), or no comparable
        signature could be computed.
      - OK   -- the stored config signature matches the current config, so the
        index geometry is current at the reported effective budget.
      - WARN -- the stored config signature is stale; if the sequence budget
        changed, unchanged chunks retain the old truncation geometry until a
        reembed.
    """
    from daecore import storage
    from daecore.config.schema import _effective_embedder_max_seq

    budget = _effective_embedder_max_seq(config.embedder_model)
    p = _index_snapshot_path(config)
    if not p.exists():
        return DoctorFinding(
            'embed-geometry', 'SKIP',
            f'no index yet — configured dense budget is {budget} tokens',
        )
    try:
        conn = storage.open_db(str(p))
    except Exception as e:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding('embed-geometry', 'SKIP', f'open_db failed: {e}')
    try:
        stored_schema = storage.get_meta(conn, 'schema_version')
        stored_hash = storage.get_meta(conn, 'config_hash')
    except Exception as e:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding('embed-geometry', 'SKIP', f'config_hash read failed: {e}')
    finally:
        conn.close()
    if stored_schema != str(storage.SCHEMA_VERSION):
        return DoctorFinding(
            'embed-geometry', 'SKIP',
            f'blocked by schema migration ({stored_schema or "missing"} → '
            f'{storage.SCHEMA_VERSION}); `daecore refresh --all` owns the '
            'rebuild',
        )
    # A falsy stored hash is a legacy/degenerate index (pre-config_hash, or a
    # global build with no registered workspace). Not this check's job — the
    # `schema`/`index` checks own that surface, so stay quiet here.
    if not stored_hash:
        return DoctorFinding(
            'embed-geometry', 'SKIP',
            f'index has no config_hash yet — reembed to stamp it (budget {budget} tokens)',
        )
    try:
        expected = (
            config.registry_signature
            if config.is_global and config.registry_signature
            else config.index_signature()
        )
    except Exception as e:  # noqa: BLE001 — doctor reports, never crashes
        return DoctorFinding('embed-geometry', 'SKIP', f'signature compute failed: {e}')
    if not expected:
        return DoctorFinding(
            'embed-geometry', 'SKIP',
            f'no comparable config signature (dense budget {budget} tokens)',
        )
    if stored_hash == expected:
        return DoctorFinding(
            'embed-geometry', 'OK',
            f'index geometry current (dense budget {budget} tokens)',
        )
    return DoctorFinding(
        'embed-geometry', 'WARN',
        f'index config signature is stale (built under {stored_hash}, current is '
        f'{expected}). For a dense-budget-only change, run `daecore refresh '
        f'--reembed-only` ({budget} tokens). For source or other index-config '
        f'changes, run `daecore refresh'
        f'{" --all" if getattr(config, "is_global", False) else ""}`.',
    )


def _check_config(config) -> DoctorFinding:
    if config.config_path is None:
        # A genuinely fresh, unabsorbed home may use the packaged schema-v2
        # authority in memory until install/absorb writes the file.
        return DoctorFinding(
            'config', 'OK',
            'packaged configuration defaults active (fresh unabsorbed home)',
        )
    try:
        daemon_running = False
        try:
            from daecore.doctor.live_status import build_snapshot

            daemon_running = bool(build_snapshot().get('alive'))
        except Exception:  # noqa: BLE001 - disk receipts remain authoritative
            pass
        from daecore.config.application import inspect_config_application

        application = inspect_config_application(
            daemon_running=daemon_running,
        )
    except Exception as exc:  # noqa: BLE001 - doctor reports the failed check
        return DoctorFinding(
            'config', 'WARN',
            f'configuration application state could not be read: '
            f'{type(exc).__name__}: {exc}',
        )
    if not application.valid:
        return DoctorFinding(
            'config', 'WARN',
            f'configuration authority is invalid: {application.error}',
        )
    if application.error:
        return DoctorFinding(
            'config', 'WARN',
            f'configuration is valid, but application state could not be read: '
            f'{application.error}',
        )
    if application.actions:
        return DoctorFinding(
            'config', 'WARN',
            'configuration changes are pending: '
            + ', '.join(application.actions),
        )
    return DoctorFinding(
        'config', 'OK', f'{config.config_path} is valid and fully applied',
    )


def _summarize_names(count_label: str, entries: list[str], *, max_inline: int = 4) -> tuple[str, str | None]:
    """Compact one enumeration for the default doctor screen.

    Up to ``max_inline`` entries render inline after the label; a longer
    list renders as the label alone, with the full enumeration returned
    separately for the ``--verbose`` / ``--json`` surfaces. Keeps a finding
    to one readable line no matter how many sources it names.
    """
    if len(entries) <= max_inline:
        return f"{count_label}: {', '.join(entries)}", None
    return count_label, f"{count_label}: {', '.join(entries)}"


def _workspace_display_map() -> dict[str, str]:
    """workspace_id → display name from the registry; empty when unreadable."""
    try:
        from daecore.workspace.registry import load_registry

        return {e.workspace_id: e.display_name for e in load_registry().workspaces}
    except Exception:  # noqa: BLE001 — labeling enrichment only
        return {}


def _declared_workspace_configs() -> list[tuple[str | None, str | None, object]]:
    """Resolved declared-source configs from authority workspace stanzas.

    Returns ``(workspace_id, display_name, config)`` triples. Declared-source
    checks (glob overlap, declared-but-zero-chunks, facet-suppression
    coverage) only have a basis where an operator wrote ``[[sources]]``;
    autodetect workspaces declare nothing, so they are skipped rather than
    compared against a template default that was never theirs.
    """
    from daecore.workspace.registry import load_registry

    out: list[tuple[str | None, str | None, object]] = []
    try:
        reg = load_registry()
    except Exception:  # noqa: BLE001 — the workspace-registry check owns this
        return out
    try:
        from daecore.config import load_config
        from daecore.config.authority import load_authority_document

        global_config = load_config()
        authority = load_authority_document()
    except Exception:  # noqa: BLE001 - the global config check owns this failure
        return out
    for entry in reg.enabled_workspaces():
        stanza = authority.stanzas.get(entry.workspace_id)
        if stanza is None or not stanza.sources:
            continue
        try:
            from daecore.retrieval.indexer import _resolve_workspace_config

            cfg = _resolve_workspace_config(
                entry,
                embedder_model=global_config.embedder_model,
                skip_discovery_lane=True,
            )
        except Exception:  # noqa: BLE001 - authority validation reports the cause
            continue
        if cfg is None:
            continue
        out.append((entry.workspace_id, entry.display_name, cfg))
    return out


def _check_source_quality(config) -> DoctorFinding:
    """Per-source post-refresh quality audit over the shared index.

    The index-derived arms read the index rows themselves, grouped by
    (workspace, source), so the verdict is install-global and never depends
    on the process working directory:

      - chunk_count == 1          → WARN  (parser collapsed everything; likely shape mismatch)
      - >80% chunks <50 chars     → WARN  (parser fragmenting or stub content)
      - parser_trace.band LOW/ABSTAIN → WARN  (shape detector was not confident;
                                              file dispatched to safe-superset)
      - >10% chunks oversized + unsplit → WARN  (a bullet/record longer than
                                              MAX_SECTION_CHARS not run through the
                                              body splitter — truncates silently
                                              at the embedder window)

    The declared-source arms need a ``[[sources]]`` declaration to compare
    against, so they run per registered authority workspace stanza that
    declares sources (convention-discovery stanzas declare nothing):

      - declared source w/ chunk_count == 0 → FAIL  (parser produced no output)
      - facet-suppressed source w/ NULL content_types → WARN  (source-routed tool
                                              suppressed but chunks unstamped, so
                                              unreachable via its facet tool)

    Memory projections (``source = 'memory'``) are store-derived rows, not
    parser output — excluded from every arm. Skipped when the index doesn't
    exist yet (``daecore refresh`` not run).
    """
    p = _index_snapshot_path(config)
    if not p.exists():
        return DoctorFinding('source-quality', 'SKIP', 'no index')

    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:
        return DoctorFinding('source-quality', 'FAIL', f'open_db failed: {e}')

    display = _workspace_display_map()

    def _label(ws_id, src_name: str) -> str:
        ws = display.get(ws_id)
        return f'{ws}/{src_name}' if ws else src_name

    try:
        cur = conn.cursor()
        try:
            rows = cur.execute(
                "SELECT workspace_id, source, COUNT(*) AS n, "
                "SUM(CASE WHEN length(content) < 50 THEN 1 ELSE 0 END) AS short_n "
                "FROM chunks WHERE source != 'memory' "
                "GROUP BY workspace_id, source"
            ).fetchall()
        except Exception as e:
            return DoctorFinding('source-quality', 'FAIL', f'query failed: {e}')
        per_source = {(row[0], row[1]): (row[2], row[3] or 0) for row in rows}

        # Shape-detection band arm: files whose detection verdict fell below the
        # confidence bar (parser_trace.band in LOW/ABSTAIN) were dispatched to
        # the safe-superset shape — surface them so the operator can review a
        # possibly mis-detected file. parser_trace is JSON in `metadata`;
        # NULL/absent band is excluded by the IN filter (pinned-parser chunks
        # have no parser_trace). Degrades to no-op if JSON1 is unavailable.
        low_abstain: dict[tuple, int] = {}
        try:
            for ws_id, src_name, n_files in cur.execute(
                "SELECT workspace_id, source, COUNT(DISTINCT source_path) "
                "FROM chunks "
                "WHERE source != 'memory' "
                "AND json_extract(metadata, '$.parser_trace.band') "
                "IN ('LOW', 'ABSTAIN') "
                "GROUP BY workspace_id, source"
            ).fetchall():
                low_abstain[(ws_id, src_name)] = n_files
        except Exception:  # noqa: BLE001 — unavailable JSON1; arm is additive
            low_abstain = {}

        # Oversized-blob arm: a chunk longer than MAX_SECTION_CHARS that carries
        # no split-suffix is an unsplit blob that truncates at the embedder
        # window. The `sections` / plaintext paths split via `_split_long_body`
        # Split suffixes include parser parts/blocks plus token-geometry and
        # residual-passage continuations. This targets extractors that emit one
        # oversized bullet or record without any bounded continuation stamp.
        from daecore.chunking.structural import MAX_SECTION_CHARS
        oversized: dict[tuple, int] = {}
        try:
            for ws_id, src_name, n_blob in cur.execute(
                "SELECT workspace_id, source, COUNT(*) FROM chunks "
                "WHERE source != 'memory' "
                "AND length(content) > ? AND (section_path IS NULL OR ("
                "section_path NOT LIKE '%(part %/%' "
                "AND section_path NOT LIKE 'part %/%' "
                "AND section_path NOT LIKE 'block %/%' "
                "AND section_path NOT LIKE '%(passage %/%' "
                "AND section_path NOT LIKE '%(token geometry %/%')) "
                "GROUP BY workspace_id, source",
                (MAX_SECTION_CHARS,),
            ).fetchall():
                if n_blob:
                    oversized[(ws_id, src_name)] = n_blob
        except Exception:  # noqa: BLE001 — section_path column missing / legacy index; arm is additive
            oversized = {}

        short_dominant: list[str] = []
        short_labels: list[str] = []
        single_chunk: list[str] = []
        for (ws_id, src_name), (n, short_n) in sorted(
            per_source.items(), key=lambda kv: _label(kv[0][0], kv[0][1])
        ):
            if n == 1:
                single_chunk.append(_label(ws_id, src_name))
                continue
            if short_n / n > 0.80:
                short_dominant.append(
                    f'{_label(ws_id, src_name)} ({100 * short_n // n}% short)'
                )
                short_labels.append(_label(ws_id, src_name))

        # Declared arms run against authority workspace stanzas only. A source
        # whose source-routed recall tool is suppressed relies
        # ENTIRELY on its facet tool, which matches on `content_types`;
        # NULL-stamped chunks there are unreachable.
        from daecore.retrieval.recall_policy import source_has_facet_recall

        declared_targets = _declared_workspace_configs()

        zero_chunks: list[str] = []
        stranded: dict[str, int] = {}
        # `_label` resolves the display name from `display` itself, so the
        # name carried alongside the id here is unused.
        for ws_id, _ws_name, ws_cfg in declared_targets:
            declared_names = {s.name for s in ws_cfg.sources}
            present = {
                src for (row_ws, src) in per_source if row_ws == ws_id
            }
            for missing in sorted(declared_names - present):
                zero_chunks.append(_label(ws_id, missing))
            suppressed = {
                s.name for s in ws_cfg.sources if source_has_facet_recall(s)
            }
            if suppressed:
                try:
                    for src_name, n in cur.execute(
                        # `IS ?` (not `= ?`) so the unattributed fallback
                        # target (ws_id=None) matches NULL workspace rows.
                        "SELECT source, COUNT(*) FROM chunks "
                        "WHERE content_types IS NULL AND workspace_id IS ? "
                        "GROUP BY source",
                        (ws_id,),
                    ).fetchall():
                        if src_name in suppressed and n:
                            stranded[_label(ws_id, src_name)] = n
                except Exception:  # noqa: BLE001 — column missing / legacy index; arm is additive
                    pass

        # Each arm renders compact on the default screen (names inline only
        # while the list stays short) and hands the full enumeration to
        # `detail` — a workspace with hundreds of flagged sources must not
        # bury every other finding under one wall of names.
        problems: list[str] = []
        details: list[str] = []

        def _arm(count_label: str, entries: list[str]) -> None:
            compact, full = _summarize_names(count_label, entries)
            problems.append(compact)
            if full is not None:
                details.append(full)

        if zero_chunks:
            _arm(f'{len(zero_chunks)} zero-chunk', zero_chunks)
        if single_chunk:
            _arm(f'{len(single_chunk)} single-chunk', single_chunk)
        if short_dominant:
            _arm(f'{len(short_dominant)} short-dominant', short_dominant)
        if low_abstain:
            flagged = [
                f'{_label(ws_id, name)} ({cnt} file{"" if cnt == 1 else "s"})'
                for (ws_id, name), cnt in sorted(
                    low_abstain.items(), key=lambda kv: _label(kv[0][0], kv[0][1])
                )
            ]
            n_flagged_files = sum(low_abstain.values())
            _arm(
                f'low-confidence shape detection in {len(low_abstain)} '
                f'source(s) / {n_flagged_files} file(s)',
                flagged,
            )
        if stranded:
            flagged_s = [
                f'{name} ({n} chunk{"" if n == 1 else "s"})'
                for name, n in sorted(stranded.items())
            ]
            _arm(
                f'{len(stranded)} facet-suppressed source(s) with unreachable '
                f'unstamped chunks (classifier missing? add [[overrides]] pins '
                f'or `type:` frontmatter)',
                flagged_s,
            )
        blob_dominant = [
            f'{_label(key[0], key[1])} ({100 * n_blob // per_source[key][0]}% oversized)'
            for key, n_blob in sorted(
                oversized.items(), key=lambda kv: _label(kv[0][0], kv[0][1])
            )
            if per_source.get(key, (0, 0))[0]
            and n_blob / per_source[key][0] > 0.10
        ]
        if blob_dominant:
            _arm(
                f'{len(blob_dominant)} oversized-unsplit '
                f'(>{MAX_SECTION_CHARS}-char chunks, not split)',
                blob_dominant,
            )

        detail = '; '.join(details) if details else None
        if zero_chunks:
            return DoctorFinding(
                'source-quality', 'FAIL', '; '.join(problems), detail=detail,
            )
        if problems:
            # Shape heuristics: a legitimately-shaped corpus (deliberately
            # tiny sources, terse-note collections) trips them and keeps
            # tripping them. The detail names which source belongs to which
            # arm, so the row stays readable as a standing description of the
            # corpus rather than a defect claim.
            return DoctorFinding(
                'source-quality', 'WARN', '; '.join(problems), detail=detail,
            )
        return DoctorFinding(
            'source-quality', 'OK',
            f'{len(per_source)} source(s) producing chunks',
        )
    finally:
        conn.close()


def _check_overlapping_sources(config) -> DoctorFinding:
    """Warn when two ``[[sources]]`` blocks resolve to overlapping files.

    Live-reindex uses first-match semantics on overlapping globs (the
    cheaper ``delta_update_for_file`` path); full ``refresh_archive``
    walks all sources and dedupes by chunk_id. The two paths diverge
    on overlap, so flagging it lets the user fix the config before
    drift surfaces as missing chunks. README documents the contract
    in the live-reindex section.

    Overlap needs a declared glob set, so the check runs per registered
    authority workspace stanza (each expanded under that workspace's root,
    never the process cwd). Convention-only stanzas have nothing declared
    and skip.
    """
    from daecore.parsers import expand_paths

    targets = [
        (ws_name, ws_cfg) for _ws_id, ws_name, ws_cfg in _declared_workspace_configs()
    ]
    if not targets:
        return DoctorFinding(
            'source-globs', 'SKIP',
            'no declared [[sources]] — autodetect workspaces declare nothing',
        )

    overlaps: list[str] = []
    n_sets = 0
    for ws_name, ws_cfg in targets:
        file_sets: list[tuple[str, set[Path]]] = []
        for source in ws_cfg.sources:
            try:
                paths = {
                    p.resolve()
                    for p in expand_paths(
                        source.path,
                        source.path_glob,
                        source.glob,
                        source.recursive,
                        ws_cfg.repo_root,
                        exclude_globs=source.exclude_globs,
                    )
                    if p.is_file()
                }
            except OSError:
                continue
            file_sets.append((source.name, paths))
        n_sets += len(file_sets)

        prefix = f'{ws_name}: ' if ws_name else ''
        for i, (name_a, set_a) in enumerate(file_sets):
            for name_b, set_b in file_sets[i + 1:]:
                shared = set_a & set_b
                if shared:
                    # Show one example file so the user can grep their
                    # config for the offending entry.
                    example = next(iter(shared))
                    overlaps.append(f'{prefix}{name_a} ↔ {name_b} ({example.name})')

    if not overlaps:
        return DoctorFinding('source-globs', 'OK', f'{n_sets} source(s); no overlaps')
    return DoctorFinding(
        'source-globs',
        'WARN',
        'overlapping sources (first-match on live-reindex): ' + '; '.join(overlaps[:3]),
    )


def _check_discovery_cascade_notice(config) -> DoctorFinding:
    """Report implicit discovery that broadened a declared stanza boundary.

    The installation config deliberately carries no sources, so this check
    resolves every enabled authority stanza that declares ``[[sources]]`` and
    compares it with that workspace's persisted corpus rows. It never walks a
    workspace or loads a model. Store-owned memory rows are excluded, and the
    SQL predicate keeps identically named sources in other workspaces from
    affecting the verdict.
    """
    targets = _declared_workspace_configs()
    if not targets:
        return DoctorFinding(
            'discovery-cascade-notice', 'SKIP',
            'no authority workspace stanza declares [[sources]]',
        )
    p = _index_snapshot_path(config)
    if not p.exists():
        return DoctorFinding('discovery-cascade-notice', 'SKIP', 'no index')

    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL (see docstring)
        return DoctorFinding('discovery-cascade-notice', 'SKIP', f'open_db failed: {e}')

    try:
        broadened: list[tuple[str, str, dict[str, int]]] = []
        checked = 0
        explicit = 0
        for workspace_id, display_name, workspace_config in targets:
            if getattr(workspace_config.discovery, 'cascade_explicit', False):
                explicit += 1
                continue
            checked += 1
            try:
                rows = conn.execute(
                    "SELECT source, COUNT(DISTINCT source_path) FROM chunks "
                    "WHERE workspace_id = ? AND memory_id IS NULL "
                    "AND served_to IS NULL AND invalid_at IS NULL "
                    "GROUP BY source",
                    (workspace_id,),
                ).fetchall()
            except Exception as e:  # noqa: BLE001 - advisory check never FAILs
                return DoctorFinding(
                    'discovery-cascade-notice', 'SKIP', f'query failed: {e}',
                )
            declared_names = {source.name for source in workspace_config.sources}
            extra = {
                str(name): int(n_files)
                for name, n_files in rows
                if n_files and name not in declared_names
            }
            if extra:
                broadened.append((workspace_id, display_name or workspace_id, extra))

        if not broadened:
            if explicit == len(targets):
                message = (
                    'every declared workspace explicitly sets discovery cascade; '
                    'notice silenced'
                )
            else:
                message = (
                    'cascade has not broadened the corpus beyond declared '
                    f'[[sources]] in {checked} workspace(s)'
                )
            return DoctorFinding('discovery-cascade-notice', 'OK', message)

        n_files = sum(
            sum(sources.values()) for _ws_id, _display, sources in broadened
        )
        n_sources = sum(
            len(sources) for _ws_id, _display, sources in broadened
        )
        details = []
        for workspace_id, display_name, sources in broadened:
            named = ', '.join(
                f'{name} ({count} file{"" if count == 1 else "s"})'
                for name, count in sorted(sources.items())
            )
            details.append(f'{display_name} ({workspace_id}): {named}')
        return DoctorFinding(
            'discovery-cascade-notice', 'INFO',
            f'Discovery cascade is on by default and has indexed {n_files} '
            f'file{"" if n_files == 1 else "s"} across {n_sources} '
            f'source{"" if n_sources == 1 else "s"} in {len(broadened)} '
            f'workspace{"" if len(broadened) == 1 else "s"} beyond declared '
            '[[sources]]. In ~/.daecore/daecore.toml, set the affected '
            "workspace's discovery.cascade = false, add patterns to its "
            'ignore.patterns list, or set discovery.cascade = true to accept '
            'and silence this notice.',
            detail='non-declared source(s): ' + '; '.join(details),
        )
    finally:
        conn.close()


# WARN when the last ingest ran this many times slower per chunk than the best
# run under the same stack. The failure modes this catches are large (DirectML
# spill to CPU measured ~3-8x; CPU-provider fallback ~5.7x), so 3x clears
# machine-load noise while still firing on every known regression class.
_INGEST_PERF_WARN_FACTOR = 3.0


def _check_ingest_perf(config) -> DoctorFinding:
    """Ingest throughput watchdog: WARN when the last recorded ingest ran a
    multiple slower per chunk than the best run under the SAME
    embedder/provider/classifier stack (`daecore_meta.ingest_perf`, written by
    the build cores). Catches regressions that otherwise only show up as
    wall-clock pain — DirectML batches spilling to CPU after a window change,
    a GPU driver falling back to CPU, the RAM governor throttling every batch.
    Advisory-only: SKIPs on any read problem, never FAILs; the builder resets
    the baseline whenever the stack signature changes, so a deliberately
    bigger model never reads as a regression."""
    p = _index_snapshot_path(config)
    if not p.exists():
        return DoctorFinding('ingest-perf', 'SKIP', 'no index')
    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL (see docstring)
        return DoctorFinding('ingest-perf', 'SKIP', f'open_db failed: {e}')
    try:
        # Key literal matches retrieval.indexer.INGEST_PERF_META (not imported:
        # doctor must not pull the indexer's model stack into its import graph).
        raw = storage.get_meta(conn, 'ingest_perf')
        # Best-effort residency attribution — read from the SAME open handle so a
        # WARN can name the mode the ingest ran under, making a spill regression
        # attributable. Never gates the ingest verdict: its own guard degrades to
        # no-attribution rather than SKIPping the throughput check.
        try:
            residency_raw = storage.get_meta(conn, 'residency_decision')
        except Exception:  # noqa: BLE001 -- attribution is optional, never fatal
            residency_raw = None
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL (see docstring)
        return DoctorFinding('ingest-perf', 'SKIP', f'meta read failed: {e}')
    finally:
        conn.close()
    if not raw:
        return DoctorFinding('ingest-perf', 'SKIP', 'no ingest telemetry recorded yet')
    try:
        rec = json.loads(raw)
        last = dict(rec.get('last') or {})
        best = dict(rec.get('best') or {})
    except (ValueError, TypeError, AttributeError):
        return DoctorFinding('ingest-perf', 'SKIP', 'unreadable ingest telemetry')
    slow = []
    for seg in ('embed', 'classify'):
        last_ms, best_ms = last.get(f'{seg}_ms'), best.get(f'{seg}_ms')
        if last_ms and best_ms and last_ms > _INGEST_PERF_WARN_FACTOR * best_ms:
            slow.append(f'{seg} {last_ms:.0f} ms/chunk (best {best_ms:.0f})')
    if slow:
        return DoctorFinding(
            'ingest-perf', 'WARN',
            f'last ingest ran >={_INGEST_PERF_WARN_FACTOR:.0f}x slower per chunk '
            f'than the best run under the same stack '
            f'({rec.get("sig", "?")}): {"; ".join(slow)}. Likely GPU batches '
            'spilling to CPU, a provider/driver fallback, or RAM-governor '
            f'throttling{_residency_mode_attribution(residency_raw)} — re-run the '
            'ingest and investigate if it persists.',
        )
    return DoctorFinding('ingest-perf', 'OK', 'ingest throughput within expected range')


def _residency_mode_attribution(residency_raw) -> str:
    """A neutral `` (built under residency mode `<mode>`)`` clause for a slow
    ingest, or ``''`` when the served index recorded no residency decision — so
    a spill regression is attributable to the mode it ran under."""
    if not residency_raw:
        return ''
    try:
        mode = json.loads(residency_raw).get('mode')
    except (ValueError, TypeError, AttributeError):
        return ''
    return f' (built under residency mode `{mode}`)' if mode else ''


def _residency_skip_age_clause(recorded_at) -> str:
    """A neutral `` (recorded …)`` suffix for a residency-skip marker, or ``''``
    when the timestamp is absent/unparseable. Coarse (m/h/d) and time-only — no
    hardware numbers."""
    if not recorded_at:
        return ''
    from datetime import UTC, datetime
    try:
        ts = datetime.fromisoformat(str(recorded_at))
    except (ValueError, TypeError):
        return ''
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    secs = (datetime.now(UTC) - ts).total_seconds()
    if secs < 0:
        return f' (recorded {recorded_at})'
    from daecore.doctor.checks._common import coarse_age

    return f' (recorded {coarse_age(secs)} ago)'


def _residency_skip_finding(config) -> DoctorFinding:
    """Surface a daemon-recorded residency skip.

    When an automatic background rebuild cannot fit the models on this host, the
    daemon never self-fences: it records a durable skip marker under
    ``<home>/state`` and waits for an operator ``daecore refresh``. Absent (the
    common case) → OK, quiet. Present → WARN carrying the record's neutral note +
    a coarse age so the pending refresh is visible.

    The shared reader (:func:`daecore.operations.resource_posture.read_daemon_residency_skip`)
    is tolerant and collapses BOTH absence and an unreadable/corrupt record to
    ``None``, so a corrupt marker reads as absent==OK (never a crash); absence
    and corruption are therefore not distinguished here.
    """
    from daecore.operations.resource_posture import read_daemon_residency_skip
    record = read_daemon_residency_skip(config)
    if not isinstance(record, dict):
        return DoctorFinding('build-residency', 'OK', 'no deferred index rebuild recorded')
    note = str(record.get('note') or 'an automatic index rebuild was deferred')
    return DoctorFinding(
        'build-residency', 'WARN', f'{note}{_residency_skip_age_clause(record.get("recorded_at"))}',
    )


def _residency_decision_finding(config) -> DoctorFinding:
    """Surface the residency decision recorded on the SERVED index.

    The build pipeline persists the residency decision (mode/rule/reason/…, plus
    an optional ``mid_build`` memory-pressure annotation) into ``daecore_meta``
    under ``residency_decision`` at finalization. This check mirrors
    :func:`_check_ingest_perf`: advisory-only, read-only, SKIPs on any read
    problem and never FAILs.

      - no index / no meta (older build) → SKIP
      - a ``mid_build`` annotation whose ``pressure`` flag is set (the embedder
        working set no longer fit at the classify→embed boundary) → WARN
      - mode ``offline-required`` recorded on a SERVED index → WARN (a
        live/served build should have run sequentially or under the offline fence)
      - mode coresident / sequential / sequential-cpu-classifier → OK

    Only the ``pressure`` flag drives the mid-build WARN: the pipeline writes the
    ``mid_build`` annotation on EVERY sequential build, so a clean reprobe
    (``pressure: false``) is a healthy sequential build, not a warning. The
    current build pipeline emits no ``fallback`` annotation.
    """
    p = _index_snapshot_path(config)
    if not p.exists():
        return DoctorFinding('build-residency', 'SKIP', 'no index')
    from daecore import storage
    try:
        conn = storage.open_db(str(p))
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL
        return DoctorFinding('build-residency', 'SKIP', f'open_db failed: {e}')
    try:
        raw = storage.get_meta(conn, 'residency_decision')
    except Exception as e:  # noqa: BLE001 -- advisory-only; never FAIL
        return DoctorFinding('build-residency', 'SKIP', f'meta read failed: {e}')
    finally:
        conn.close()
    if not raw:
        return DoctorFinding(
            'build-residency', 'SKIP', 'no residency decision recorded (older index)',
        )
    try:
        rec = json.loads(raw)
    except (ValueError, TypeError):
        return DoctorFinding('build-residency', 'SKIP', 'unreadable residency decision')
    if not isinstance(rec, dict):
        return DoctorFinding('build-residency', 'SKIP', 'unreadable residency decision')
    mode = str(rec.get('mode') or 'unknown')
    mid = rec.get('mid_build')
    pressure = isinstance(mid, dict) and (
        bool(mid.get('pressure')) or mid.get('embedder_fits') is False
    )
    if mode == 'offline-required':
        return DoctorFinding(
            'build-residency', 'WARN',
            'the served index records residency mode `offline-required`, which a '
            'live/served build should never reach — it should have run '
            'sequentially or under the exclusive offline maintenance path; '
            'inspect the build path.',
        )
    if pressure:
        return DoctorFinding(
            'build-residency', 'WARN',
            f'the served index built under residency mode `{mode}` recorded a '
            'mid-build memory-pressure annotation (the embedder working set no '
            'longer fit at the model boundary); a spill may have slowed the build.',
        )
    if mode in ('coresident', 'sequential', 'sequential-cpu-classifier'):
        return DoctorFinding(
            'build-residency', 'OK', f'served index built under residency mode `{mode}`',
        )
    return DoctorFinding(
        'build-residency', 'SKIP', f'unrecognized residency mode `{mode}`',
    )


def _check_build_residency(config) -> DoctorFinding:
    """Residency posture of the served index plus any deferred rebuild.

    One row answers "did model residency constrain the index this host
    serves?": the residency decision recorded on the SERVED index, and the
    daemon's durable rebuild-deferral marker. Advisory-only — the worst
    combined status is WARN, and a decision-side SKIP (no index, older
    build) composes with a quiet deferral probe rather than hiding it.
    """
    decision = _residency_decision_finding(config)
    deferral = _residency_skip_finding(config)
    arms = (decision, deferral)
    worst = max(arms, key=lambda finding: doctor_status_rank(finding.status))
    actionable = [
        finding.message
        for finding in arms
        if doctor_status_rank(finding.status) >= doctor_status_rank('INFO')
    ]
    if actionable:
        return DoctorFinding(
            'build-residency', worst.status, '; '.join(actionable),
        )
    if decision.status == 'OK':
        return DoctorFinding('build-residency', 'OK', decision.message)
    return DoctorFinding(
        'build-residency', 'SKIP',
        f'{decision.message}; no deferred index rebuild recorded',
    )
