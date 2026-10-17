"""delta.delta_update_for_file — chunk-level incremental updates.

Encrypted vector storage with a deterministic release-model test double. The model
delivery contract is tested separately; this module locks delta behavior:

  - Path round-trip: watchdog-reported absolute paths match DB-stored
    `source_path` after `normalize_source_path`. Mismatch silently
    appears as "all chunks new" with no log line, which is the
    highest-impact failure mode covered here.
  - Atomicity: DELETE + INSERT for one file commits as one transaction.
  - Action labels: created / modified / deleted / no_match / no_chunks
    are stable contract surface for the SSE consumer.
  - Meta bumps: `indexed_at` and `rebuild_nonce` move on every applied
    delta so `index_is_stale` doesn't false-positive on next start.
"""
from __future__ import annotations

import os
import sqlite3
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pytest

from daecore.config import ArchiveConfig, Config, DiscoveryConfig, LiveReindexConfig, SourceConfig
from daecore.inference import profile as execution_profile
from daecore.inference.roles import classifier as classifier_role
from daecore.retrieval import delta, freshness, workspace_resolution
from daecore.retrieval.build import global_build
from daecore.retrieval.build import source as build_source
from daecore.storage.index import connections, metadata, model_policy
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)
from tests._helpers.model_stubs import model_free_release_stack

_WSID = "ws-a"

# Deltas must resolve the generation pointer before their existence gate;
# the bare index.db is retired under the generational layout.


def _make_config(repo: Path) -> Config:
    # The global seed and later delta share one workspace identity.
    return Config(
        repo_root=repo,
        config_path=None,
        index_path=repo / "index.db",
        memory_root=repo / ".daecore" / "memory",
        embedder_model=model_policy.DEFAULT_EMBED_MODEL,
        reranker_model=model_policy.DEFAULT_RERANKER_MODEL,
        sources=(
            SourceConfig(
                name="docs",
                path_glob="docs/**/*.md",
                parser="auto",
                recursive=True,
            ),
        ),
        live_reindex=LiveReindexConfig(),
        discovery=DiscoveryConfig(cascade=False),
        workspace_id=_WSID,
    )


@pytest.fixture(autouse=True)
def _model_free_delta_boundary(monkeypatch):
    """Keep delta tests offline while preserving the release model identity."""
    with model_free_release_stack(monkeypatch=monkeypatch):
        yield


def _seed(cfg: Config) -> dict:
    """Seed one in-memory workspace config through the global build core."""
    if load_registry() is None or load_registry().get(cfg.workspace_id) is None:
        register_workspace(
            WorkspaceEntry(
                workspace_id=cfg.workspace_id,
                display_name=cfg.workspace_id,
                root_path=str(cfg.repo_root),
                added_at="2026-06-20T00:00:00Z",
            )
        )
        # A registered workspace makes the home "established": the authority
        # file must exist with the matching stanza (the resolver is patched
        # here, so an empty stanza carries the contract).
        from tests._authority_fixtures import sync_authority_with_registry
        sync_authority_with_registry()
    with mock.patch.object(workspace_resolution, "resolve_workspace_config", return_value=cfg):
        return global_build.build_global_index(cfg, load_registry())


def _chunk_count(db_path: Path) -> int:
    # Resolve the encrypted, generation-addressed serving index.
    conn = connections.open_db(db_path)
    try:
        return conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        conn.close()


def _meta(db_path: Path, key: str) -> str | None:
    # open_db installs its own (sqlcipher-compatible) row factory; the stdlib
    # sqlite3.Row cannot wrap a sqlcipher cursor.
    conn = connections.open_db(db_path)
    try:
        return metadata.get_meta(conn, key)
    finally:
        conn.close()


# 30-char-min body required by `_build_section_chunks`. Use a fixed
# template so chunk_id is reproducible across tests.
LONG_BODY_A = "Section content body long enough to clear the threshold for chunking."
LONG_BODY_B = "Second section body equally long to keep section build path stable."
LONG_BODY_C = "Third section body added during a modify-flow assertion in tests."


class DeltaUpdateTests:
    """Foundation tests — covers the five action paths."""

    def setup_method(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.f = self.repo / "docs" / "lessons.md"
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n"
        )
        self.cfg = _make_config(self.repo)
        _seed(self.cfg)
        assert _chunk_count(self.cfg.index_path) == 2

    def teardown_method(self) -> None:
        self._tmp.cleanup()

    def test_no_change_yields_no_chunks_action(self) -> None:
        """File untouched → all chunks unchanged, no inserts/deletes."""
        r = delta.delta_update_for_file(self.cfg, self.f)
        assert r["action"] == "no_chunks"
        assert r["inserted"] == 0
        assert r["deleted"] == 0
        assert r["unchanged"] == 2

    def test_modify_inserts_new_section(self) -> None:
        """Adding an H2 → exactly that one chunk re-embeds + inserts."""
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n"
            f"## H2 B\n\n{LONG_BODY_B}\n\n"
            f"## H2 C\n\n{LONG_BODY_C}\n"
        )
        r = delta.delta_update_for_file(self.cfg, self.f)
        assert r["action"] == "modified"
        assert r["inserted"] == 1
        assert r["deleted"] == 0
        assert r["unchanged"] == 2
        assert _chunk_count(self.cfg.index_path) == 3

    def test_delete_file_removes_all_its_chunks(self) -> None:
        """File gone from disk → all rows where source_path matches dropped."""
        self.f.unlink()
        r = delta.delta_update_for_file(self.cfg, self.f)
        assert r["action"] == "deleted"
        assert r["deleted"] == 2
        assert _chunk_count(self.cfg.index_path) == 0

    def test_startup_change_sweep_includes_a_file_deleted_while_offline(self) -> None:
        """A daemon replacement cannot strand rows deleted during downtime."""
        self.f.unlink()

        changed = freshness.files_changed_since_indexed(self.cfg).paths

        assert self.f.resolve() in changed

    @pytest.mark.parametrize('sibling_publication', [False, True])
    def test_old_timestamp_edit_is_found_and_clears_after_its_own_delta(self, sibling_publication) -> None:
        assert freshness.workspace_matches_index(self.cfg)
        before = self.f.stat()
        self.f.write_text(f'## Changed\n\n{LONG_BODY_C}\n')
        os.utime(self.f, ns=(before.st_atime_ns, before.st_mtime_ns))
        if sibling_publication:
            sibling = self.f.with_name('sibling.md')
            sibling.write_text(f'## Sibling\n\n{LONG_BODY_B}\n')
            delta.delta_update_for_file(self.cfg, sibling)
        assert self.f.resolve() in freshness.files_changed_since_indexed(self.cfg).paths
        assert not freshness.workspace_matches_index(self.cfg)
        assert delta.delta_update_for_file(self.cfg, self.f)['action'] == 'modified'
        assert freshness.files_changed_since_indexed(self.cfg).paths == ()
        assert freshness.workspace_matches_index(self.cfg)

    def test_an_mtime_only_touch_is_current_when_its_bytes_still_match(self) -> None:
        future = time.time() + 120
        os.utime(self.f, (future, future))
        assert freshness.files_changed_since_indexed(self.cfg).paths == ()
        assert freshness.workspace_matches_index(self.cfg)

    def test_overlapping_sources_become_current_after_the_owning_delta(self) -> None:
        cfg = replace(self.cfg, sources=(*self.cfg.sources, replace(self.cfg.sources[0], name='overlap')))
        _seed(cfg)
        assert freshness.workspace_matches_index(cfg)
        self.f.write_text(f'## Changed\n\n{LONG_BODY_C}\n')
        delta.delta_update_for_file(cfg, self.f)
        assert freshness.workspace_matches_index(cfg)
        conn = connections.open_db(cfg.index_path)
        try:
            # A later matching source's current bytes cannot vouch for the
            # actual owner's stale receipt after a source-policy change.
            conn.execute("UPDATE ingestion_report_entries SET input_content_sha256=? "
                         "WHERE entry_kind='parser' AND source_name='docs'", ('0' * 64,))
            conn.commit()
        finally:
            conn.close()
        assert not freshness.workspace_matches_index(cfg)

    def test_missing_input_hash_requires_replay_even_with_an_old_timestamp(self) -> None:
        conn = connections.open_db(self.cfg.index_path)
        try:
            conn.execute("UPDATE ingestion_report_entries SET input_content_sha256=NULL WHERE entry_kind='parser'")
            conn.commit()
        finally:
            conn.close()
        assert self.f.resolve() in freshness.files_changed_since_indexed(self.cfg).paths
        assert not freshness.workspace_matches_index(self.cfg)

    def test_declared_records_outside_discovery_keep_their_own_content_evidence(self) -> None:
        from daecore.admission.cascade import AdmissionReport
        from daecore.admission.discovery import capture_discovery_inventory

        records = self.repo / 'records'
        records.mkdir()
        first, sibling = records / 'first.csv', records / 'sibling.csv'
        for path in (first, sibling):
            path.write_text('id,content\n1,The original record is detailed enough to index.\n')
        self.f.unlink()
        inventory = capture_discovery_inventory(self.repo, ignore_rules=())
        assert inventory.complete and not inventory.candidates
        identities = freshness.discovery.current_admission_identities(self.cfg.embedder_model)
        report = AdmissionReport(self.repo, (), (), (), discovery_inventory=inventory,
                                 **{f'{key}_fingerprint': value for key, value in identities.items()})
        cfg = replace(self.cfg, sources=(SourceConfig(
            name='records', path_glob='records/*.csv', parser='auto'),),
            discovery=DiscoveryConfig(cascade=True), admission_report=report, discovery_inventory=inventory)
        _seed(cfg)
        assert all(not item.rel_path.endswith('.csv') for item in cfg.discovery_inventory.candidates)
        assert freshness.workspace_matches_index(cfg), (
            freshness.files_changed_since_indexed(cfg),
            freshness.discovery.discovery_inventory_drift(cfg, _meta(cfg.index_path,
                freshness.discovery.ws_discovery_inventory_key(cfg.workspace_id))))
        stamp = first.stat()
        first.write_text('id,content\n1,These changed record bytes retain the older timestamp.\n')
        os.utime(first, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        sibling.write_text('id,content\n1,Publishing a sibling must not claim the first record changed too.\n')
        delta.delta_update_for_file(cfg, sibling)
        assert not freshness.workspace_matches_index(cfg)
        delta.delta_update_for_file(cfg, first)
        assert freshness.workspace_matches_index(cfg)

    def test_sweep_reads_one_inventory_and_hashes_each_known_file_once(self) -> None:
        opened, hashed = [], []
        open_db, digest = connections.open_db_readonly, freshness.sha256_file

        def read(*args, **kwargs):
            opened.append(args)
            return open_db(*args, **kwargs)

        def hash_file(path):
            hashed.append(path)
            return digest(path)

        with (mock.patch.object(connections, 'open_db_readonly', side_effect=read),
              mock.patch.object(freshness, 'sha256_file', side_effect=hash_file)):
            report = freshness.files_changed_since_indexed(self.cfg)
        assert report.paths == () and not report.degraded
        assert len(opened) == 1 and hashed == [self.f]

    @pytest.mark.parametrize('failure', ['unreadable', 'changes-during-read'])
    def test_a_failed_or_unstable_hash_cannot_claim_the_file_is_current(self, failure) -> None:
        digest = freshness.sha256_file

        def changed(path):
            if failure == 'unreadable':
                raise PermissionError('source temporarily unavailable')
            result = digest(path)
            path.write_text(path.read_text() + 'Changed while the scan was reading.\n')
            return result

        with mock.patch.object(freshness, 'sha256_file', side_effect=changed):
            report = freshness.files_changed_since_indexed(self.cfg)
        assert report.paths == (self.f,)
        if failure == 'unreadable':
            assert report.degraded == ('content',)
        delta.delta_update_for_file(self.cfg, self.f)
        assert freshness.workspace_matches_index(self.cfg)

    def test_startup_change_sweep_replays_both_sides_of_an_offline_rename(self) -> None:
        """A rename preserves mtime, so inventory identity must find the new path."""
        moved = self.repo / "docs" / "renamed.md"
        original_mtime = self.f.stat().st_mtime_ns
        self.f.rename(moved)
        assert moved.stat().st_mtime_ns == original_mtime

        changed = freshness.files_changed_since_indexed(self.cfg).paths

        assert self.f.resolve() in changed
        assert moved.resolve() in changed

    def test_startup_change_sweep_does_not_rebase_another_workspace(self) -> None:
        """Another workspace's missing path belongs under its own root."""
        conn = connections.open_db(self.cfg.index_path)
        try:
            conn.execute(
                "UPDATE chunks SET workspace_id = 'ws-b', "
                "source_path = 'foreign/missing.md' "
                "WHERE rowid = (SELECT MIN(rowid) FROM chunks)"
            )
            conn.commit()
        finally:
            conn.close()

        changed = freshness.files_changed_since_indexed(self.cfg).paths

        assert (self.repo / "foreign" / "missing.md").resolve() not in changed

    def test_startup_change_sweep_with_unknown_scope_returns_no_index_inventory(self) -> None:
        conn = connections.open_db(self.cfg.index_path)
        try:
            conn.execute(
                "UPDATE chunks SET workspace_id = 'ws-b', "
                "source_path = 'foreign/missing.md' "
                "WHERE rowid = (SELECT MIN(rowid) FROM chunks)"
            )
            conn.commit()
        finally:
            conn.close()

        changed = freshness.files_changed_since_indexed(
            replace(self.cfg, workspace_id=None),
        ).paths

        assert (self.repo / "foreign" / "missing.md").resolve() not in changed

    def test_startup_change_sweep_reports_its_substages(self) -> None:
        report = freshness.files_changed_since_indexed(self.cfg)

        assert report.enumerated == 1
        assert set(report.substages) == {"enumeration_ms", "stat_ms", "compare_ms"}
        assert all(value >= 0.0 for value in report.substages.values())

    def test_startup_change_sweep_remembers_a_parsed_zero_chunk_file(self) -> None:
        """A file that projects to no chunks is not re-detected as new each start."""
        empty = self.repo / "docs" / "heading-only.md"
        empty.write_text("# Heading only\n")
        r = delta.delta_update_for_file(self.cfg, empty)
        assert r["inserted"] == 0
        assert _chunk_count(self.cfg.index_path) == 2

        for _ in range(2):
            report = freshness.files_changed_since_indexed(self.cfg)
            assert empty.resolve() not in report.paths

    def test_startup_change_sweep_reattempts_an_unsettled_parse(self) -> None:
        """An unreadable, malformed, or unsupported parse is not settled.

        Unsupported belongs with the transient verdicts: a size limit or a
        missing optional parser extra is a property of the installation, and
        the file must be re-attempted once that changes.
        """
        from daecore.storage.index.ingestion_reports import (
            finalize_ingestion_report,
            read_ingestion_report_entries,
            upsert_ingestion_entries,
        )

        empty = self.repo / "docs" / "heading-only.md"
        empty.write_text("# Heading only\n")
        delta.delta_update_for_file(self.cfg, empty)
        assert empty.resolve() not in freshness.files_changed_since_indexed(self.cfg).paths

        for disposition in ("unreadable", "malformed", "unsupported"):
            conn = connections.open_db(self.cfg.index_path)
            try:
                (entry,) = read_ingestion_report_entries(conn, workspace_id=_WSID,
                                                        entry_kind='parser', source_path='docs/heading-only.md')
                upsert_ingestion_entries(conn, [replace(entry, parser_disposition=disposition)])
                finalize_ingestion_report(conn, _WSID)
                conn.commit()
            finally:
                conn.close()

            assert empty.resolve() in freshness.files_changed_since_indexed(self.cfg).paths, disposition
            assert delta.unchanged_source_projection(self.cfg, empty) is None
            delta.delta_update_for_file(self.cfg, empty)
            assert empty.resolve() not in freshness.files_changed_since_indexed(self.cfg).paths
            assert delta.unchanged_source_projection(self.cfg, empty)['content_unchanged'] is True

    def test_startup_change_sweep_keeps_mtime_replay_when_the_inventory_is_unreadable(self) -> None:
        """An index whose inventory cannot be read still replays edits.

        The shared seeded index stays intact; the unreadable inventory (an
        older generation without the parser-entry table, a locked read) is
        simulated by denying the inventory query at the database boundary.
        """
        edited = self.f
        future = time.time() + 120
        os.utime(edited, (future, future))

        refused = []
        open_db = connections.open_db_readonly

        def unreadable_inventory(*args, **kwargs):
            conn = open_db(*args, **kwargs)

            def authorize(action, table, column, *_rest):
                if action == sqlite3.SQLITE_READ and table == 'chunks' and column == 'source_path':
                    refused.append(table)
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            conn.set_authorizer(authorize)
            return conn

        with mock.patch.object(connections, 'open_db_readonly', side_effect=unreadable_inventory):
            report = freshness.files_changed_since_indexed(self.cfg)
        assert refused

        # The edit replays through the watermark; nothing is called new or
        # deleted on the strength of an inventory that could not be read, and
        # the report says which read it went without.
        assert ([p.resolve() for p in report.paths]) == [edited.resolve()]
        assert report.degraded == ('inventory',)

    def test_startup_change_sweep_replays_a_deleted_zero_chunk_file_once(self) -> None:
        """Deleting a remembered zero-chunk file is replayed, then forgotten."""
        empty = self.repo / "docs" / "heading-only.md"
        empty.write_text("# Heading only\n")
        delta.delta_update_for_file(self.cfg, empty)
        empty.unlink()

        first = freshness.files_changed_since_indexed(self.cfg)
        assert empty.resolve() in first.paths
        r = delta.delta_update_for_file(self.cfg, empty)
        assert r["action"] == "deleted"
        second = freshness.files_changed_since_indexed(self.cfg)
        assert empty.resolve() not in second.paths

    def test_delta_flags_unchanged_content_against_the_previous_parse(self) -> None:
        """An mtime-only touch is flagged; a real edit and a new file are not."""
        touched = delta.delta_update_for_file(self.cfg, self.f)
        assert touched["content_unchanged"] is True

        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n\n"
            f"## H2 C\n\n{LONG_BODY_C}\n"
        )
        edited = delta.delta_update_for_file(self.cfg, self.f)
        assert edited["content_unchanged"] is False

        fresh = self.repo / "docs" / "fresh.md"
        fresh.write_text(f"## Fresh\n\n{LONG_BODY_A}\n")
        created = delta.delta_update_for_file(self.cfg, fresh)
        assert created["content_unchanged"] is False

        self.f.unlink()
        deleted = delta.delta_update_for_file(self.cfg, self.f)
        assert deleted["content_unchanged"] is None

    def test_create_new_file_inserts_chunks(self) -> None:
        """A second file under the same source glob picks up its own chunks."""
        new_file = self.repo / "docs" / "fresh.md"
        new_file.write_text(f"## Fresh\n\n{LONG_BODY_A}\n")
        r = delta.delta_update_for_file(self.cfg, new_file)
        assert r["action"] == "created"
        assert r["inserted"] == 1
        assert _chunk_count(self.cfg.index_path) == 3

    def test_off_glob_file_yields_no_match(self) -> None:
        """File outside any source glob → no_match, DB untouched."""
        outside = self.repo / "elsewhere.md"
        outside.write_text(f"## Off\n\n{LONG_BODY_A}\n")
        r = delta.delta_update_for_file(self.cfg, outside)
        assert r["action"] == "no_match"
        assert _chunk_count(self.cfg.index_path) == 2


class PathRoundTripTests:
    """Watchdog reports OS-native absolute paths; the DB stores POSIX
    repo-relative form via `parsers.relpath`. Mismatch silently corrupts
    the diff, so this locks the load-bearing round trip.
    Round-trip locked here so any normalize_source_path drift fails fast.
    """

    def test_normalize_matches_stored_source_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "lessons.md"
            f.write_text(f"## H2\n\n{LONG_BODY_A}\n")
            cfg = _make_config(repo)
            _seed(cfg)

            # What's stored in the DB?
            conn = connections.open_db(cfg.index_path)
            stored = conn.execute(
                "SELECT DISTINCT source_path FROM chunks"
            ).fetchall()[0][0]
            conn.close()
            assert stored == "docs/lessons.md"

            # What does normalize_source_path produce given the absolute
            # path watchdog would report?
            normalized = build_source.normalize_source_path(f, repo)
            assert normalized == stored


class FrontmatterOnlyEditRestampsUnchangedChunksTests:
    """A frontmatter-only edit (date:/authority:, identical body) changes no
    chunk content, so the H2 section chunks survive as `unchanged` (no inserts).
    The delta path must still re-stamp their facet + corpus_date columns from
    the NEW frontmatter — otherwise the index is marked fresh while carrying
    stale metadata and never auto-repairs until a full rebuild. This is the seam
    the chunk-level delta tests above missed (they only asserted on inserts).
    """

    _BODY = (
        "## Note\n\nThis section body is long enough to clear the chunking "
        "threshold and stays byte-identical across the frontmatter edit.\n"
    )

    def _doc(self, date: str, *, sealed: bool = False) -> str:
        status = "status: sealed\n" if sealed else ""
        return f"---\ndate: {date}\n{status}---\n\n{self._BODY}"

    def _h2_row(self, db_path: Path):
        conn = connections.open_db(db_path)
        try:
            # The H2 'Note' section chunk — stable across the frontmatter edit.
            return conn.execute(
                "SELECT id, corpus_date, corpus_state FROM chunks "
                "WHERE section_path = '## Note'"
            ).fetchone()
        finally:
            conn.close()

    def test_frontmatter_only_edit_restamps_unchanged_chunk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            f.write_text(self._doc("2024-01-01"), encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            before = self._h2_row(cfg.index_path)
            assert before["corpus_date"] == "2024-01-01"
            assert before["corpus_state"] == "live"
            h2_id = before["id"]

            # Edit ONLY the frontmatter; the H2 body is byte-identical, so the
            # H2 chunk id does not change -> it is an `unchanged` chunk.
            f.write_text(self._doc("2026-05-31", sealed=True), encoding="utf-8")
            result = delta.delta_update_for_file(cfg, f)

            # The H2 chunk was not re-inserted (its content is unchanged); the
            # only inserts/deletes are the preamble chunk that carries the
            # frontmatter text.
            assert result["unchanged"] >= 1

            after = self._h2_row(cfg.index_path)
            assert after["id"] == h2_id, "H2 chunk id must be stable"
            # The load-bearing assertions: the surviving chunk now carries the
            # NEW frontmatter-derived corpus_date and corpus_state, not the stale.
            assert after["corpus_date"] == "2026-05-31"
            assert after["corpus_state"] == "sealed"

            # A source-only header edit can also restore the same passage.
            f.write_text(self._doc("2026-05-31"), encoding="utf-8")
            result = delta.delta_update_for_file(cfg, f)
            restored = self._h2_row(cfg.index_path)
            assert restored['id'] == h2_id
            assert restored['corpus_state'] == 'live'
            assert result['facets_restamped']

    def test_corpus_state_flip_signals_facets_restamped(self) -> None:
        # A facet-FILTER column flip (corpus_state live->sealed) on an
        # otherwise-unchanged chunk must set `facets_restamped` so the watcher
        # invalidates the searcher's facet-rowid cache. The seal arrives via
        # config (`sealed_globs`) with byte-identical file content, so the
        # delta sees zero inserts/deletes — only the facet column moved.
        import dataclasses

        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            f.write_text(self._BODY, encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            sealed_cfg = dataclasses.replace(
                cfg,
                sources=tuple(
                    dataclasses.replace(src, sealed_globs=("docs/note.md",))
                    for src in cfg.sources
                ),
            )
            result = delta.delta_update_for_file(sealed_cfg, f)
            assert result["inserted"] == 0
            assert result["deleted"] == 0
            assert result["unchanged"] >= 1
            assert result["facets_restamped"]

            # Workspace exceptions also apply to declared sources, even when
            # their explicit sealing rule remains in place and bytes do not change.
            restored_cfg = dataclasses.replace(
                sealed_cfg, archive=ArchiveConfig(live_globs=('docs/note.md',)),
            )
            restored = delta.delta_update_for_file(restored_cfg, f)
            assert restored['inserted'] == 0
            assert restored['deleted'] == 0
            assert restored['facets_restamped']
            assert self._h2_row(cfg.index_path)['corpus_state'] == 'live'

    def test_byte_identical_rewrite_does_not_signal_restamp(self) -> None:
        # A no-op editor save (identical bytes) re-stamps the same values, so
        # no facet-filter column moved -> facets_restamped stays False, sparing
        # an unnecessary vocab-cache invalidation on every file touch.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            doc = "---\ndate: 2024-01-01\n---\n\n" + self._BODY
            f.write_text(doc, encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)

            f.write_text(doc, encoding="utf-8")  # identical
            result = delta.delta_update_for_file(cfg, f)
            assert result["inserted"] == 0
            assert result["deleted"] == 0
            assert not result["facets_restamped"]

    def test_index_not_marked_fresh_while_facets_stale(self) -> None:
        # After the frontmatter edit + delta, an index_is_stale check must not
        # find the just-updated chunk carrying stale metadata. We assert the
        # stamped value directly (the re-stamp ran inside the same transaction
        # that bumped indexed_at), so a "fresh" index is also a correct one.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "note.md"
            f.write_text(self._doc("2024-01-01"), encoding="utf-8")
            cfg = _make_config(repo)
            _seed(cfg)
            nonce_before = _meta(cfg.index_path, 'rebuild_nonce')

            f.write_text(self._doc("2026-05-31", sealed=True), encoding="utf-8")
            delta.delta_update_for_file(cfg, f)

            # Publication remains valid, its invalidation marker advances, and
            # the surviving passage carries the current facets.
            assert _meta(cfg.index_path, "indexed_at") is not None
            nonce_after = _meta(cfg.index_path, 'rebuild_nonce')
            assert nonce_after is not None
            assert nonce_after != nonce_before
            after = self._h2_row(cfg.index_path)
            assert after["corpus_date"] == "2026-05-31"
            assert after["corpus_state"] == "sealed"


class FreshnessWatermarkTests:
    """A delta must bump `indexed_at` and `rebuild_nonce` so the next
    process restart's `index_is_stale` check doesn't trigger an
    unnecessary background-rebuild on top of the already-applied delta.
    """

    def test_delta_bumps_indexed_at_and_rebuild_nonce(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            (repo / "docs").mkdir()
            f = repo / "docs" / "lessons.md"
            f.write_text(f"## H2\n\n{LONG_BODY_A}\n")
            cfg = _make_config(repo)
            _seed(cfg)

            indexed_at_before = _meta(cfg.index_path, "indexed_at")
            nonce_before = _meta(cfg.index_path, "rebuild_nonce")

            f.write_text(
                f"## H2\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n"
            )
            # Stamp the delta ten seconds after the seed, so the watermark
            # must move without waiting for the wall clock to tick.
            import time as _time
            real_time = _time.time
            with mock.patch('time.time', lambda: real_time() + 10):
                delta.delta_update_for_file(cfg, f)

            indexed_at_after = _meta(cfg.index_path, "indexed_at")
            nonce_after = _meta(cfg.index_path, "rebuild_nonce")
            assert indexed_at_after != indexed_at_before
            assert nonce_after != nonce_before


class UnchangedProjectionShortCircuitTests:
    """The watcher's bytes check answers a projected file whose bytes did not
    change without a delta, so a read-triggered or touched file costs no
    admission, no classification, and no index write."""

    def setup_method(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.f = self.repo / "docs" / "lessons.md"
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n"
        )
        self.cfg = _make_config(self.repo)
        _seed(self.cfg)

    def teardown_method(self) -> None:
        self._tmp.cleanup()

    def test_touched_file_is_answered_without_a_delta(self) -> None:
        nonce_before = _meta(self.cfg.index_path, "rebuild_nonce")
        os.utime(self.f, None)  # the mtime moves, the bytes do not

        result = delta.unchanged_source_projection(self.cfg, self.f)

        assert result is not None
        assert result["action"] == "no_chunks"
        assert result["content_unchanged"] is True
        assert result["unchanged"] == 2
        assert result["chunk_count"] == 2
        assert (result["inserted"], result["deleted"]) == (0, 0)
        assert result["source_path"] == "docs/lessons.md"
        assert _meta(self.cfg.index_path, "rebuild_nonce") == nonce_before

    def test_changed_new_and_deleted_files_fall_through_to_the_delta(self) -> None:
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 C\n\n{LONG_BODY_C}\n"
        )
        assert delta.unchanged_source_projection(self.cfg, self.f) is None

        fresh = self.repo / "docs" / "fresh.md"
        fresh.write_text(f"## Fresh\n\n{LONG_BODY_A}\n")
        assert delta.unchanged_source_projection(self.cfg, fresh) is None

        self.f.unlink()
        assert delta.unchanged_source_projection(self.cfg, self.f) is None

    def test_an_unreadable_index_is_not_an_answer(self) -> None:
        cfg = replace(self.cfg, index_path=self.repo / "nowhere" / "index.db")
        assert delta.unchanged_source_projection(cfg, self.f) is None

    def test_a_file_another_source_now_owns_falls_through(self) -> None:
        """A renamed or reordered `[[sources]]` block re-projects its file
        under the new owner even when the bytes did not change."""
        renamed = replace(
            self.cfg, sources=(replace(self.cfg.sources[0], name="renamed"),),
        )
        assert delta.unchanged_source_projection(renamed, self.f) is None
        assert delta.unchanged_source_projection(self.cfg, self.f) is not None

    def test_the_answer_never_takes_a_write_handle(self) -> None:
        with mock.patch.object(
            connections, "open_db", side_effect=AssertionError("write handle"),
        ):
            assert delta.unchanged_source_projection(self.cfg, self.f) is not None

    def test_a_stale_embedding_identity_is_left_to_the_delta(self) -> None:
        """The delta refuses an index whose embedding identity moved and the
        watcher pauses on that refusal; a replay must not hide the drift."""
        with mock.patch.object(
            execution_profile, "embed_compat_mismatch", return_value="contract moved",
        ):
            assert delta.unchanged_source_projection(self.cfg, self.f) is None


class _CountingClassifier:
    """A classifier that records every section it is asked to stamp."""

    version = "stub@1"
    tau_version = "stub-tau"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def classify_batch(self, texts, *, on_progress=None):
        from daecore.inference.roles.classifier import FacetStamps

        self.seen.extend(texts)
        return [
            FacetStamps(
                content_types=("mechanism",),
                posteriors={"mechanism": 0.7},
                classifier_version=self.version,
                tau_version=self.tau_version,
            )
            for _ in texts
        ]


class DeltaStampReuseTests:
    """An edit re-classifies only the sections whose content changed; the
    sections that survived keep the stamps the index already holds."""

    def setup_method(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self._tmp.name).resolve()
        (self.repo / "docs").mkdir()
        self.f = self.repo / "docs" / "lessons.md"
        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n"
        )
        self.cfg = _make_config(self.repo)
        self.classifier = _CountingClassifier()
        with mock.patch.object(classifier_role, "load_default", return_value=self.classifier):
            _seed(self.cfg)

    def teardown_method(self) -> None:
        self._tmp.cleanup()

    def _stamped_versions(self) -> set[str | None]:
        conn = connections.open_db(self.cfg.index_path)
        try:
            rows = conn.execute(
                "SELECT classifier_version FROM chunks WHERE source_path = ?",
                ("docs/lessons.md",),
            ).fetchall()
        finally:
            conn.close()
        return {row[0] for row in rows}

    def test_reconciliation_delta_does_not_keep_a_resident_classifier(self):
        self.f.write_text(f'## Updated section\n\n{LONG_BODY_A}\n\n{LONG_BODY_B}\n')
        with mock.patch.object(
            classifier_role, "load_default", return_value=self.classifier,
        ) as load:
            delta.delta_update_for_file(self.cfg, self.f)
        load.assert_called_once_with(providers=None, resident=False)

    def test_only_the_new_section_reaches_the_classifier(self) -> None:
        assert len(self.classifier.seen) == 2, "seed stamps both sections"
        assert self._stamped_versions() == {"stub@1"}
        self.classifier.seen.clear()

        self.f.write_text(
            f"## H2 A\n\n{LONG_BODY_A}\n\n## H2 B\n\n{LONG_BODY_B}\n\n"
            f"## H2 C\n\n{LONG_BODY_C}\n"
        )
        with mock.patch.object(classifier_role, "load_default", return_value=self.classifier):
            result = delta.delta_update_for_file(self.cfg, self.f)

        assert result["inserted"] == 1
        assert result["unchanged"] == 2
        assert len(self.classifier.seen) == 1
        assert LONG_BODY_C in self.classifier.seen[0]
        assert self._stamped_versions() == {"stub@1"}
        assert _chunk_count(self.cfg.index_path) == 3

    def test_a_touched_file_never_reaches_the_classifier(self) -> None:
        self.classifier.seen.clear()
        os.utime(self.f, None)
        with mock.patch.object(classifier_role, "load_default", return_value=self.classifier):
            result = delta.delta_update_for_file(self.cfg, self.f)
        assert result["action"] == "no_chunks"
        assert self.classifier.seen == []


@pytest.fixture(autouse=True)
def _ambient_operation_authority(index_and_store_write_authority):
    """Run every test in this module under the registered store+index
    write capability; index builds and store seeding reach guarded
    writers that refuse without an admitted operation. Autouse, so it is
    active before each class's setup_method seeds its index."""
    yield
