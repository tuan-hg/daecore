"""Indexer projection into the generation-scoped ingestion report."""
from __future__ import annotations

import hashlib
import os
from dataclasses import replace
from pathlib import Path

import pytest

from daecore.admission.cascade import AdmissionReport, FileVerdict
from daecore.admission.discovery import CandidateFingerprint, DiscoveryInventory
from daecore.config import (
    Config,
    SourceConfig,
)
from daecore.filesystem_walk import physical_path
from daecore.parsers.auto import parse_auto_outcome
from daecore.retrieval.build import ingestion_report as build_report
from daecore.storage.index import chunk_projection, connections, ingestion_reports


def _config(tmp_path: Path, *, report=None, origin="declared") -> Config:
    subtype = "convention" if origin == "discovered" else None
    return Config(
        repo_root=tmp_path,
        config_path=None,
        index_path=tmp_path / "index.db",
        embedder_model="test-embedder",
        reranker_model="test-reranker",
        sources=(
            SourceConfig(
                name="docs",
                path="docs",
                files=("/*.md",),
                parser="auto",
                origin=origin,
                origin_subtype=subtype,
            ),
        ),
        workspace_id="ws-a",
        admission_report=report,
    )


def test_declared_parse_produces_matching_admission_and_parser_entries(tmp_path):
    path = tmp_path / "docs" / "guide.md"
    path.parent.mkdir()
    path.write_text(
        "# Guide\n\nThis operational guide explains how to configure, run, "
        "and verify the system safely. It includes enough detail for retrieval.\n",
        encoding="utf-8",
    )
    config = _config(tmp_path)
    source = config.sources[0]
    outcome = parse_auto_outcome(path, source.name, {}, tmp_path)

    entries = build_report.ingestion_entries_for_parse(
        config,
        source,
        path,
        outcome,
        outcome.chunks,
    )

    assert [entry.entry_kind for entry in entries] == ["admission", "parser"]
    assert entries[0].stage == "declared"
    assert entries[0].origin == "declared"
    assert entries[0].input_content_sha256 == outcome.input_content_hash
    assert entries[1].parser_disposition == "parsed"
    assert entries[1].chunk_count == len(outcome.chunks)


def test_parser_evidence_names_post_filter_zero_chunks(tmp_path):
    path = tmp_path / "docs" / "guide.md"
    path.parent.mkdir()
    path.write_text(
        "# Guide\n\nUseful operational guidance that the parser emits.\n",
        encoding="utf-8",
    )
    config = _config(tmp_path)
    source = config.sources[0]
    outcome = parse_auto_outcome(path, source.name, {}, tmp_path)
    assert outcome.chunks

    entries = build_report.ingestion_entries_for_parse(
        config,
        source,
        path,
        outcome,
        [],
    )

    parser = entries[-1]
    assert parser.chunk_count == 0
    assert parser.parser_disposition == "empty"
    assert parser.reason == "all_chunks_removed_by_security_filter"

    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        ingestion_reports.begin_ingestion_report(
            conn,
            workspace_id=config.workspace_id,
            admission_snapshot_sha256=None,
            ignore_sha256=None,
            source_manifest_sha256="a" * 64,
            enumeration_complete=True,
            enumeration_error=None,
            directories_seen=0,
            files_seen=1,
            prototype_fingerprint=None,
            embedder_fingerprint=config.embedder_model,
        )
        ingestion_reports.upsert_ingestion_entries(conn, entries)
        conn.commit()
    finally:
        conn.close()


def test_discovered_parse_reuses_hash_bound_admission_decision(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("## Guide\n\nUseful operational guidance.\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    verdict = FileVerdict(
        rel_path="guide.md",
        verdict="admit",
        stage="stage2",
        reason="prototype margin accepted",
        confidence=0.2,
        discovered_by="cascade",
    )
    report = AdmissionReport(
        root=tmp_path,
        admitted=(verdict,),
        rejected=(),
        unsure=(),
        discovery_inventory=DiscoveryInventory(
            candidates=(CandidateFingerprint("guide.md", digest),),
            ignore_sha256=None,
        ),
        prototype_fingerprint="prototype-fingerprint",
        embedder_fingerprint="test-embedder",
    )
    config = _config(tmp_path, report=report, origin="discovered")
    source = config.sources[0]
    outcome = parse_auto_outcome(path, source.name, {}, tmp_path)

    entries = build_report.ingestion_entries_for_parse(
        config,
        source,
        path,
        outcome,
        outcome.chunks,
    )

    seeded = build_report.ingestion_report_seed_entries(config)
    assert len(seeded) == 1
    admission = seeded[0]
    assert admission.reason == verdict.reason
    assert admission.margin == verdict.confidence
    assert admission.input_content_sha256 == digest
    assert len(entries) == 1
    parser = entries[0]
    assert parser.input_content_sha256 == digest


@pytest.mark.skipif(os.name != "nt", reason="Windows extended paths are platform-specific")
def test_discovered_parse_uses_prefix_free_logical_source_path(tmp_path):
    path = tmp_path / "guide.md"
    path.write_text("## Guide\n\nUseful operational guidance.\n", encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    verdict = FileVerdict(
        rel_path="guide.md",
        verdict="admit",
        stage="stage2",
        reason="prototype margin accepted",
        confidence=0.2,
        discovered_by="cascade",
    )
    report = AdmissionReport(
        root=tmp_path,
        admitted=(verdict,),
        rejected=(),
        unsure=(),
        discovery_inventory=DiscoveryInventory(
            candidates=(CandidateFingerprint("guide.md", digest),),
            ignore_sha256=None,
        ),
    )
    config = _config(tmp_path, report=report, origin="discovered")
    source = config.sources[0]
    outcome = parse_auto_outcome(path, source.name, {}, tmp_path)

    entries = build_report.ingestion_entries_for_parse(
        config,
        source,
        physical_path(path),
        outcome,
        outcome.chunks,
    )

    assert {entry.source_path for entry in entries} == {"guide.md"}


def test_report_header_contains_hashes_not_source_bodies(tmp_path):
    path = tmp_path / "docs" / "guide.md"
    path.parent.mkdir()
    path.write_text("## Secret\n\nThis body must not enter report metadata.\n", encoding="utf-8")
    config = _config(tmp_path)

    header = build_report.ingestion_report_header(config)

    assert header["source_manifest_sha256"]
    assert header["admission_snapshot_sha256"] is None
    assert "This body" not in repr(header)


def test_discovered_report_without_admission_snapshot_is_incomplete(tmp_path):
    config = _config(tmp_path, origin="discovered")

    header = build_report.ingestion_report_header(config)

    assert header["enumeration_complete"] is False
    assert header["enumeration_error"] == "AdmissionSnapshotUnavailable"


def test_admission_snapshot_identity_ignores_traversal_counters(tmp_path):
    inventory = DiscoveryInventory(
        candidates=(CandidateFingerprint("guide.md", "a" * 64),),
        ignore_sha256="b" * 64,
        directories_seen=10,
        files_seen=20,
    )
    report = AdmissionReport(
        root=tmp_path,
        admitted=(),
        rejected=(),
        unsure=(),
        discovery_inventory=inventory,
    )
    first = _config(tmp_path, report=report, origin="discovered")
    first = replace(first, discovery_inventory=inventory)
    recounted_inventory = replace(
        inventory,
        directories_seen=11,
        files_seen=21,
    )
    second = replace(
        first,
        discovery_inventory=recounted_inventory,
        admission_report=replace(report, discovery_inventory=recounted_inventory),
    )

    assert inventory == recounted_inventory
    assert (
        build_report.ingestion_report_header(first)["admission_snapshot_sha256"]
        == build_report.ingestion_report_header(second)["admission_snapshot_sha256"]
    )
    assert build_report.ingestion_report_header(first)["files_seen"] == 20
    assert build_report.ingestion_report_header(second)["files_seen"] == 21


def test_report_seed_contains_every_discovery_decision_before_parsing(tmp_path):
    report = AdmissionReport(
        root=tmp_path,
        admitted=(
            FileVerdict(
                rel_path="guide.md",
                verdict="admit",
                stage="stage2",
                reason="prototype margin accepted",
                discovered_by="cascade",
            ),
        ),
        rejected=(
            FileVerdict(
                rel_path="dump.txt",
                verdict="reject",
                stage="stage1",
                reason="machine-shaped data",
                discovered_by="cascade",
            ),
        ),
        unsure=(),
        discovery_inventory=DiscoveryInventory(
            candidates=(
                CandidateFingerprint("guide.md", "a" * 64),
                CandidateFingerprint("dump.txt", "b" * 64),
            ),
            ignore_sha256=None,
        ),
    )
    config = _config(tmp_path, report=report, origin="discovered")

    entries = build_report.ingestion_report_seed_entries(config)

    assert [
        (entry.entry_kind, entry.source_name, entry.source_path, entry.verdict)
        for entry in entries
    ] == [
        ("admission", "", "dump.txt", "reject"),
        ("admission", "", "guide.md", "admit"),
    ]
    assert {entry.source_path: entry.input_content_sha256 for entry in entries} == {
        "dump.txt": "b" * 64,
        "guide.md": "a" * 64,
    }
