"""Content-free ingestion evidence stored inside each index generation."""
from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Literal

from daecore.chunk_identity import canonical_json, sha256_text
from daecore.storage.index.schema import INGESTION_REPORT_SCHEMA

EntryKind = Literal["admission", "walker", "parser"]
_ATTENTION_DISPOSITIONS = ("unreadable", "malformed", "unsupported")


class IngestionReportIntegrityError(RuntimeError):
    """The persisted report is incomplete or internally inconsistent."""


@dataclass(frozen=True)
class IngestionReportEntry:
    workspace_id: str
    entry_kind: EntryKind
    source_name: str
    source_path: str
    reason: str
    origin: str | None = None
    origin_subtype: str | None = None
    verdict: str | None = None
    stage: str | None = None
    flagged: bool = False
    margin: float | None = None
    parser_name: str | None = None
    parser_shape: str | None = None
    parser_band: str | None = None
    parser_disposition: str | None = None
    input_content_sha256: str | None = None
    input_bytes: int | None = None
    records_seen: int = 0
    records_emitted: int = 0
    skipped_records: int = 0
    malformed_records: int = 0
    chunk_count: int | None = None

    @property
    def needs_attention(self) -> bool:
        # An uncertain admission is kept by design and only counted for
        # review; a file the parser could not use is the actionable problem.
        return (self.entry_kind == 'admission' and self.stage == 'extraction') or (
            self.entry_kind == 'parser' and (
                self.parser_disposition in _ATTENTION_DISPOSITIONS or self.malformed_records > 0 or self.flagged
            )
        )


@dataclass(frozen=True)
class IngestionReportSummary:
    workspace_id: str
    report_schema: str
    admission_snapshot_sha256: str | None
    source_snapshot_sha256: str | None
    ignore_sha256: str | None
    source_manifest_sha256: str
    enumeration_complete: bool
    enumeration_error: str | None
    directories_seen: int
    files_seen: int
    prototype_fingerprint: str | None
    embedder_fingerprint: str | None
    student_fingerprint: str | None
    admission_candidates: int
    admitted_files: int
    rejected_files: int
    flagged_files: int
    walker_excluded: int
    parser_files: int
    nonparsed_files: int
    zero_chunk_files: int
    emitted_chunks: int
    complete: bool
    report_sha256: str | None
    finalized_at: str | None


_ENTRY_COLUMNS = tuple(IngestionReportEntry.__dataclass_fields__)
_SUMMARY_COLUMNS = tuple(IngestionReportSummary.__dataclass_fields__)
_COUNT_COLUMNS = (
    "admission_candidates",
    "admitted_files",
    "rejected_files",
    "flagged_files",
    "walker_excluded",
    "parser_files",
    "nonparsed_files",
    "zero_chunk_files",
    "emitted_chunks",
)

# A deterministic multiplicative accumulator makes entry-set updates
# order-independent and supports add/remove in constant time. The prime is the
# 3072-bit modulus used by MuHash-style accumulators. Report readback still
# recomputes every entry digest; the accumulator is the bounded delta-update
# path, not a replacement for full operator/doctor verification.
_ACCUMULATOR_PRIME = (1 << 3072) - 1_103_717
_ACCUMULATOR_HEX_WIDTH = 768
_ACCUMULATOR_IDENTITY = f"{1:0{_ACCUMULATOR_HEX_WIDTH}x}"


def _entry_payload(values) -> dict[str, object]:
    payload = {name: values[name] for name in _ENTRY_COLUMNS}
    payload["flagged"] = bool(payload["flagged"])
    return payload


def _entry_sha256(values) -> str:
    return sha256_text(canonical_json(_entry_payload(values)))


def _source_sha256(values) -> str | None:
    if values["entry_kind"] != "parser":
        return None
    return sha256_text(canonical_json([
        values["source_name"],
        values["source_path"],
        values["input_content_sha256"],
    ]))


def _accumulator_add(accumulator: int, digest: str) -> int:
    factor = int(digest, 16) + 1
    return (accumulator * factor) % _ACCUMULATOR_PRIME


def _accumulator_remove(accumulator: int, digest: str) -> int:
    factor = int(digest, 16) + 1
    return (accumulator * pow(factor, -1, _ACCUMULATOR_PRIME)) % _ACCUMULATOR_PRIME


def _accumulator_text(value: int) -> str:
    return f"{value:0{_ACCUMULATOR_HEX_WIDTH}x}"


def _entry_count_contribution(values) -> dict[str, int]:
    kind = values["entry_kind"]
    verdict = values["verdict"]
    disposition = values["parser_disposition"]
    chunks = int(values["chunk_count"] or 0)
    return {
        "admission_candidates": int(kind == "admission"),
        "admitted_files": int(kind == "admission" and verdict == "admit"),
        "rejected_files": int(kind == "admission" and verdict == "reject"),
        "flagged_files": int(kind == "admission" and bool(values["flagged"])),
        "walker_excluded": int(kind == "walker"),
        "parser_files": int(kind == "parser"),
        "nonparsed_files": int(kind == "parser" and disposition != "parsed"),
        "zero_chunk_files": int(kind == "parser" and chunks == 0),
        "emitted_chunks": chunks if kind == "parser" else 0,
    }


def _counts_from_header(row) -> dict[str, int]:
    return {name: int(row[name]) for name in _COUNT_COLUMNS}


def _summary_from_row(row) -> IngestionReportSummary:
    values = {name: row[name] for name in _SUMMARY_COLUMNS}
    values["enumeration_complete"] = bool(values["enumeration_complete"])
    values["complete"] = bool(values["complete"])
    return IngestionReportSummary(**values)


def _entry_from_row(row) -> IngestionReportEntry:
    if row['entry_sha256'] != _entry_sha256(row):
        raise IngestionReportIntegrityError('stored source decision does not match its row digest')
    values = {name: row[name] for name in _ENTRY_COLUMNS}
    values["flagged"] = bool(values["flagged"])
    return IngestionReportEntry(**values)


def begin_ingestion_report(
    conn: sqlite3.Connection,
    *,
    workspace_id: str,
    admission_snapshot_sha256: str | None,
    ignore_sha256: str | None,
    source_manifest_sha256: str,
    enumeration_complete: bool,
    enumeration_error: str | None,
    directories_seen: int,
    files_seen: int,
    prototype_fingerprint: str | None,
    embedder_fingerprint: str | None,
    student_fingerprint: str | None = None,
) -> None:
    """Start one workspace report and discard an incomplete predecessor."""

    if not workspace_id:
        raise ValueError("ingestion report requires a workspace id")
    conn.execute(
        "DELETE FROM ingestion_report_entries WHERE workspace_id = ?",
        (workspace_id,),
    )
    conn.execute(
        """
        INSERT INTO ingestion_reports (
            workspace_id, report_schema, admission_snapshot_sha256,
            source_snapshot_sha256, ignore_sha256, source_manifest_sha256,
            enumeration_complete, enumeration_error, directories_seen,
            files_seen, prototype_fingerprint, embedder_fingerprint,
            student_fingerprint,
            entry_accumulator, source_accumulator,
            admission_candidates, admitted_files, rejected_files, flagged_files,
            walker_excluded, parser_files, nonparsed_files, zero_chunk_files,
            emitted_chunks, complete, report_sha256, finalized_at
        ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NULL, NULL)
        ON CONFLICT(workspace_id) DO UPDATE SET
            report_schema = excluded.report_schema,
            admission_snapshot_sha256 = excluded.admission_snapshot_sha256,
            source_snapshot_sha256 = NULL,
            ignore_sha256 = excluded.ignore_sha256,
            source_manifest_sha256 = excluded.source_manifest_sha256,
            enumeration_complete = excluded.enumeration_complete,
            enumeration_error = excluded.enumeration_error,
            directories_seen = excluded.directories_seen,
            files_seen = excluded.files_seen,
            prototype_fingerprint = excluded.prototype_fingerprint,
            embedder_fingerprint = excluded.embedder_fingerprint,
            student_fingerprint = excluded.student_fingerprint,
            entry_accumulator = excluded.entry_accumulator,
            source_accumulator = excluded.source_accumulator,
            admission_candidates = 0,
            admitted_files = 0,
            rejected_files = 0,
            flagged_files = 0,
            walker_excluded = 0,
            parser_files = 0,
            nonparsed_files = 0,
            zero_chunk_files = 0,
            emitted_chunks = 0,
            complete = 0,
            report_sha256 = NULL,
            finalized_at = NULL
        """,
        (
            workspace_id,
            INGESTION_REPORT_SCHEMA,
            admission_snapshot_sha256,
            ignore_sha256,
            source_manifest_sha256,
            int(enumeration_complete),
            enumeration_error,
            int(directories_seen),
            int(files_seen),
            prototype_fingerprint,
            embedder_fingerprint,
            student_fingerprint,
            _ACCUMULATOR_IDENTITY,
            _ACCUMULATOR_IDENTITY,
        ),
    )


def refresh_ingestion_report_header(
    conn: sqlite3.Connection,
    *,
    workspace_id: str,
    previous_report_sha256: str,
    admission_snapshot_sha256: str | None,
    ignore_sha256: str | None,
    source_manifest_sha256: str,
    enumeration_complete: bool,
    enumeration_error: str | None,
    directories_seen: int,
    files_seen: int,
    prototype_fingerprint: str | None,
    embedder_fingerprint: str | None,
    student_fingerprint: str | None = None,
) -> None:
    """Refresh report provenance while preserving its accumulated evidence.

    This is the delta counterpart to :func:`begin_ingestion_report`.  It keeps
    the existing entry rows and their checked accumulators, but replaces the
    header facts that a fresh admission decision depends on.  The caller must
    supply the report hash it verified in the same transaction; retaining that
    hash until finalization lets the existing single-path concurrency guard
    prove that no other writer changed the report between preflight and update.
    """

    if not previous_report_sha256:
        raise ValueError("header refresh requires a previously verified report hash")
    header = _header_row(conn, workspace_id)
    if not bool(header["complete"]):
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} ingestion report is incomplete"
        )
    if header["report_sha256"] != previous_report_sha256:
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} ingestion report changed after "
            "its delta preflight"
        )
    conn.execute(
        """
        UPDATE ingestion_reports SET
            admission_snapshot_sha256 = ?,
            ignore_sha256 = ?,
            source_manifest_sha256 = ?,
            enumeration_complete = ?,
            enumeration_error = ?,
            directories_seen = ?,
            files_seen = ?,
            prototype_fingerprint = ?,
            embedder_fingerprint = ?,
            student_fingerprint = ?,
            complete = 0,
            finalized_at = NULL
        WHERE workspace_id = ?
        """,
        (
            admission_snapshot_sha256,
            ignore_sha256,
            source_manifest_sha256,
            int(enumeration_complete),
            enumeration_error,
            int(directories_seen),
            int(files_seen),
            prototype_fingerprint,
            embedder_fingerprint,
            student_fingerprint,
            workspace_id,
        ),
    )


def upsert_ingestion_entries(
    conn: sqlite3.Connection,
    entries: list[IngestionReportEntry] | tuple[IngestionReportEntry, ...],
) -> None:
    """Insert or replace bounded evidence rows without committing."""

    if not entries:
        return
    persisted_columns = _ENTRY_COLUMNS + ("entry_sha256",)
    placeholders = ", ".join("?" for _ in persisted_columns)
    updates = ", ".join(
        f"{column}=excluded.{column}"
        for column in persisted_columns
        if column not in {"workspace_id", "entry_kind", "source_name", "source_path"}
    )
    sql = (
        f"INSERT INTO ingestion_report_entries ({', '.join(persisted_columns)}) "
        f"VALUES ({placeholders}) ON CONFLICT(workspace_id, entry_kind, "
        f"source_name, source_path) DO UPDATE SET {updates}"
    )
    grouped: dict[str, list[IngestionReportEntry]] = {}
    for entry in entries:
        if entry.entry_kind not in {"admission", "walker", "parser"}:
            raise ValueError(f"unknown ingestion entry kind: {entry.entry_kind!r}")
        grouped.setdefault(entry.workspace_id, []).append(entry)

    for workspace_id, workspace_entries in grouped.items():
        header = _header_row(conn, workspace_id)
        entry_accumulator = int(header["entry_accumulator"], 16)
        source_accumulator = int(header["source_accumulator"], 16)
        counts = _counts_from_header(header)
        for entry in workspace_entries:
            key = (
                entry.workspace_id,
                entry.entry_kind,
                entry.source_name,
                entry.source_path,
            )
            old = conn.execute(
                f"SELECT {', '.join(persisted_columns)} "
                "FROM ingestion_report_entries WHERE workspace_id = ? "
                "AND entry_kind = ? AND source_name = ? AND source_path = ?",
                key,
            ).fetchone()
            if old is not None:
                old_digest = _entry_sha256(old)
                if old_digest != old["entry_sha256"]:
                    raise IngestionReportIntegrityError(
                        "ingestion report hash does not match an entry row: "
                        f"{entry.entry_kind}:{entry.source_name}:{entry.source_path}"
                    )
                entry_accumulator = _accumulator_remove(
                    entry_accumulator,
                    old_digest,
                )
                old_source_digest = _source_sha256(old)
                if old_source_digest is not None:
                    source_accumulator = _accumulator_remove(
                        source_accumulator,
                        old_source_digest,
                    )
                for name, value in _entry_count_contribution(old).items():
                    counts[name] -= value

            values = asdict(entry)
            values["flagged"] = int(entry.flagged)
            digest = _entry_sha256(values)
            values["entry_sha256"] = digest
            conn.execute(sql, tuple(values[name] for name in persisted_columns))
            entry_accumulator = _accumulator_add(entry_accumulator, digest)
            source_digest = _source_sha256(values)
            if source_digest is not None:
                source_accumulator = _accumulator_add(
                    source_accumulator,
                    source_digest,
                )
            for name, value in _entry_count_contribution(values).items():
                counts[name] += value

        conn.execute(
            "UPDATE ingestion_reports SET entry_accumulator = ?, "
            "source_accumulator = ?, "
            + ", ".join(f"{name} = ?" for name in _COUNT_COLUMNS)
            + ", complete = 0, finalized_at = NULL "
            "WHERE workspace_id = ?",
            (
                _accumulator_text(entry_accumulator),
                _accumulator_text(source_accumulator),
                *(counts[name] for name in _COUNT_COLUMNS),
                workspace_id,
            ),
        )


def delete_ingestion_entries_for_path(
    conn: sqlite3.Connection,
    *,
    workspace_id: str,
    source_path: str,
    admitted_only: bool = False,
) -> None:
    """Delete one path's current-source evidence without touching other rows."""

    predicate = (
        " AND (entry_kind = 'parser' OR "
        "(entry_kind = 'admission' AND verdict = 'admit'))"
        if admitted_only else ""
    )
    persisted_columns = _ENTRY_COLUMNS + ("entry_sha256",)
    rows = conn.execute(
        f"SELECT {', '.join(persisted_columns)} "
        "FROM ingestion_report_entries WHERE workspace_id = ? "
        f"AND source_path = ?{predicate}",
        (workspace_id, source_path),
    ).fetchall()
    header = _header_row(conn, workspace_id)
    entry_accumulator = int(header["entry_accumulator"], 16)
    source_accumulator = int(header["source_accumulator"], 16)
    counts = _counts_from_header(header)
    for row in rows:
        digest = _entry_sha256(row)
        if digest != row["entry_sha256"]:
            raise IngestionReportIntegrityError(
                "ingestion report hash does not match an entry row: "
                f"{row['entry_kind']}:{row['source_name']}:{row['source_path']}"
            )
        entry_accumulator = _accumulator_remove(entry_accumulator, digest)
        source_digest = _source_sha256(row)
        if source_digest is not None:
            source_accumulator = _accumulator_remove(
                source_accumulator,
                source_digest,
            )
        for name, value in _entry_count_contribution(row).items():
            counts[name] -= value
    conn.execute(
        "DELETE FROM ingestion_report_entries WHERE workspace_id = ? "
        f"AND source_path = ?{predicate}",
        (workspace_id, source_path),
    )
    conn.execute(
        "UPDATE ingestion_reports SET entry_accumulator = ?, "
        "source_accumulator = ?, "
        + ", ".join(f"{name} = ?" for name in _COUNT_COLUMNS)
        + ", complete = 0, finalized_at = NULL "
        "WHERE workspace_id = ?",
        (
            _accumulator_text(entry_accumulator),
            _accumulator_text(source_accumulator),
            *(counts[name] for name in _COUNT_COLUMNS),
            workspace_id,
        ),
    )


def _header_row(conn: sqlite3.Connection, workspace_id: str):
    row = conn.execute(
        "SELECT * FROM ingestion_reports WHERE workspace_id = ?",
        (workspace_id,),
    ).fetchone()
    if row is None:
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} has no ingestion report header"
        )
    return row


def _validate_header_row(row, workspace_id: str) -> None:
    if row["report_schema"] != INGESTION_REPORT_SCHEMA:
        raise IngestionReportIntegrityError(
            f"unsupported ingestion report schema {row['report_schema']!r}"
        )
    if not bool(row["enumeration_complete"]):
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} has an incomplete enumeration receipt"
        )


def _path_clause(alias: str, source_paths: tuple[str, ...] | None):
    if source_paths is None:
        return "", ()
    if not source_paths:
        raise ValueError("source path scope cannot be empty")
    placeholders = ", ".join("?" for _ in source_paths)
    return f" AND {alias}.source_path IN ({placeholders})", source_paths


def _validate_entry_shapes(
    conn: sqlite3.Connection,
    workspace_id: str,
    *,
    source_paths: tuple[str, ...] | None = None,
) -> None:
    path_sql, path_params = _path_clause("ingestion_report_entries", source_paths)
    invalid = conn.execute(
        f"""
        SELECT entry_kind, source_name, source_path
        FROM ingestion_report_entries
        WHERE workspace_id = ?{path_sql} AND (
          (entry_kind = 'admission' AND (
            verdict IS NULL OR stage IS NULL
            OR (origin = 'discovered' AND input_content_sha256 IS NULL)
          ))
          OR (entry_kind = 'walker' AND stage IS NULL)
          OR (entry_kind = 'parser' AND (
            parser_disposition IS NULL OR chunk_count IS NULL OR origin IS NULL
            OR (parser_disposition = 'parsed' AND input_content_sha256 IS NULL)
          ))
        )
        LIMIT 1
        """,
        (workspace_id, *path_params),
    ).fetchone()
    if invalid is not None:
        raise IngestionReportIntegrityError(
            "incomplete ingestion evidence row: "
            f"{invalid['entry_kind']}:{invalid['source_name']}:"
            f"{invalid['source_path']}"
        )


def _validate_entry_relationships(
    conn: sqlite3.Connection,
    workspace_id: str,
    *,
    source_paths: tuple[str, ...] | None = None,
) -> None:
    parser_path_sql, path_params = _path_clause("p", source_paths)
    admission_path_sql, admission_path_params = _path_clause("a", source_paths)
    missing_admission = conn.execute(
        f"""
        SELECT p.source_name, p.source_path
        FROM ingestion_report_entries AS p
        LEFT JOIN ingestion_report_entries AS a
          ON a.workspace_id = p.workspace_id
         AND a.entry_kind = 'admission'
         AND a.source_path = p.source_path
         AND (
           (p.origin = 'declared' AND a.origin = 'declared'
             AND a.source_name = p.source_name)
           OR (p.origin = 'discovered' AND a.origin = 'discovered'
             AND a.source_name = '')
         )
        WHERE p.workspace_id = ?{parser_path_sql} AND p.entry_kind = 'parser'
          AND (a.verdict IS NULL OR a.verdict != 'admit')
        LIMIT 1
        """,
        (workspace_id, *path_params),
    ).fetchone()
    if missing_admission is not None:
        raise IngestionReportIntegrityError(
            "parser evidence has no matching admitted source occurrence: "
            f"{missing_admission['source_name']}:{missing_admission['source_path']}"
        )

    missing_declared_parser = conn.execute(
        f"""
        SELECT a.source_name, a.source_path
        FROM ingestion_report_entries AS a
        LEFT JOIN ingestion_report_entries AS p
          ON p.workspace_id = a.workspace_id
         AND p.entry_kind = 'parser'
         AND p.source_name = a.source_name
         AND p.source_path = a.source_path
        WHERE a.workspace_id = ?{admission_path_sql} AND a.entry_kind = 'admission'
          AND a.origin = 'declared' AND a.verdict = 'admit'
          AND p.source_path IS NULL
        LIMIT 1
        """,
        (workspace_id, *admission_path_params),
    ).fetchone()
    if missing_declared_parser is not None:
        raise IngestionReportIntegrityError(
            "admitted source occurrence has no parser evidence: "
            f"{missing_declared_parser['source_name']}:"
            f"{missing_declared_parser['source_path']}"
        )

    missing_discovered_parser = conn.execute(
        f"""
        SELECT a.source_path
        FROM ingestion_report_entries AS a
        LEFT JOIN ingestion_report_entries AS p
          ON p.workspace_id = a.workspace_id
         AND p.entry_kind = 'parser'
         AND p.source_path = a.source_path
        WHERE a.workspace_id = ?{admission_path_sql} AND a.entry_kind = 'admission'
          AND a.origin = 'discovered' AND a.source_name = ''
          AND a.verdict = 'admit' AND p.source_path IS NULL
        LIMIT 1
        """,
        (workspace_id, *admission_path_params),
    ).fetchone()
    if missing_discovered_parser is not None:
        raise IngestionReportIntegrityError(
            "admitted discovery candidate has no parser evidence: "
            f"{missing_discovered_parser['source_path']}"
        )

    mismatch = conn.execute(
        f"""
        SELECT p.source_name, p.source_path
        FROM ingestion_report_entries AS p
        JOIN ingestion_report_entries AS a
          ON a.workspace_id = p.workspace_id
         AND a.entry_kind = 'admission'
         AND a.source_name = ''
         AND a.source_path = p.source_path
        WHERE p.workspace_id = ?{parser_path_sql} AND p.entry_kind = 'parser'
          AND p.origin = 'discovered'
          AND a.input_content_sha256 IS NOT NULL
          AND p.input_content_sha256 IS NOT NULL
          AND a.input_content_sha256 != p.input_content_sha256
        LIMIT 1
        """,
        (workspace_id, *path_params),
    ).fetchone()
    if mismatch is not None:
        raise IngestionReportIntegrityError(
            "discovered parser bytes differ from the bytes approved by admission: "
            f"{mismatch['source_name']}:{mismatch['source_path']}"
        )


def _recompute_report_state(
    conn: sqlite3.Connection,
    workspace_id: str,
) -> tuple[dict[str, int], str, str]:
    """Recompute counts and accumulators for full verification/finalization."""

    counts = {name: 0 for name in _COUNT_COLUMNS}
    entry_accumulator = 1
    source_accumulator = 1
    persisted_columns = _ENTRY_COLUMNS + ("entry_sha256",)
    rows = conn.execute(
        f"SELECT {', '.join(persisted_columns)} FROM ingestion_report_entries "
        "WHERE workspace_id = ?",
        (workspace_id,),
    )
    for row in rows:
        digest = _entry_sha256(row)
        if digest != row["entry_sha256"]:
            raise IngestionReportIntegrityError(
                "ingestion report hash does not match an entry row: "
                f"{row['entry_kind']}:{row['source_name']}:{row['source_path']}"
            )
        entry_accumulator = _accumulator_add(entry_accumulator, digest)
        source_digest = _source_sha256(row)
        if source_digest is not None:
            source_accumulator = _accumulator_add(
                source_accumulator,
                source_digest,
            )
        for name, value in _entry_count_contribution(row).items():
            counts[name] += value
    return (
        counts,
        _accumulator_text(entry_accumulator),
        _accumulator_text(source_accumulator),
    )


def _source_snapshot_sha256(source_accumulator: str) -> str:
    digest = hashlib.sha256(b"ingestion-source-snapshot.v1\n")
    digest.update(source_accumulator.encode("ascii"))
    return digest.hexdigest()


def _report_sha256(
    conn: sqlite3.Connection,
    workspace_id: str,
    *,
    source_snapshot_sha256: str,
    counts: dict[str, int],
    entry_accumulator: str,
) -> str:
    header = _header_row(conn, workspace_id)
    header_payload = {
        "workspace_id": workspace_id,
        "report_schema": header["report_schema"],
        "admission_snapshot_sha256": header["admission_snapshot_sha256"],
        "source_snapshot_sha256": source_snapshot_sha256,
        "ignore_sha256": header["ignore_sha256"],
        "source_manifest_sha256": header["source_manifest_sha256"],
        "enumeration_complete": bool(header["enumeration_complete"]),
        "enumeration_error": header["enumeration_error"],
        "directories_seen": int(header["directories_seen"]),
        "files_seen": int(header["files_seen"]),
        "prototype_fingerprint": header["prototype_fingerprint"],
        "embedder_fingerprint": header["embedder_fingerprint"],
        "student_fingerprint": header["student_fingerprint"],
        "entry_accumulator": entry_accumulator,
        **counts,
    }
    digest = hashlib.sha256(b"ingestion-report.v1\n")
    digest.update(canonical_json(header_payload).encode("utf-8"))
    return digest.hexdigest()


def finalize_ingestion_report(
    conn: sqlite3.Connection,
    workspace_id: str,
    *,
    changed_paths: tuple[str, ...] | None = None,
    previous_report_sha256: str | None = None,
) -> IngestionReportSummary:
    """Validate, hash, and mark one workspace report complete.

    A full build recomputes all row state. A delta may supply the exact changed
    paths plus the previously verified report hash; only those relationships
    are rechecked because upsert/delete already updated the deterministic
    accumulators and verified each replaced row digest.
    """

    header = _header_row(conn, workspace_id)
    _validate_header_row(header, workspace_id)
    if changed_paths is None:
        _validate_entry_shapes(conn, workspace_id)
        _validate_entry_relationships(conn, workspace_id)
        counts, entry_accumulator, source_accumulator = _recompute_report_state(
            conn,
            workspace_id,
        )
        if (
            counts != _counts_from_header(header)
            or entry_accumulator != header["entry_accumulator"]
            or source_accumulator != header["source_accumulator"]
        ):
            raise IngestionReportIntegrityError(
                f"workspace {workspace_id!r} ingestion report aggregates "
                "do not match its rows"
            )
    else:
        if not previous_report_sha256:
            raise ValueError(
                "single-path finalization requires a previously verified report hash"
            )
        if header["report_sha256"] != previous_report_sha256:
            raise IngestionReportIntegrityError(
                f"workspace {workspace_id!r} ingestion report changed after "
                "its delta preflight"
            )
        normalized_paths = tuple(sorted(set(changed_paths)))
        _validate_entry_shapes(
            conn,
            workspace_id,
            source_paths=normalized_paths,
        )
        _validate_entry_relationships(
            conn,
            workspace_id,
            source_paths=normalized_paths,
        )
        counts = _counts_from_header(header)
        entry_accumulator = str(header["entry_accumulator"])
        source_accumulator = str(header["source_accumulator"])
    source_hash = _source_snapshot_sha256(source_accumulator)
    report_hash = _report_sha256(
        conn,
        workspace_id,
        source_snapshot_sha256=source_hash,
        counts=counts,
        entry_accumulator=entry_accumulator,
    )
    finalized_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
    conn.execute(
        """
        UPDATE ingestion_reports SET
            source_snapshot_sha256 = ?, admission_candidates = ?,
            admitted_files = ?, rejected_files = ?, flagged_files = ?,
            walker_excluded = ?, parser_files = ?, nonparsed_files = ?,
            zero_chunk_files = ?, emitted_chunks = ?, complete = 1,
            report_sha256 = ?, finalized_at = ?
        WHERE workspace_id = ?
        """,
        (
            source_hash,
            counts["admission_candidates"],
            counts["admitted_files"],
            counts["rejected_files"],
            counts["flagged_files"],
            counts["walker_excluded"],
            counts["parser_files"],
            counts["nonparsed_files"],
            counts["zero_chunk_files"],
            counts["emitted_chunks"],
            report_hash,
            finalized_at,
            workspace_id,
        ),
    )
    return _summary_from_row(_header_row(conn, workspace_id))


def verify_ingestion_report_summary(
    conn: sqlite3.Connection,
    workspace_id: str,
) -> IngestionReportSummary:
    """Verify the completed header and accumulator-derived hash in O(1)."""

    header = _header_row(conn, workspace_id)
    _validate_header_row(header, workspace_id)
    summary = _summary_from_row(header)
    if not summary.complete or not summary.report_sha256:
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} ingestion report is incomplete"
        )
    counts = _counts_from_header(header)
    entry_accumulator = str(header["entry_accumulator"])
    source_accumulator = str(header["source_accumulator"])
    source_hash = _source_snapshot_sha256(source_accumulator)
    expected = _report_sha256(
        conn,
        workspace_id,
        source_snapshot_sha256=source_hash,
        counts=counts,
        entry_accumulator=entry_accumulator,
    )
    if summary.source_snapshot_sha256 != source_hash:
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} ingestion report source hash "
            "does not match its accumulator"
        )
    if summary.report_sha256 != expected:
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} ingestion report hash does not match its header"
        )
    return summary


def verify_ingestion_report(
    conn: sqlite3.Connection,
    workspace_id: str,
) -> IngestionReportSummary:
    """Fully verify stored relationships, row digests, counts, and hash."""

    summary = verify_ingestion_report_summary(conn, workspace_id)
    _validate_entry_shapes(conn, workspace_id)
    _validate_entry_relationships(conn, workspace_id)
    header = _header_row(conn, workspace_id)
    counts, entry_accumulator, source_accumulator = _recompute_report_state(
        conn,
        workspace_id,
    )
    source_hash = _source_snapshot_sha256(source_accumulator)
    expected = _report_sha256(
        conn,
        workspace_id,
        source_snapshot_sha256=source_hash,
        counts=counts,
        entry_accumulator=entry_accumulator,
    )
    if (
        counts != _counts_from_header(header)
        or entry_accumulator != header["entry_accumulator"]
        or source_accumulator != header["source_accumulator"]
        or summary.source_snapshot_sha256 != source_hash
    ):
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} ingestion report aggregates do not match its rows"
        )
    if summary.report_sha256 != expected:
        raise IngestionReportIntegrityError(
            f"workspace {workspace_id!r} ingestion report hash does not match its rows"
        )
    return summary


def read_ingestion_report_summaries(
    conn: sqlite3.Connection,
    *,
    workspace_id: str | None = None,
    verify: bool = False,
) -> list[IngestionReportSummary]:
    """Read report headers in stable workspace order."""

    if workspace_id is None:
        rows = conn.execute(
            "SELECT * FROM ingestion_reports ORDER BY workspace_id"
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT * FROM ingestion_reports WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchall()
    summaries = [_summary_from_row(row) for row in rows]
    if verify:
        return [verify_ingestion_report(conn, item.workspace_id) for item in summaries]
    return summaries


def read_ingestion_report_entries(
    conn: sqlite3.Connection,
    *,
    workspace_id: str,
    entry_kind: EntryKind | None = None,
    source_path: str | None = None,
) -> list[IngestionReportEntry]:
    """Read evidence rows with optional kind/path filters."""

    clauses = ["workspace_id = ?"]
    params: list[object] = [workspace_id]
    if entry_kind is not None:
        clauses.append("entry_kind = ?")
        params.append(entry_kind)
    if source_path is not None:
        clauses.append("source_path = ?")
        params.append(source_path)
    rows = conn.execute(
        f"SELECT {', '.join(_ENTRY_COLUMNS)}, entry_sha256 FROM ingestion_report_entries "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY entry_kind, source_name, source_path",
        tuple(params),
    ).fetchall()
    return [_entry_from_row(row) for row in rows]


def read_ingestion_report_anomalies(
    conn: sqlite3.Connection,
    *,
    workspace_id: str | None = None,
    limit: int = 50,
) -> tuple[list[IngestionReportEntry], bool]:
    """Read a bounded list of rows that need operator attention.

    Normal parsed files, ordinary walker exclusions and uncertain admissions
    stay in the verified summary, so they never crowd out a file the parser
    could not use. Exact path drill-down uses :func:`read_ingestion_report_entries`.
    """
    if limit < 1:
        raise ValueError("ingestion anomaly limit must be positive")
    dispositions = ", ".join("?" for _ in _ATTENTION_DISPOSITIONS)
    clauses = [
        "(entry_kind = 'parser' AND "
        f"(parser_disposition IN ({dispositions}) OR malformed_records > 0 OR flagged = 1)) "
        "OR (entry_kind = 'admission' AND stage = 'extraction')"
    ]
    params: list[object] = list(_ATTENTION_DISPOSITIONS)
    if workspace_id is not None:
        clauses.append("workspace_id = ?")
        params.append(workspace_id)
    params.append(limit + 1)
    columns = ", ".join((*_ENTRY_COLUMNS, 'entry_sha256'))
    rows = conn.execute(
        f"SELECT {columns} FROM ingestion_report_entries "
        f"WHERE {' AND '.join('(' + clause + ')' for clause in clauses)}"
        " ORDER BY workspace_id, entry_kind, source_name, source_path "
        "LIMIT ?",
        tuple(params),
    ).fetchall()
    truncated = len(rows) > limit
    return ([_entry_from_row(row) for row in rows[:limit]], truncated)


__all__ = [
    "INGESTION_REPORT_SCHEMA",
    "IngestionReportEntry",
    "IngestionReportIntegrityError",
    "IngestionReportSummary",
    "begin_ingestion_report",
    "delete_ingestion_entries_for_path",
    "finalize_ingestion_report",
    "read_ingestion_report_entries",
    "read_ingestion_report_anomalies",
    "read_ingestion_report_summaries",
    "upsert_ingestion_entries",
    "verify_ingestion_report",
    "verify_ingestion_report_summary",
]
