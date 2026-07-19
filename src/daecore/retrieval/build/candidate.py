"""Compatibility assessment for unserved, resumable index candidates."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from daecore import storage
from daecore.retrieval.build.contract import BuildSemanticContract, SourceRevision
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    read_build_manifest,
    read_completed_stages,
    read_finalized_build_receipt,
    read_source_revision,
    verify_finalized_build_receipt,
    verify_stage_membership,
)


class CandidateCompatibility(StrEnum):
    EXACT = "exact"
    SOURCE_REBASE = "source-rebase"
    REJECT = "reject"


@dataclass(frozen=True)
class CandidateAssessment:
    compatibility: CandidateCompatibility
    reason: str
    finalized: bool = False

    @property
    def resumable(self) -> bool:
        return self.compatibility is not CandidateCompatibility.REJECT


def _verify_completed_stages(conn) -> None:
    for stage in read_completed_stages(conn):
        if stage.stage == "rows":
            verify_stage_membership(
                conn,
                stage="rows",
                actual_item_ids=(
                    str(row[0])
                    for row in conn.execute(
                        "SELECT id FROM chunks WHERE memory_id IS NULL ORDER BY id"
                    )
                ),
                ordered_unique=True,
            )
            try:
                conn.execute(
                    "INSERT INTO chunks_fts(chunks_fts, rank) "
                    "VALUES('integrity-check', 1)"
                )
            except Exception as exc:
                if not storage.is_database_error(exc):
                    raise
                raise BuildStateIntegrityError(
                    "completed row stage does not match the FTS membership"
                ) from exc
        elif stage.stage == "embed":
            verify_stage_membership(
                conn,
                stage="embed",
                actual_item_ids=(
                    str(row[0])
                    for row in conn.execute(
                        "SELECT chunks.id FROM chunks "
                        "JOIN vec_chunks ON vec_chunks.rowid = chunks.rowid "
                        "WHERE chunks.memory_id IS NULL ORDER BY chunks.id"
                    )
                ),
                ordered_unique=True,
            )
        else:
            raise BuildStateIntegrityError(
                f"candidate contains unknown completed stage {stage.stage!r}"
            )


def assess_candidate(
    path: str | Path,
    *,
    expected_contract: BuildSemanticContract,
    expected_source_revision: SourceRevision,
    encryption_key: bytes | None = None,
) -> CandidateAssessment:
    """Verify one unserved candidate against the current build identities.

    Opening the candidate read-write is deliberate. A process crash can leave a
    committed WAL tail; the exclusive generation lease makes replay safe, while
    immutable/read-only serving rules would correctly refuse that uncheckpointed
    state. Key-plane failures are not caught here and therefore cannot turn into
    quarantine decisions.
    """
    try:
        conn = storage.open_db(path, encryption_key=encryption_key)
        try:
            row = conn.execute("PRAGMA quick_check").fetchone()
            verdict = str(row[0]) if row else "(no result)"
            if verdict != "ok":
                return CandidateAssessment(
                    CandidateCompatibility.REJECT,
                    f"candidate integrity check failed: {verdict}",
                )
            receipt = read_finalized_build_receipt(conn)
            has_manifest = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' "
                "AND name = 'build_manifest'"
            ).fetchone() is not None
            if receipt is not None:
                if has_manifest:
                    raise BuildStateIntegrityError(
                        "candidate contains both checkpoint tables and a final receipt"
                    )
                verify_finalized_build_receipt(conn, receipt)
                stored_contract_sha256 = receipt.semantic_contract_sha256
                stored_revision_sha256 = receipt.source_revision_sha256
                finalized = True
            else:
                manifest = read_build_manifest(conn)
                stored_revision = read_source_revision(conn)
                _verify_completed_stages(conn)
                stored_contract_sha256 = manifest.semantic_contract_sha256
                stored_revision_sha256 = stored_revision.sha256
                finalized = False
        finally:
            conn.close()
    except BuildStateIntegrityError as exc:
        return CandidateAssessment(
            CandidateCompatibility.REJECT,
            f"candidate checkpoint integrity failed: {exc}",
        )
    except Exception as exc:
        if not storage.is_database_error(exc):
            raise
        return CandidateAssessment(
            CandidateCompatibility.REJECT,
            f"candidate database integrity failed: {exc}",
        )

    if stored_contract_sha256 != expected_contract.sha256:
        return CandidateAssessment(
            CandidateCompatibility.REJECT,
            "candidate semantic contract does not match the current build",
        )
    if stored_revision_sha256 != expected_source_revision.sha256:
        return CandidateAssessment(
            CandidateCompatibility.SOURCE_REBASE,
            "candidate semantics match but the complete source revision changed",
            finalized=finalized,
        )
    return CandidateAssessment(
        CandidateCompatibility.EXACT,
        "candidate semantic contract and source revision match",
        finalized=finalized,
    )


__all__ = [
    "CandidateAssessment",
    "CandidateCompatibility",
    "assess_candidate",
]
