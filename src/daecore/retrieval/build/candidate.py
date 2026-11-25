"""Compatibility assessment for unserved, resumable index candidates."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from daecore.retrieval.build.contract import BuildSemanticContract, SourceRevision
from daecore.retrieval.build.state import (
    BuildStateIntegrityError,
    corpus_membership,
    read_build_manifest,
    read_completed_stages,
    read_finalized_build_receipt,
    read_ledger_build_record,
    read_source_revision,
    vector_membership,
    verify_finalized_build_receipt,
    verify_stage_membership,
)
from daecore.storage.database import is_database_interruption
from daecore.storage.index import connections, errors, file_ledger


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


def verify_completed_stages(conn) -> None:
    """Check each stage a candidate sealed against what it holds now; a mismatch is an integrity fault."""
    for stage in read_completed_stages(conn):
        if stage.stage == "rows":
            verify_stage_membership(
                conn,
                stage="rows",
                actual_item_ids=corpus_membership(conn),
                ordered_unique=True,
            )
            try:
                from daecore.storage.index.lexical import verify_integrity

                verify_integrity(conn)
            except errors.SchemaMismatchError as exc:
                raise BuildStateIntegrityError(
                    "completed row stage does not match keyword membership"
                ) from exc
        elif stage.stage == "embed":
            verify_stage_membership(
                conn,
                stage="embed",
                actual_item_ids=vector_membership(conn),
                ordered_unique=True,
            )
        elif stage.stage == "ledger":
            # Completed with `rows` by a build on the file ledger: its file rows and workspace records.
            verify_stage_membership(
                conn,
                stage="ledger",
                actual_item_ids=file_ledger.membership(conn),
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
    return _assess(path, expected_contract=expected_contract, expected_revision_sha256=expected_source_revision.sha256,
                   encryption_key=encryption_key, ledger=False)


def assess_ledger_candidate(
    path: str | Path,
    *,
    expected_contract: BuildSemanticContract,
    expected_basis_sha256: str,
    encryption_key: bytes | None = None,
) -> CandidateAssessment:
    """Verify one unserved candidate built on the file ledger against the basis a build would start from now.

    Such a candidate records no source rows, so its manifest's basis digest is compared directly. A candidate
    started from another basis is rejected, never rebased: its copy, its start or its policies no longer hold.
    """
    return _assess(path, expected_contract=expected_contract, expected_revision_sha256=expected_basis_sha256,
                   encryption_key=encryption_key, ledger=True)


def _assess(path: str | Path, *, expected_contract: BuildSemanticContract, expected_revision_sha256: str,
            encryption_key: bytes | None, ledger: bool) -> CandidateAssessment:
    try:
        conn = connections.open_db(path, encryption_key=encryption_key)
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
                if ledger:
                    read_ledger_build_record(conn)
                    stored_revision_sha256 = manifest.source_revision_sha256
                else:
                    stored_revision_sha256 = read_source_revision(conn).sha256
                verify_completed_stages(conn)
                stored_contract_sha256 = manifest.semantic_contract_sha256
                finalized = False
        finally:
            conn.close()
    except BuildStateIntegrityError as exc:
        return CandidateAssessment(
            CandidateCompatibility.REJECT,
            f"candidate checkpoint integrity failed: {exc}",
        )
    except Exception as exc:
        if is_database_interruption(exc) or not connections.is_database_error(exc):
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
    if stored_revision_sha256 != expected_revision_sha256 and ledger:
        return CandidateAssessment(
            CandidateCompatibility.REJECT,
            "candidate was started from another ledger basis",
        )
    if stored_revision_sha256 != expected_revision_sha256:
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
    "assess_ledger_candidate",
    "verify_completed_stages",
]
