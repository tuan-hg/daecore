"""Feature-owned assurance provider for the served retrieval generation."""
from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from daecore import file_probe
from daecore.assurance.campaign import (
    CampaignEstimate,
    digest_identity,
    sqlite_subject_identity,
)
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.file_status import warning_parameters
from daecore.retrieval.assurance import FILE_CHECK, FOLDER_CHECK
from daecore.retrieval.workspace_resolution import serving_workspace_ids
from daecore.time_utils import utc_now


@dataclass(frozen=True, slots=True)
class RetrievalInspection:
    present: bool
    generation: int | None = None
    chunk_count: int | None = None
    source_count: int | None = None
    config_hash_faults: int = 0
    fts_faults: int | None = None
    payload_faults: int | None = None
    authority_hash_faults: int = 0
    workspace_ledger_faults: int | None = None
    ledger_workspaces: int | None = None
    source_coverage_faults: int | None = None
    functional_probe_faults: int | None = None
    functional_probes: int | None = None
    publication_faults: int | None = None
    # The generation cannot serve both search lanes under the installed models,
    # so the daemon refuses every content call until it is rebuilt.
    index_faults: int = 0

    @property
    def consistency_faults(self) -> int:
        """One total derived from the named generation invariants."""
        return sum(
            value
            for value in (
                self.config_hash_faults,
                self.fts_faults,
                self.payload_faults,
                self.authority_hash_faults,
                self.workspace_ledger_faults,
                self.source_coverage_faults,
                self.functional_probe_faults,
                self.publication_faults,
            )
            if value is not None
        )


def _read_meta(connection: Any, key: str) -> str | None:
    row = connection.execute(
        "SELECT value FROM daecore_meta WHERE key=?",
        (key,),
    ).fetchone()
    return None if row is None else str(row[0])


def inspect_retrieval_generation(
    config: Any,
    master_key: bytes,
) -> RetrievalInspection:
    """Validate one stable served generation without query-side telemetry."""
    from daecore.retrieval.searcher import index_fault
    from daecore.security.key_material import derive_index_key
    from daecore.storage.index import connections, errors
    from daecore.storage.index.generations import capture_generation_snapshot

    snapshot = capture_generation_snapshot(config.index_path)
    if not file_probe.path_is_file(snapshot.path):
        return RetrievalInspection(
            present=False,
        )
    try:
        connection = connections.open_db_readonly(
            snapshot.path,
            encryption_key=derive_index_key(bytes(master_key)),
            allow_wal=True,
        )
    except errors.SchemaMismatchError:
        # Shared payload ownership is necessary even before body inspection.
        # Report the failed component instead of aborting Doctor's other checks;
        # serving refuses the same generation as an index fault.
        return RetrievalInspection(present=True, generation=snapshot.generation, payload_faults=1, index_faults=1)
    try:
        if index_fault(connection, config.embedder_model) is not None:
            return RetrievalInspection(present=True, generation=snapshot.generation, index_faults=1)
        expected_hash = (
            config.registry_signature
            if bool(getattr(config, "is_global", False))
            else config.index_signature()
        )
        config_hash_faults = int(
            _read_meta(connection, "config_hash") != expected_hash
        )
        authority_hash = getattr(config, "authority_geometry_hash", None)
        authority_hash_faults = 0
        if authority_hash:
            from daecore.config import AUTHORITY_GEOMETRY_HASH_META

            authority_hash_faults = int(
                _read_meta(connection, AUTHORITY_GEOMETRY_HASH_META)
                != authority_hash
            )
        return RetrievalInspection(
            present=True,
            generation=snapshot.generation,
            config_hash_faults=config_hash_faults,
            authority_hash_faults=authority_hash_faults,
        )
    finally:
        connection.close()


def _source_coverage_faults(connection: Any) -> int:
    """Each file whose searchable passages disagree with its ledger row counts once."""
    from daecore.storage.index.file_ledger import passage_faults

    return sum(1 for _ in passage_faults(connection))


_PROBE_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


# The populations dense discovery serves, probed in this order: live corpus occurrences, then current
# memory, so an installation with saved memory and no workspace is searched too. Neither includes an
# invalidated row; sealed copies have no sign-code partition row and must not be scored.
_PROBE_POPULATIONS = (
    "c.memory_id IS NULL AND c.corpus_state='live' AND c.invalid_at IS NULL",
    "c.memory_id IS NOT NULL AND c.invalid_at IS NULL",
)


def _probe_rows(connection: Any) -> tuple[str, list]:
    """The first population that holds rows, and up to 64 of its atoms with the workspace of their first row."""
    for population in _PROBE_POPULATIONS:
        rows = connection.execute(
            "SELECT a.atom_id, a.text_sha256, v.embedding_ref, "
            "(SELECT c.workspace_id FROM chunk_search_atoms r "
            f"JOIN chunks c ON c.id=r.chunk_id WHERE r.atom_id=a.atom_id AND {population} ORDER BY c.id LIMIT 1) "
            "FROM search_atoms a JOIN vec_chunks v ON v.rowid=a.atom_id "
            "WHERE EXISTS (SELECT 1 FROM chunk_search_atoms r "
            f"JOIN chunks c ON c.id=r.chunk_id WHERE r.atom_id=a.atom_id AND {population}) "
            "ORDER BY a.atom_id LIMIT 64"
        ).fetchall()
        if rows:
            return population, rows
    return _PROBE_POPULATIONS[0], []


def _functional_retrieval_probe(connection: Any) -> tuple[int, int]:
    """Exercise lexical and uncached dense retrieval without serving or telemetry."""
    population, rows = _probe_rows(connection)
    if not rows:
        return 0, 0
    from daecore.storage.index.errors import SchemaMismatchError
    from daecore.storage.index.payloads import payloads, read_texts

    try:
        texts = read_texts(connection, (row[1] for row in rows))
        vectors = payloads(connection).read(row[2] for row in rows)
    except (SchemaMismatchError, UnicodeDecodeError):
        return 2, 2
    rows = [(row[0], text, vector, row[3]) for row, text, vector in zip(rows, texts, vectors, strict=True)]

    selected = None
    tokens: tuple[str, ...] = ()
    for row in rows:
        unique = dict.fromkeys(
            token.casefold()
            for token in _PROBE_TOKEN.findall(str(row[1]))
            if len(token) >= 2
        )
        if unique:
            selected = row
            tokens = tuple(unique)[:16]
            break
    if selected is None:
        # A punctuation-only sample has no keyword to look up. Its vector is still searchable.
        selected = rows[0]

    rowid = int(selected[0])
    from daecore.retrieval.lexical import matching
    from daecore.storage.native import BLOCK_ROWS

    lexical_fault = False
    if tokens:
        try:
            masks = dict(matching(lambda: connection, [' '.join(tokens)]))
            bits = masks.get(rowid // BLOCK_ROWS)
            lexical_fault = bits is None or not bits[(rowid % BLOCK_ROWS) // 8] & (1 << (rowid % 8))
        except SchemaMismatchError:
            lexical_fault = True

    from daecore.retrieval.dense import retrieve
    from daecore.retrieval.selection import MEMORY_SCOPE, ChunkSelection
    from daecore.storage.index.vector_encoding import unpack_embedding

    try:
        query = unpack_embedding(bytes(selected[2]))
        # The probe verifies the lane, not the population: dense discovery
        # reads only the atom's own partitions, uncached.
        if population == _PROBE_POPULATIONS[0]:
            selection = (
                ChunkSelection.corpus()
                & ChunkSelection('c.atom_id=? AND c.workspace_id IS ?', (rowid, selected[3]),
                                 frozenset({'corpus:' + (selected[3] or '')}))
            )
        else:
            selection = ChunkSelection.memory() & ChunkSelection('c.atom_id=?', (rowid,), frozenset({MEMORY_SCOPE}))
        hits = retrieve(connection, None, [query], 1, selection)[0]
        dense_ok = bool(hits and hits[0][0] == rowid and abs(hits[0][1] - 1.) <= 1e-6)
    except (TypeError, ValueError, SchemaMismatchError):
        dense_ok = False
    return 1 + bool(tokens), int(lexical_fault) + int(not dense_ok)


def inspect_retrieval_generation_full(
    config: Any,
    master_key: bytes,
) -> RetrievalInspection:
    """Seal publication, source coverage, and both retrieval execution lanes."""
    from daecore.retrieval.build import state
    from daecore.retrieval.searcher import index_fault
    from daecore.security.key_material import derive_index_key
    from daecore.sqlite_identity import require_database_integrity
    from daecore.storage.index import connections, errors, model_policy, profiles
    from daecore.storage.index.generations import capture_generation_snapshot

    snapshot = capture_generation_snapshot(config.index_path)
    if not file_probe.path_is_file(snapshot.path):
        return RetrievalInspection(
            present=False,
        )
    try:
        connection = connections.open_db_readonly(
            snapshot.path,
            encryption_key=derive_index_key(bytes(master_key)),
            allow_wal=True,
        )
    except errors.SchemaMismatchError:
        # Shared payload ownership is necessary even before body inspection.
        # Report the failed component instead of aborting Doctor's other checks;
        # serving refuses the same generation as an index fault.
        return RetrievalInspection(present=True, generation=snapshot.generation, payload_faults=1, index_faults=1)
    try:
        require_database_integrity(connection)
        index_faults = int(index_fault(connection, config.embedder_model) is not None)
        try:
            # The deep checks need the current layout at the installed vector
            # width. Vectors of another model are the fault counted above and
            # leave every other check running.
            profiles.verify_schema(connection, embed_dim=model_policy.infer_embed_dim(config.embedder_model))
        except errors.SchemaMismatchError:
            return RetrievalInspection(present=True, generation=snapshot.generation, index_faults=1)
        chunk_count = int(connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        source_count = int(
            connection.execute("SELECT COUNT(DISTINCT source) FROM chunks").fetchone()[0]
        )
        from daecore.storage.index.lexical import verify_integrity

        keyword_faults = 0
        try:
            verify_integrity(connection)
        except errors.SchemaMismatchError:
            keyword_faults = 1
        from daecore.storage.index.payloads import verify_payloads

        payload_faults = 0
        try:
            verify_payloads(connection)
        except errors.SchemaMismatchError:
            payload_faults = 1
        expected_hash = (
            config.registry_signature
            if bool(getattr(config, "is_global", False))
            else config.index_signature()
        )
        config_hash_faults = int(
            _read_meta(connection, "config_hash") != expected_hash
        )
        from daecore.storage.index.search_atoms import search_integrity_faults

        fts_faults = keyword_faults + len(search_integrity_faults(connection))
        authority_hash = getattr(config, "authority_geometry_hash", None)
        authority_hash_faults = 0
        if authority_hash:
            from daecore.config import AUTHORITY_GEOMETRY_HASH_META

            authority_hash_faults = int(
                _read_meta(connection, AUTHORITY_GEOMETRY_HASH_META) != authority_hash
            )
        ledger_workspaces = connection.execute("SELECT COUNT(*) FROM ledger_workspaces").fetchone()[0]
        workspace_ledger_faults = connection.execute(
            "SELECT COUNT(DISTINCT f.workspace_id) FROM ledger_files f "
            "LEFT JOIN ledger_workspaces w USING (workspace_id) WHERE w.workspace_id IS NULL"
        ).fetchone()[0]
        source_faults = _source_coverage_faults(connection)
        functional_probes, functional_faults = _functional_retrieval_probe(connection)

        publication_faults = int(snapshot.generation is None)
        try:
            handoff = state.read_ledger_handoff(connection)
            receipt = state.read_finalized_build_receipt(connection)
            if handoff is not None:
                publication_faults += int(handoff.phase != state.HANDOFF_COMPLETE
                                          or receipt is not None)
            elif receipt is not None and receipt.handoff_sha256 is not None:
                publication_faults += 1
        except state.BuildStateIntegrityError:
            publication_faults += 1

        return RetrievalInspection(
            present=True,
            generation=snapshot.generation,
            chunk_count=chunk_count,
            source_count=source_count,
            config_hash_faults=config_hash_faults,
            fts_faults=fts_faults,
            payload_faults=payload_faults,
            authority_hash_faults=authority_hash_faults,
            workspace_ledger_faults=workspace_ledger_faults,
            ledger_workspaces=ledger_workspaces,
            source_coverage_faults=source_faults,
            functional_probe_faults=functional_faults,
            functional_probes=functional_probes,
            publication_faults=publication_faults,
            index_faults=index_faults,
        )
    finally:
        connection.close()


class RetrievalProvider:
    provider_id = "index.retrieval.provider"
    provider_version = "4"

    def __init__(
        self,
        config: Any,
        master_key: bytes,
        *,
        workspace_count: int | None,
        inspector: Callable[[], RetrievalInspection] | None = None,
        full_inspector: Callable[[], RetrievalInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._config = config
        self._master_key = bytes(master_key)
        self._workspace_count = workspace_count
        self._inspector = inspector or (
            lambda: inspect_retrieval_generation(
                self._config,
                self._master_key,
            )
        )
        self._full_inspector = full_inspector or (
            lambda: inspect_retrieval_generation_full(
                self._config,
                self._master_key,
            )
        )
        self._clock = clock

    def evidence_changed_at(
        self, counts: Mapping[str, int], reason_code: str | None,
    ) -> datetime | None:
        """Compare served identity only; never open or inspect the index here."""
        generation = counts.get("generation")
        if generation is None and reason_code not in {
            "retrieval_generation_missing", "retrieval_not_initialized",
        }:
            # A pointer change cannot establish recovery from a provider error
            # whose result was never attributed to an index generation.
            return None
        from daecore.storage.index.generations import capture_generation_snapshot

        snapshot = capture_generation_snapshot(self._config.index_path)
        if snapshot.generation == generation:
            return None
        if snapshot.generation is None or snapshot.pointer_created_at is None:
            raise ValueError("recorded generation has no current serving pointer")
        return datetime.fromtimestamp(snapshot.pointer_created_at, tz=UTC)

    def observe(self, health: HealthContract) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._inspector())

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_health(health)
        return self._result_for(self._full_inspector())

    def _result_for(self, inspection: RetrievalInspection) -> ProviderResult:
        counts: dict[str, int] = {
            "consistency_faults": inspection.consistency_faults,
        }
        if self._workspace_count is not None:
            counts['workspaces'] = self._workspace_count
        optional_counts = {
            "config_hash_faults": inspection.config_hash_faults,
            "fts_faults": inspection.fts_faults,
            "payload_faults": inspection.payload_faults,
            "authority_hash_faults": inspection.authority_hash_faults,
            "workspace_ledger_faults": inspection.workspace_ledger_faults,
            "functional_probe_faults": inspection.functional_probe_faults,
            "publication_faults": inspection.publication_faults,
            "source_coverage_faults": inspection.source_coverage_faults,
        }
        if inspection.index_faults:
            counts["index_faults"] = inspection.index_faults
        if inspection.functional_probes == 1:
            counts["keyword_probe_skipped"] = 1
        counts.update(
            (name, value)
            for name, value in optional_counts.items()
            if value is not None
        )
        # Freshness reads the generation to detect a replaced subject, so it
        # stays a fact; the totals below only grow with the corpus.
        if inspection.generation is not None:
            counts["generation"] = inspection.generation
        measures = {
            name: value
            for name, value in (
                ("chunks", inspection.chunk_count),
                ("ledger_workspaces", inspection.ledger_workspaces),
                ("sources", inspection.source_count),
            )
            if value is not None
        }
        if not inspection.present:
            if self._workspace_count is None:
                verdict, reason = ObservationVerdict.FAIL, 'workspace_registry_unavailable'
            elif self._workspace_count:
                verdict, reason = ObservationVerdict.FAIL, "retrieval_generation_missing"
            else:
                verdict, reason = ObservationVerdict.NOT_APPLICABLE, "retrieval_not_initialized"
        elif inspection.index_faults:
            verdict, reason = ObservationVerdict.FAIL, "retrieval_index_unusable"
        elif inspection.consistency_faults:
            verdict, reason = ObservationVerdict.FAIL, "retrieval_generation_inconsistent"
        else:
            verdict, reason = ObservationVerdict.PASS, "retrieval_generation_verified"
        return self._result(verdict, reason, counts, measures)

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        self._require_health(health)
        from daecore.storage.index.generations import capture_generation_snapshot

        snapshot = capture_generation_snapshot(self._config.index_path)
        subject = sqlite_subject_identity(snapshot.path)
        if file_probe.path_is_file(snapshot.path):
            from contextlib import closing

            from daecore.security.key_material import derive_index_key
            from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable
            from daecore.storage.index import connections, errors

            try:
                with closing(connections.open_db_readonly(
                    snapshot.path, encryption_key=derive_index_key(self._master_key),
                    allow_wal=True, metadata_only=True,
                )) as connection:
                    binding = connection.execute('SELECT catalog FROM shared_payloads WHERE id=1').fetchone()
                if binding is not None:
                    payload_path = (snapshot.path.parent / binding[0]).resolve()
                    subject.update({f'payload_{name}': value for name, value in sqlite_subject_identity(payload_path).items()})
            except (EncryptedDbUnavailable, errors.SchemaMismatchError, *DB_ERRORS):
                # A damaged binding is still a measurable main-file subject;
                # the inspection records the actual ownership failure.
                subject['payloads'] = {'state': 'unavailable'}
        work = sum(
            int(item.get("size", 0))
            for item in subject.values()
            if item.get("state") == "file"
        )
        return CampaignEstimate(
            identity_digest=digest_identity(
                {
                    "schema": "daecore.retrieval-assurance-subject.v2",
                    "generation": snapshot.generation,
                    "token": list(snapshot.token),
                    **subject,
                }
            ),
            work_units=max(1, work),
            work_unit="bytes",
        )

    def _require_health(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("retrieval provider received the wrong health contract")

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: dict[str, int],
        measures: dict[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
            measures=measures,
        )


class WorkspaceLedgerProvider:
    """Observe one content-free file or folder finding on the served generation."""

    provider_version = '1'

    def __init__(self, stem, config, master_key, *, clock=utc_now):
        if stem not in (FILE_CHECK, FOLDER_CHECK):
            raise ValueError('unknown workspace ledger check')
        self.provider_id = f'{stem}.provider'
        self._files = stem == FILE_CHECK
        self._config = config
        self._master_key = master_key
        self._clock = clock

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        """The ledger belongs to the served index; these checks never inspect its payload catalog."""
        from daecore.storage.index.generations import capture_generation_snapshot

        snapshot = capture_generation_snapshot(self._config.index_path)
        identity = dict(health=health.health_id, generation=snapshot.generation, token=list(snapshot.token),
                        index=sqlite_subject_identity(snapshot.path), workspaces=serving_workspace_ids())
        return CampaignEstimate(identity_digest=digest_identity(identity), work_units=1, work_unit='checks')

    def observe(self, health: HealthContract) -> ProviderResult:
        from contextlib import closing

        from daecore.security.key_material import derive_index_key
        from daecore.storage.index import connections, file_ledger
        from daecore.storage.index.generations import capture_generation_snapshot

        if health.provider_id != self.provider_id:
            raise ValueError('workspace ledger provider received the wrong health contract')
        at = self._clock()
        snapshot = capture_generation_snapshot(self._config.index_path)
        counts = {}
        if not file_probe.path_is_file(snapshot.path):
            verdict, reason = ObservationVerdict.NOT_APPLICABLE, 'retrieval_not_initialized'
        else:
            from daecore.document_extraction.level import paused_reader_suffixes

            params = warning_parameters(at, paused_suffixes=paused_reader_suffixes() if self._files else ())
            serving = serving_workspace_ids()
            with closing(connections.open_db_readonly(snapshot.path, encryption_key=derive_index_key(self._master_key),
                                                      allow_wal=True, metadata_only=True, require_current_schema=True)) as conn:
                if self._files:
                    counts = file_ledger.file_warning_counts(conn, serving, **params)
                    warns = any(counts.values())
                    reason = 'workspace_files_need_attention' if warns else 'workspace_files_current'
                else:
                    folders = file_ledger.folder_decisions(conn, serving, overdue_before=params['overdue_before'])
                    overdue = sum(item['needs_attention'] for item in folders)
                    counts = dict(unlisted_folders=len(folders), overdue_folders=overdue)
                    warns = bool(overdue)
                    reason = ('workspace_folders_overdue' if warns else
                              'workspace_folders_unlisted' if folders else 'workspace_folders_listed')
            verdict = ObservationVerdict.WARN if warns else ObservationVerdict.PASS
        return ProviderResult(verdict, digest_evidence(self.provider_id, verdict, reason, counts),
                              counts=counts, reason_code=reason, observed_at=at)


__all__ = [
    "FILE_CHECK",
    "FOLDER_CHECK",
    "RetrievalInspection",
    "RetrievalProvider",
    "WorkspaceLedgerProvider",
    "inspect_retrieval_generation",
    "inspect_retrieval_generation_full",
]
