"""The Index integrity check: whether the served search index can answer, and whether its parts agree."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import closing
from datetime import UTC, datetime
from typing import Any

from daecore import file_probe
from daecore.assurance.campaign import CampaignEstimate, digest_identity, sqlite_subject_identity
from daecore.assurance.contracts import HealthContract
from daecore.assurance.providers import ObservationVerdict, ProviderResult, digest_evidence
from daecore.retrieval.assurance_provider.inspection import (
    RetrievalInspection,
    capture_served,
    inspect_retrieval_generation,
)
from daecore.time_utils import utc_now


class RetrievalProvider:
    provider_id = "index.retrieval.provider"
    provider_version = "6"

    def __init__(self, config: Any, master_key: bytes, *, workspace_count: int | None,
                 inspector: Callable[[], RetrievalInspection] | None = None,
                 full_inspector: Callable[[], RetrievalInspection] | None = None, clock=utc_now) -> None:
        self._config = config
        self._master_key = bytes(master_key)
        self._workspace_count = workspace_count
        self._inspector = inspector or (lambda: inspect_retrieval_generation(self._config, self._master_key))
        self._full_inspector = full_inspector or self._inspect_fully
        self._clock = clock

    def evidence_changed_at(self, counts: Mapping[str, int], reason_code: str | None) -> datetime | None:
        """Compare served identity only; never open or inspect the index here."""
        generation = counts.get("generation")
        if generation is None and reason_code not in {"retrieval_generation_missing", "retrieval_not_initialized"}:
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
        self._require_own(health)
        return self._result_for(self._inspector())

    def observe_campaign(self, health: HealthContract, _plan: Any) -> ProviderResult:
        self._require_own(health)
        return self._result_for(self._full_inspector())

    def _inspect_fully(self) -> RetrievalInspection:
        from daecore.retrieval.assurance_provider.full_inspection import (
            inspect_retrieval_generation_full,
        )

        return inspect_retrieval_generation_full(self._config, self._master_key)

    def _require_own(self, health: HealthContract) -> None:
        if health.provider_id != self.provider_id:
            raise ValueError("retrieval provider received the wrong health contract")

    def _result_for(self, inspection: RetrievalInspection) -> ProviderResult:
        verdict, reason = self._judge(inspection)
        counts = inspection.counts()
        if self._workspace_count is not None:
            counts['workspaces'] = self._workspace_count
        return ProviderResult(
            verdict, digest_evidence(self.provider_id, verdict, reason, counts), reason_code=reason, counts=counts,
            observed_at=self._clock(), measures=inspection.measures(),
            details=(inspection.unknown_format,) if inspection.unknown_format else inspection.leftovers[:20])

    def _judge(self, inspection: RetrievalInspection) -> tuple[ObservationVerdict, str]:
        if not inspection.present:
            if self._workspace_count is None:
                return ObservationVerdict.FAIL, 'workspace_registry_unavailable'
            if self._workspace_count:
                return ObservationVerdict.FAIL, "retrieval_generation_missing"
            return ObservationVerdict.NOT_APPLICABLE, "retrieval_not_initialized"
        if inspection.unknown_format:
            return ObservationVerdict.FAIL, "retrieval_index_format_unknown"
        if inspection.index_faults:
            return ObservationVerdict.FAIL, "retrieval_index_unusable"
        if inspection.consistency_faults:
            return ObservationVerdict.FAIL, "retrieval_generation_inconsistent"
        if inspection.leftovers:
            return ObservationVerdict.WARN, "workspace_leftovers"
        if inspection.workspaces_owing_rules:
            return ObservationVerdict.WARN, "workspace_rules_pending"
        return ObservationVerdict.PASS, "retrieval_generation_verified"

    def campaign_estimate(self, health: HealthContract) -> CampaignEstimate:
        self._require_own(health)
        snapshot, selected = capture_served(self._config.index_path)
        subject = {} if snapshot is None else sqlite_subject_identity(snapshot.path)
        if snapshot is not None and file_probe.path_is_file(snapshot.path):
            subject |= self._payload_identity(snapshot.path)
        work = sum(int(item.get("size", 0)) for item in subject.values() if item.get("state") == "file")
        return CampaignEstimate(
            identity_digest=digest_identity({
                "schema": "daecore.retrieval-assurance-subject.v2",
                **selected,
                **subject,
            }),
            work_units=max(1, work), work_unit="bytes")

    def _payload_identity(self, index) -> dict[str, dict[str, object]]:
        """The file of shared texts and vectors this index reads."""
        from daecore.security.key_material import derive_index_key
        from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable
        from daecore.storage.index import connections, errors

        try:
            with closing(connections.open_db_readonly(
                    index, encryption_key=derive_index_key(self._master_key), allow_wal=True, metadata_only=True)) as conn:
                binding = conn.execute('SELECT catalog FROM shared_payloads WHERE id=1').fetchone()
            if binding is None:
                return {}
            shared = sqlite_subject_identity((index.parent / binding[0]).resolve())
        except (EncryptedDbUnavailable, errors.SchemaMismatchError, *DB_ERRORS):
            # A damaged binding is still a measurable main-file subject;
            # the inspection records the actual ownership failure.
            return {'payloads': {'state': 'unavailable'}}
        return {f'payload_{name}': value for name, value in shared.items()}


__all__ = ["RetrievalProvider"]
