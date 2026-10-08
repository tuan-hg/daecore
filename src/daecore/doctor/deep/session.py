"""Production assembly for one installation-wide Deep Doctor campaign."""
from __future__ import annotations

import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from daecore.assurance.access import (
    AssuranceAuthorityError,
    AuthorityState,
    resolve_assurance_home,
)
from daecore.assurance.contracts import AssuranceArea
from daecore.assurance.deep import digest_identity, path_identity
from daecore.assurance.intent import load_validated_intent_registry
from daecore.assurance.monitoring import AssuranceMonitor
from daecore.assurance_runtime.authority import open_assurance_authority
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.assurance_runtime.provider_set import (
    build_assurance_provider_set,
    load_assurance_runtime_context,
)
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.doctor.deep.contracts import (
    DeepDoctorResult,
    DeepProviderRecord,
    DeepScanResult,
    ScanCompleteness,
    ScanTerminal,
)
from daecore.doctor.deep.identity import DeepSubjectIdentity
from daecore.doctor.deep.render import deep_progress_factory
from daecore.doctor.deep.runner import DeepCampaignRunner
from daecore.doctor.deep.store import DeepReceiptStore
from daecore.doctor.guidance import action_for_reason
from daecore.doctor.standard.contracts import CheckResult, DoctorVerdict
from daecore.doctor.standard.engine import assemble_standard_result
from daecore.time_utils import utc_now


def _scratch_capacity(scratch_root: Path | str | None) -> int:
    target = Path(scratch_root) if scratch_root is not None else Path(tempfile.gettempdir())
    probe = target.resolve(strict=False)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


def _key_provider_name(master: Any) -> str:
    """The content-free provider name for one resolved master."""
    provider = getattr(master, "provider", None)
    value = getattr(provider, "value", provider)
    return "unknown" if value is None else str(value)


def _unsealed_result(
    catalog,
    *,
    home: Path,
    reason_code: str,
    owner: str,
    action: str | None,
    completeness: ScanCompleteness,
    started_at: datetime,
    started_monotonic: float,
) -> DeepDoctorResult:
    area_order = {area: index for index, area in enumerate(AssuranceArea)}
    proofs = tuple(
        sorted(
            catalog.health_contracts.values(),
            key=lambda proof: (area_order[proof.area], proof.health_id),
        )
    )
    terminal = (
        ScanTerminal.INTERRUPTED
        if completeness is ScanCompleteness.INTERRUPTED
        else ScanTerminal.MISSING
    )
    records = tuple(
        DeepProviderRecord(
            health_id=proof.health_id,
            provider_id=proof.provider_id,
            provider_version=None,
            terminal=terminal,
            verdict=None,
            work_units=0,
            completed_units=0,
            work_unit="units",
            identity_digest=None,
            evidence_digest=None,
            reason_code=reason_code,
        )
        for proof in proofs
    )
    checks = tuple(
        CheckResult(
            check_id=proof.health_id,
            name=proof.public_name,
            area=proof.area,
            verdict=DoctorVerdict.FAILED,
            reason_code=reason_code,
            action=action_for_reason(reason_code),
        )
        for proof in proofs
    )
    duration_ms = max(0, round((time.monotonic() - started_monotonic) * 1000))
    standard = assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=False,
        duration_ms=duration_ms,
    )
    ended_at = utc_now()
    baseline = digest_identity(
        {
            "schema": "daecore.deep-unsealed-subject.v1",
            "catalog_digest": catalog.digest,
            "home": path_identity(home),
            "reason_code": reason_code,
        }
    )
    scan = DeepScanResult(
        scan_id=f"DS-unsealed-{baseline[:20]}",
        completeness=completeness,
        baseline_digest=baseline,
        seal_digest=None,
        providers=records,
        started_at=started_at,
        ended_at=ended_at,
    )
    completed = completeness is ScanCompleteness.PARTIAL
    return DeepDoctorResult(
        completed=completed,
        verdict=DoctorVerdict.FAILED,
        evidence_persisted=False,
        areas=standard.areas,
        duration_ms=duration_ms,
        scan=scan,
        blocker={
            "reason_code": reason_code,
            "owner": owner,
            "action": action,
        },
    )


def run_deep_doctor(
    *,
    home_dir: Path | str | None = None,
    config_override: Any | None = None,
    show_progress: bool = True,
    scratch_root: Path | str | None = None,
) -> DeepDoctorResult:
    """Run every available required proof under one pinned observation lease."""
    started_monotonic = time.monotonic()
    started_at = datetime.now(UTC)
    home = resolve_assurance_home(home_dir, config_override)
    catalog = build_builtin_catalog()
    runtime_context = load_assurance_runtime_context(config_override)
    config = runtime_context.config
    try:
        authority_context = open_assurance_authority(
            home_dir=home,
            config_override=config,
            read_only=False,
        )
        with authority_context as authority:
            from daecore.held_lock import acquire_held_lock
            from daecore.lifecycle_gate import lifecycle_state_dir

            state_dir = lifecycle_state_dir()
            scan_lease = acquire_held_lock(state_dir / "doctor-deep.lock")
            if scan_lease is None:
                return _unsealed_result(
                    catalog,
                    home=home,
                    reason_code="deep_scan_busy",
                    owner="Deep Doctor campaign",
                    action=(
                        "Run `daecore doctor --deep` again after the active "
                        "campaign finishes."
                    ),
                    completeness=ScanCompleteness.INTERRUPTED,
                    started_at=started_at,
                    started_monotonic=started_monotonic,
                )
            try:
                checkpoint_engine = CanonicalCheckpointEngine(
                    home,
                    bytes(authority.master.key),
                )
                provider_set = build_assurance_provider_set(
                    home=home,
                    config=config,
                    master=authority.master,
                    meta_store=authority.meta_store,
                    ledger=authority.ledger,
                    catalog=catalog,
                    checkpoint_engine=checkpoint_engine,
                    integrity_owner=authority.integrity,
                    workspace_count=runtime_context.workspace_count,
                    scratch_root=scratch_root,
                )
                monitor = AssuranceMonitor(
                    catalog,
                    provider_set.observations,
                    authority.ledger,
                    intents=load_validated_intent_registry(
                        home,
                        catalog.capabilities.values(),
                    ),
                    integrity_owner=authority.integrity,
                )
                store = DeepReceiptStore(
                    authority.meta_store,
                    authority.ledger,
                    monitor,
                    master_key=bytes(authority.master.key),
                    integrity_owner=authority.integrity,
                )
                index_base = Path(
                    getattr(config, "index_path", home / "index.db")
                )
                identity = DeepSubjectIdentity(
                    home,
                    catalog_digest=catalog.digest,
                    master_key=bytes(authority.master.key),
                    key_backend=_key_provider_name(authority.master),
                    index_base=index_base,
                )

                runner = DeepCampaignRunner(
                    catalog,
                    provider_set.deep,
                    store,
                    identity=identity,
                    intents=load_validated_intent_registry(
                        home,
                        catalog.capabilities.values(),
                    ),
                    scratch_capacity=lambda: _scratch_capacity(scratch_root),
                )
                return runner.run(
                    progress_factory=(deep_progress_factory() if show_progress else None),
                )
            finally:
                if scan_lease is not None:
                    scan_lease.release()
    except AssuranceAuthorityError as exc:
        reason_code = {
            AuthorityState.ABSENT: "authority_absent",
            AuthorityState.LOCKED: "store_locked",
            AuthorityState.UNAVAILABLE: "assurance_record_unavailable",
        }[exc.state]
        return _unsealed_result(
            catalog,
            home=home,
            reason_code=reason_code,
            owner="assurance authority",
            action=action_for_reason(reason_code),
            completeness=ScanCompleteness.PARTIAL,
            started_at=started_at,
            started_monotonic=started_monotonic,
        )


__all__ = ["run_deep_doctor"]
