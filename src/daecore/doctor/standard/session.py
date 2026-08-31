"""Installation bootstrap for the non-provisioning standard Doctor run."""
from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore.assurance.access import (
    AssuranceAuthorityError,
    AuthorityState,
    open_assurance_authority,
    resolve_assurance_home,
)
from daecore.assurance.builtin import build_builtin_catalog
from daecore.assurance.catalog import AssuranceCatalog
from daecore.assurance.intent import (
    IntentRegistry,
    load_validated_intent_registry,
    resolve_capability_intent,
)
from daecore.assurance.monitoring import AssuranceMonitor
from daecore.assurance.provider_set import (
    build_assurance_provider_set,
    load_assurance_runtime_context,
)
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderRegistry,
    ProviderResult,
    digest_evidence,
)
from daecore.backup.checkpoint import CanonicalCheckpointEngine
from daecore.doctor.guidance import action_for_reason
from daecore.doctor.standard.contracts import CheckResult, DoctorResult, doctor_verdict
from daecore.doctor.standard.engine import assemble_standard_result
from daecore.doctor.standard.runner import StandardDoctorRunner
from daecore.time_utils import format_time, utc_now


def _key_verdict(*, existing_store: bool):
    from daecore.security.sqlcipher_keystore import resolve_key

    return resolve_key(
        config=None,
        encryption_required=False,
        create=False,
        existing_store=existing_store,
    )


def _read_intents(home: Path, catalog: AssuranceCatalog) -> IntentRegistry:
    return load_validated_intent_registry(home, catalog.capabilities.values())


def _ephemeral_result(
    catalog: AssuranceCatalog,
    home: Path,
    *,
    reason_code: str,
    authority_absent: bool,
    started: float,
    clock=time.monotonic,
) -> DoctorResult:
    intents = _read_intents(home, catalog)
    checks: list[CheckResult] = []
    for health in catalog.ordered_health_contracts:
        capability = catalog.capabilities[health.capability_id]
        intent = resolve_capability_intent(capability, intents)
        result: ProviderResult
        if not intent.valid:
            verdict = ObservationVerdict.FAIL
            current_reason = intent.reason_code
            result = ProviderResult(
                verdict,
                digest_evidence(health.provider_id, verdict, current_reason),
                reason_code=current_reason,
                observed_at=utc_now(),
            )
        elif not intent.applicable:
            verdict = ObservationVerdict.NOT_APPLICABLE
            current_reason = intent.reason_code
            result = ProviderResult(
                verdict,
                digest_evidence(health.provider_id, verdict, current_reason),
                reason_code=current_reason,
                observed_at=utc_now(),
            )
        else:
            verdict = (
                ObservationVerdict.NOT_APPLICABLE
                if authority_absent and health.health_id == "recovery.checkpoints.health"
                else ObservationVerdict.FAIL
            )
            current_reason = (
                "recovery_not_yet_applicable"
                if verdict is ObservationVerdict.NOT_APPLICABLE
                else reason_code
            )
            result = ProviderResult(
                verdict,
                digest_evidence(health.provider_id, verdict, current_reason),
                reason_code=current_reason,
                observed_at=utc_now(),
            )
        checks.append(
            CheckResult(
                check_id=health.health_id,
                name=health.public_name,
                area=health.area,
                verdict=doctor_verdict(result.verdict),
                reason_code=result.reason_code,
                action=action_for_reason(result.reason_code),
                evidence_digest=result.evidence_digest,
                observed_at=format_time(result.observed_at or utc_now()),
                counts=result.counts,
            )
        )
    return assemble_standard_result(
        checks,
        completed=True,
        evidence_persisted=False,
        duration_ms=max(0, round((clock() - started) * 1000)),
    )


def _provider_registry(
    home: Path,
    *,
    catalog: AssuranceCatalog,
    key_verdict: Any,
    meta_store,
    ledger,
    checkpoint_engine,
    integrity_owner,
    config: Any | None,
    workspace_count: int,
) -> ProviderRegistry:
    return build_assurance_provider_set(
        home=home,
        config=config,
        key_verdict=key_verdict,
        meta_store=meta_store,
        ledger=ledger,
        catalog=catalog,
        checkpoint_engine=checkpoint_engine,
        integrity_owner=integrity_owner,
        workspace_count=workspace_count,
    ).observations


def run_standard_doctor(
    *,
    home_dir: Path | str | None = None,
    config_override: Any | None = None,
    workspace_root: Path | str | None = None,
    key_resolver=_key_verdict,
    clock=time.monotonic,
) -> DoctorResult:
    """Run standard Doctor without provisioning absent or unreadable authority."""
    started = clock()
    home = resolve_assurance_home(home_dir, config_override)
    catalog = build_builtin_catalog()
    runtime_context = load_assurance_runtime_context(config_override)
    if workspace_root is not None:
        runtime_context = replace(runtime_context, workspace_count=1)
    try:
        with open_assurance_authority(
            home_dir=home,
            key_resolver=key_resolver,
        ) as authority:
            ledger = authority.ledger
            checkpoint_engine = CanonicalCheckpointEngine(
                home,
                bytes(authority.key_verdict.key),
            )
            providers = _provider_registry(
                home,
                catalog=catalog,
                key_verdict=authority.key_verdict,
                meta_store=authority.meta_store,
                ledger=ledger,
                checkpoint_engine=checkpoint_engine,
                integrity_owner=authority.integrity,
                config=runtime_context.config,
                workspace_count=runtime_context.workspace_count,
            )
            monitor = AssuranceMonitor(
                catalog,
                providers,
                ledger,
                intents=_read_intents(home, catalog),
                integrity_owner=authority.integrity,
            )
            result = StandardDoctorRunner(catalog, monitor, ledger, clock=clock).run()
            return replace(
                result,
                duration_ms=max(0, round((clock() - started) * 1000)),
            )
    except AssuranceAuthorityError as exc:
        reason_code = {
            AuthorityState.ABSENT: "authority_absent",
            AuthorityState.LOCKED: "store_locked",
            AuthorityState.UNAVAILABLE: "assurance_record_unavailable",
        }[exc.state]
        return _ephemeral_result(
            catalog,
            home,
            reason_code=reason_code,
            authority_absent=exc.state is AuthorityState.ABSENT,
            started=started,
            clock=clock,
        )
    except (OSError, RuntimeError, ValueError):
        # A store/open/projection/write failure cannot claim a sealed standard
        # result and must not fall through to repair admission.
        return _ephemeral_result(
            catalog,
            home,
            reason_code="assurance_record_unavailable",
            authority_absent=False,
            started=started,
            clock=clock,
        )


__all__ = ["run_standard_doctor"]
