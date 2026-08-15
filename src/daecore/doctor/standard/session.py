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
from daecore.assurance.contracts import StandardEvidencePolicy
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
from daecore.assurance.repair.builtin import build_builtin_repair_registry
from daecore.assurance.repair.engine import RepairEngine, RepairSource
from daecore.backup.checkpoint import CanonicalCheckpointEngine
from daecore.config.assurance_provider import RuntimeConfigurationProvider
from daecore.daemon.assurance_provider import BackgroundServicesProvider
from daecore.doctor.standard.contracts import CheckResult, DoctorResult, doctor_verdict
from daecore.doctor.standard.engine import assemble_standard_result
from daecore.doctor.standard.runner import StandardDoctorRunner
from daecore.storage.assurance_provider import StorageEncryptionProvider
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


def _live_providers(
    home: Path,
    *,
    key_verdict: Any | None,
) -> ProviderRegistry:
    storage = StorageEncryptionProvider(
        home,
        key_verdict_supplier=lambda: key_verdict,
    )
    return ProviderRegistry(
        (
            RuntimeConfigurationProvider(home),
            storage,
            BackgroundServicesProvider(home),
        )
    )


def _ephemeral_result(
    catalog: AssuranceCatalog,
    home: Path,
    *,
    reason_code: str,
    key_verdict: Any | None,
    authority_absent: bool,
    started: float,
    clock=time.monotonic,
) -> DoctorResult:
    providers = _live_providers(home, key_verdict=key_verdict)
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
        elif health.standard_evidence is StandardEvidencePolicy.LIVE_BOUNDED:
            provider = providers.get(health.provider_id)
            if provider is None:
                verdict = ObservationVerdict.FAIL
                result = ProviderResult(
                    verdict,
                    digest_evidence(health.provider_id, verdict, "provider_missing"),
                    reason_code="provider_missing",
                    observed_at=utc_now(),
                )
            else:
                try:
                    result = provider.observe(health)
                except Exception:  # noqa: BLE001 - one probe cannot erase nine-area output
                    verdict = ObservationVerdict.FAIL
                    result = ProviderResult(
                        verdict,
                        digest_evidence(health.provider_id, verdict, "provider_crashed"),
                        reason_code="provider_crashed",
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
    ledger,
    repair_registry,
    checkpoint_engine,
    config: Any | None,
    workspace_roots: tuple[Path, ...],
    workspace_count: int,
) -> ProviderRegistry:
    return build_assurance_provider_set(
        home=home,
        config=config,
        key_verdict=key_verdict,
        ledger=ledger,
        catalog=catalog,
        repair_registry=repair_registry,
        checkpoint_engine=checkpoint_engine,
        workspace_roots=workspace_roots,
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
        runtime_context = replace(
            runtime_context,
            workspace_roots=(Path(workspace_root).resolve(strict=False),),
            workspace_count=1,
        )
    try:
        with open_assurance_authority(
            home_dir=home,
            key_resolver=key_resolver,
        ) as authority:
            ledger = authority.ledger
            repair_registry = build_builtin_repair_registry()
            repair_engine = RepairEngine(ledger, repair_registry)
            checkpoint_engine = CanonicalCheckpointEngine(
                home,
                bytes(authority.key_verdict.key),
            )
            providers = _provider_registry(
                home,
                catalog=catalog,
                key_verdict=authority.key_verdict,
                ledger=ledger,
                repair_registry=repair_registry,
                checkpoint_engine=checkpoint_engine,
                config=runtime_context.config,
                workspace_roots=runtime_context.workspace_roots,
                workspace_count=runtime_context.workspace_count,
            )
            monitor = AssuranceMonitor(
                catalog,
                providers,
                ledger,
                intents=_read_intents(home, catalog),
                repair_engine=repair_engine,
                repair_source=RepairSource.STANDARD,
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
            key_verdict=None,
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
            key_verdict=None,
            authority_absent=False,
            started=started,
            clock=clock,
        )


__all__ = ["run_standard_doctor"]
