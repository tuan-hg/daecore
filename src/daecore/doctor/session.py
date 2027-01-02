"""Production assembly for one installation-wide Doctor campaign."""
from __future__ import annotations

import tempfile
import time
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from daecore import disk_capacity
from daecore.assurance.access import (
    AssuranceAuthorityError,
    AuthorityState,
    resolve_assurance_home,
)
from daecore.assurance.campaign import digest_identity, path_identity
from daecore.assurance.intent import load_validated_intent_registry
from daecore.assurance.monitoring import AssuranceMonitor
from daecore.assurance_runtime.authority import open_assurance_authority, resolve_assurance_master
from daecore.assurance_runtime.builtin import build_builtin_catalog
from daecore.assurance_runtime.provider_set import (
    build_assurance_provider_set,
    load_assurance_runtime_context,
)
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.doctor.contracts import (
    DoctorResult,
    DoctorVerdict,
    ScanCompleteness,
    ScanResult,
    ScanTerminal,
)
from daecore.doctor.findings import action_for_reason
from daecore.doctor.identity import SubjectIdentity
from daecore.doctor.progress import CheckTimes, DoctorTimes
from daecore.doctor.records import reported_check, unobserved_record
from daecore.doctor.results import summarize_checks
from daecore.doctor.runner import CampaignRunner
from daecore.doctor.store import ReceiptStore
from daecore.relay_support.diagnostics import suppress_notes
from daecore.time_utils import utc_now


def _scratch_capacity(scratch_root: Path | str | None) -> int:
    target = Path(scratch_root) if scratch_root is not None else Path(tempfile.gettempdir())
    probe = target.resolve(strict=False)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return int(disk_capacity.free_bytes(probe))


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
) -> DoctorResult:
    proofs = catalog.ordered_health_contracts
    ended_at = utc_now()
    terminal = (
        ScanTerminal.INTERRUPTED
        if completeness is ScanCompleteness.INTERRUPTED
        else ScanTerminal.MISSING
    )
    records = tuple(unobserved_record(proof, terminal, reason_code) for proof in proofs)
    checks = tuple(
        reported_check(proof, record, None, ended_at)
        for proof, record in zip(proofs, records, strict=True)
    )
    duration_ms = max(0, round((time.monotonic() - started_monotonic) * 1000))
    summary = summarize_checks(checks)
    baseline = digest_identity(
        {
            "schema": "daecore.deep-unsealed-subject.v1",
            "catalog_digest": catalog.digest,
            "home": path_identity(home),
            "reason_code": reason_code,
        }
    )
    scan = ScanResult(
        scan_id=f"DS-unsealed-{baseline[:20]}",
        completeness=completeness,
        baseline_digest=baseline,
        seal_digest=None,
        providers=records,
        started_at=started_at,
        ended_at=ended_at,
    )
    completed = completeness is ScanCompleteness.PARTIAL
    return DoctorResult(
        completed=completed,
        verdict=DoctorVerdict.FAILED,
        evidence_persisted=False,
        areas=summary.areas,
        duration_ms=duration_ms,
        scan=scan,
        blocker={
            "reason_code": reason_code,
            "owner": owner,
            "action": action,
        },
    )


def run_doctor(
    *,
    home_dir: Path | str | None = None,
    config_override: Any | None = None,
    progress: CheckTimes | None = None,
    scratch_root: Path | str | None = None,
) -> DoctorResult:
    """Run every available required proof under one pinned observation lease, and log how long each took.

    ``progress`` shows the run as it goes, such as the CLI's
    :class:`~daecore.doctor.progress.CheckProgress`.
    """
    home = resolve_assurance_home(home_dir, config_override)
    if progress is None:
        progress = CheckTimes()
        progress.reading()
    result = _run(home, config_override, progress, scratch_root)
    progress.stop()
    _log_times(home, result, progress.times())
    return result


def _log_times(home: Path, result: DoctorResult, times: DoctorTimes) -> None:
    from daecore import file_probe
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME, append_event

    # The log would create a missing home, which Doctor must not do.
    if not times.spans or not file_probe.path_is_dir(home):
        return
    # Doctor reports a folder it cannot write to as a finding, so a raw note about this entry would only interrupt it.
    with suppress_notes():
        append_event(
            home / DAEMON_EVENTS_FILENAME, 'doctor.finished', 'info',
            completeness=result.scan.completeness.value, duration_ms=result.duration_ms,
            checks_ms={name: round((ended - began) * 1000) for name, (began, ended) in sorted(times.spans.items())},
            phases_ms={name: round(seconds * 1000) for name, seconds in times.phases.items()},
        )


def _run(home: Path, config_override: Any | None, progress: CheckTimes, scratch_root: Path | str | None) -> DoctorResult:
    started_monotonic = time.monotonic()
    started_at = utc_now()
    catalog = build_builtin_catalog()
    runtime_context = load_assurance_runtime_context(config_override)
    config = runtime_context.config
    from daecore.held_lock import acquire_held_lock
    from daecore.lifecycle_gate import lifecycle_state_dir

    with ExitStack() as lifetime:
        scan_lease = acquire_held_lock(lifecycle_state_dir() / "doctor-deep.lock")
        if scan_lease is None:
            return _unsealed_result(
                catalog, home=home, reason_code="doctor_scan_busy", owner="Doctor campaign",
                action="Wait for the active Doctor campaign to finish.",
                completeness=ScanCompleteness.INTERRUPTED, started_at=started_at,
                started_monotonic=started_monotonic,
            )
        lifetime.callback(scan_lease.release)
        authority = None
        master = None
        blocker = None
        reason_code = 'assurance_record_unavailable'
        try:
            authority = lifetime.enter_context(open_assurance_authority(
                home_dir=home, config_override=config, read_only=False))
            master = authority.master
        except AssuranceAuthorityError as exc:
            reason_code = {
                AuthorityState.ABSENT: "authority_absent",
                AuthorityState.LOCKED: "store_locked",
                AuthorityState.UNAVAILABLE: "assurance_record_unavailable",
            }[exc.state]
            blocker = {'reason_code': reason_code, 'owner': 'assurance authority',
                       'action': action_for_reason(reason_code)}
            if exc.state is not AuthorityState.LOCKED:
                try:
                    master = resolve_assurance_master(config=config, home=home)
                except Exception:  # noqa: BLE001 - independent probes do not require a key
                    pass
        key = None if master is None else bytes(master.key)
        checkpoint_engine = None if key is None else CanonicalCheckpointEngine(home, key)
        provider_set = build_assurance_provider_set(
            home=home, config=config, master=master,
            ledger=None if authority is None else authority.ledger,
            catalog=catalog, checkpoint_engine=checkpoint_engine,
            integrity_owner=None if authority is None else authority.integrity,
            workspace_count=runtime_context.workspace_count, scratch_root=scratch_root,
            authority_unavailable=reason_code,
        )
        intents = load_validated_intent_registry(home, catalog.capabilities.values())
        store = None
        if authority is not None:
            monitor = AssuranceMonitor(
                catalog, provider_set.observations, authority.ledger,
                intents=intents, integrity_owner=authority.integrity,
            )
            store = ReceiptStore(
                authority.meta_store, authority.ledger, monitor,
                master_key=key, integrity_owner=authority.integrity,
            )
        identity = SubjectIdentity(
            home, catalog_digest=catalog.digest, master_key=key,
            key_backend=_key_provider_name(master),
            index_base=Path(getattr(config, "index_path", home / "index.db")),
        )
        runner = CampaignRunner(
            catalog, provider_set.campaign, store, identity=identity, intents=intents,
            scratch_capacity=lambda: _scratch_capacity(scratch_root),
            unavailable=provider_set.unavailable, blocker=blocker,
        )
        result = runner.run(progress=progress)
        return replace(result, duration_ms=max(0, round((time.monotonic() - started_monotonic) * 1000)))


__all__ = ["run_doctor"]
