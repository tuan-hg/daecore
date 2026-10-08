"""Feature-owned providers for daemon and transport continuity."""
from __future__ import annotations

import ipaddress
import json
import os
import socket
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from daecore.assurance.contracts import HealthContract
from daecore.assurance.events import validate_opaque_ref
from daecore.assurance.providers import (
    ObservationVerdict,
    ProviderResult,
    digest_evidence,
)
from daecore.observability.rotate import read_rotated_lines
from daecore.time_utils import parse_time, utc_now

_EVENT_LOG = "mcp_events.jsonl"
_EVENT_TAIL_LIMIT = 4_096
# A daemon that is warming models or finishing other work can take seconds to
# answer even its health route, so the authenticated read waits this long
# before the probe judges the service.
_HEALTH_READ_SECONDS = 5.0
# The public tier computes no private diagnostics, so a short read of it tells
# a busy daemon from one that does not answer at all.
_PUBLIC_HEALTH_SECONDS = 1.0
_KINDS = frozenset({
    "mcp_continuity.detached",
    "mcp_continuity.outage",
    "mcp_continuity.planned",
    "mcp_continuity.recovered",
})
_BASE_FIELDS = frozenset({"timestamp", "kind", "level", "correlation_id"})


@dataclass(frozen=True, slots=True)
class ServiceProbe:
    listening: bool
    health_valid: bool = False
    pidfile_valid: bool = False
    version_current: bool = True
    live_update_faults: int = 0
    # Content-free counts from the authenticated health tier: refused MCP
    # requests that carried no credential (a host relay predating transport
    # authentication) and governed paths whose posture exposes the secret.
    legacy_relay_refusals: int = 0
    posture_exposed: int = 0
    posture_unverified: int = 0
    # The pidfile published a secret but the listener did not prove it, so
    # only the public health tier could be read: the authenticated blocks
    # above are unknown, not clean.
    credential_unproven: bool = False
    # The authenticated tier did not answer in time, but the public tier
    # answered with this daemon's identity: the service is alive and busy,
    # so a restart is not the remedy.
    busy: bool = False


@dataclass(frozen=True, slots=True)
class BackgroundStateInspection:
    scheduler_tasks: int = 0
    paused_scopes: int = 0
    state_faults: int = 0
    failed_tasks: int = 0


def _task_state(home: Path) -> BackgroundStateInspection:
    from daecore.daemon.scheduler import read_status

    scheduler = read_status(home / 'scheduler_state.json')
    return BackgroundStateInspection(
        scheduler_tasks=scheduler['tasks'] or 0,
        state_faults=int(scheduler['error'] is not None),
        failed_tasks=len(scheduler['failed_tasks']),
    )


def inspect_background_state(home: Path | str) -> BackgroundStateInspection:
    """Validate durable watcher and scheduler state without repairing either."""
    root = Path(home)
    faults = 0
    paused = 0

    watcher_path = root / "watcher-state.json"
    if watcher_path.exists():
        try:
            from daecore.server.watcher_state import SCHEMA_VERSION

            payload = json.loads(watcher_path.read_text(encoding="utf-8"))
            pauses = payload.get("corpus_pauses")
            if payload.get("schema_version") != SCHEMA_VERSION or not isinstance(
                pauses, dict
            ):
                raise ValueError("watcher state schema is invalid")
            if any(not isinstance(value, dict) for value in pauses.values()):
                raise ValueError("watcher pause is invalid")
            paused = len(pauses)
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            faults += 1

    state = _task_state(root)
    return replace(state, paused_scopes=paused, state_faults=state.state_faults + faults)


def _live_update_faults(payload: object) -> int:
    if not isinstance(payload, dict):
        return 1
    faults = 0
    for key in ("corpus", "native_memory"):
        section = payload.get(key)
        if not isinstance(section, dict):
            faults += 1
            continue
        requested = section.get("requested_watch_count")
        watched = section.get("watch_count")
        if not isinstance(requested, int) or not isinstance(watched, int):
            faults += 1
            continue
        if watched < requested:
            faults += 1
        if section.get("state") in {"paused", "policy_error"}:
            faults += 1
        blocked = section.get("blocked_scopes", 0)
        depth = section.get("queue_depth", 0)
        inflight = section.get("inflight", 0)
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (blocked, depth, inflight)
        ):
            faults += 1
            continue
        if blocked > 0:
            faults += 1
        pending = depth + inflight
        if pending and section.get("worker_running") is not True:
            faults += 1
    configuration = payload.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("valid") is not True:
        faults += 1
    return faults


def _legacy_relay_refusals(transport: object) -> int:
    """Unauthenticated MCP refusals from the health ``transport`` block."""
    if not isinstance(transport, Mapping):
        return 0
    count = transport.get("mcp_unauthenticated")
    return count if isinstance(count, int) and not isinstance(count, bool) and count > 0 else 0


def _posture_items_in(posture: object, state: str) -> int:
    """Governed paths the health ``posture`` block reports in ``state``."""
    if not isinstance(posture, Mapping):
        return 0
    items = posture.get("items")
    if not isinstance(items, list):
        return 0
    return sum(
        1 for item in items
        if isinstance(item, Mapping) and item.get("state") == state
    )


def _read_health(
    host: str,
    port: int,
    headers: Mapping[str, str],
    *,
    timeout: float,
) -> tuple[object, bool]:
    """Read one health document as ``(payload, timed_out)``.

    The payload is ``None`` when the read fails; ``timed_out`` separates a
    listener that did not answer in time from one that answered badly.
    """
    from http.client import HTTPConnection

    from daecore.relay_support.protocol import HEALTH_ROUTE

    connection = HTTPConnection(host, port, timeout=timeout)
    try:
        connection.request("GET", HEALTH_ROUTE, headers=dict(headers))
        response = connection.getresponse()
        return json.loads(response.read(65_536).decode("utf-8")), False
    except TimeoutError:
        return None, True
    except (OSError, UnicodeError, ValueError):
        return None, False
    finally:
        connection.close()


def _unanswered_probe(host: str, port: int, record) -> ServiceProbe:
    """Classify a listener whose authenticated tier did not answer in time."""
    from daecore.relay_support.identity import health_identifies_daecore

    payload, _timed_out = _read_health(host, port, {}, timeout=_PUBLIC_HEALTH_SECONDS)
    busy = (
        isinstance(payload, dict)
        and health_identifies_daecore(payload)
        and record is not None
        and payload.get('pid') == record.pid
    )
    return ServiceProbe(listening=True, busy=busy)


class BackgroundServicesProvider:
    """Bounded localhost/pidfile service check for ordinary Doctor."""

    provider_id = "background.services.provider"
    provider_version = "2"

    def __init__(
        self,
        home: Path,
        *,
        probe: Callable[[], ServiceProbe] | None = None,
        state_inspector: Callable[[], BackgroundStateInspection] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._probe = probe or self._probe_local_service
        self._state_inspector = state_inspector or (
            lambda: inspect_background_state(self._home)
        )
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        return self._observe(health, lambda: _task_state(self._home))

    def observe_deep(self, health: HealthContract, _plan: Any) -> ProviderResult:
        return self._observe(health, self._state_inspector)

    def _observe(self, health: HealthContract, inspect: Callable[[], BackgroundStateInspection]) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("background provider received the wrong health contract")
        try:
            probe = self._probe()
        except Exception:  # noqa: BLE001 - service transport is health evidence
            return self._result(
                ObservationVerdict.WARN,
                "service_probe_failed",
                {"listeners": 0, "responsive_services": 0},
            )
        try:
            state = inspect()
        except Exception:  # noqa: BLE001 untriaged
            return self._result(
                ObservationVerdict.FAIL,
                "background_state_unavailable",
                {"state_faults": 1},
            )
        base = self._result_for(probe)
        counts = dict(base.counts)
        counts.update(
            {
                "paused_scopes": state.paused_scopes,
                "scheduler_tasks": state.scheduler_tasks,
                "state_faults": state.state_faults,
                "failed_tasks": state.failed_tasks,
            }
        )
        if state.state_faults:
            return self._result(
                ObservationVerdict.FAIL,
                "background_state_invalid",
                counts,
            )
        if base.verdict is ObservationVerdict.FAIL:
            return self._result(base.verdict, base.reason_code, counts)
        if state.failed_tasks:
            return self._result(ObservationVerdict.WARN, 'background_tasks_failed', counts)
        if state.paused_scopes or probe.live_update_faults:
            return self._result(
                ObservationVerdict.WARN,
                "background_work_degraded",
                counts,
            )
        return self._result(base.verdict, base.reason_code, counts)

    def _result_for(self, probe: ServiceProbe) -> ProviderResult:
        counts = {
            "legacy_relay_refusals": probe.legacy_relay_refusals,
            "live_update_faults": probe.live_update_faults,
            "listeners": int(probe.listening),
            "posture_exposed": probe.posture_exposed,
            "posture_unverified": probe.posture_unverified,
            "responsive_services": int(probe.health_valid),
        }
        if not probe.listening:
            return self._result(ObservationVerdict.PASS, "service_on_demand", counts)
        if not probe.health_valid:
            reason = "service_busy" if probe.busy else "service_unresponsive"
            return self._result(ObservationVerdict.WARN, reason, counts)
        if not probe.version_current:
            return self._result(ObservationVerdict.FAIL, "service_runtime_stale", counts)
        if not probe.pidfile_valid:
            return self._result(ObservationVerdict.WARN, "service_identity_missing", counts)
        if probe.credential_unproven:
            return self._result(
                ObservationVerdict.WARN, "transport_credential_unproven", counts,
            )
        if probe.posture_exposed:
            return self._result(ObservationVerdict.WARN, "home_posture_exposed", counts)
        if probe.posture_unverified:
            return self._result(ObservationVerdict.WARN, "home_posture_unverified", counts)
        if probe.legacy_relay_refusals:
            return self._result(
                ObservationVerdict.WARN, "transport_legacy_relay_refused", counts,
            )
        if probe.live_update_faults:
            return self._result(ObservationVerdict.WARN, "background_work_degraded", counts)
        return self._result(ObservationVerdict.PASS, "service_continuity_verified", counts)

    def _probe_local_service(self) -> ServiceProbe:
        from daecore import __version__
        from daecore.relay_support.identity import (
            credential_header_detail,
            health_identifies_daecore,
        )
        from daecore.relay_support.protocol import TICKET_UNREACHABLE

        host = '127.0.0.1'
        record = None
        try:
            port = int(os.environ.get("DAECORE_DAEMON_PORT", "7424"))
        except ValueError:
            port = 7424
        try:
            from daecore.daemon.pidfile import read_pidfile

            record = read_pidfile(self._home / 'daemon.pid')
            if (
                record is not None
                and record.complete_current_identity
                and record.state != 'shutdown-incomplete'
            ):
                candidate = str(record.fields['host']).strip().strip('[]')
                try:
                    local = ipaddress.ip_address(candidate).is_loopback
                except ValueError:
                    local = candidate.casefold() == 'localhost'
                if local:
                    host = candidate
                    port = int(record.fields['port'])
        except (KeyError, OSError, TypeError, ValueError):
            pass
        try:
            with socket.create_connection((host, port), timeout=0.2):
                pass
        except OSError:
            return ServiceProbe(listening=False)

        # The pidfile's attach secret unlocks the authenticated health tier,
        # where the transport refusal tallies and the posture report live. A
        # listener that fails the challenge is probed on its public tier only
        # and the probe says so, because the blocks it could not read are
        # unknown rather than clean.
        token = record.fields.get("attach_token") if record is not None else None
        headers: dict[str, str] = {}
        credential_unproven = False
        if isinstance(token, str) and token:
            minted, reason = credential_header_detail(
                host, port, token, timeout=_HEALTH_READ_SECONDS,
            )
            if minted is not None:
                headers = minted
            elif reason == TICKET_UNREACHABLE:
                # No answer to the challenge is the same question as no answer
                # to the health read: busy or not answering at all.
                return _unanswered_probe(host, port, record)
            else:
                credential_unproven = True
        payload, timed_out = _read_health(host, port, headers, timeout=_HEALTH_READ_SECONDS)
        if payload is None:
            if timed_out:
                return _unanswered_probe(host, port, record)
            return ServiceProbe(listening=True)
        health_valid = health_identifies_daecore(
            payload if isinstance(payload, dict) else None
        )
        pidfile_valid = self._valid_pidfile(self._home / "daemon.pid")
        if health_valid and pidfile_valid and record is not None:
            health_valid = payload.get('pid') == record.pid
        return ServiceProbe(
            listening=True,
            health_valid=health_valid,
            pidfile_valid=pidfile_valid,
            version_current=(
                not health_valid or str(payload.get("version")) == str(__version__)
            ),
            live_update_faults=(
                _live_update_faults(payload.get("live_updates"))
                if health_valid
                else 0
            ),
            legacy_relay_refusals=(
                _legacy_relay_refusals(payload.get("transport")) if health_valid else 0
            ),
            posture_exposed=(
                _posture_items_in(payload.get("posture"), "exposed") if health_valid else 0
            ),
            posture_unverified=(
                _posture_items_in(payload.get("posture"), "unverified") if health_valid else 0
            ),
            credential_unproven=credential_unproven,
        )

    @staticmethod
    def _valid_pidfile(path: Path) -> bool:
        from daecore.daemon.pidfile import read_pidfile

        record = read_pidfile(path)
        if record is None or record.pid is None or record.pid <= 0:
            return False
        if record.kind != 'current':
            # A promotion-handoff reader may replace a legacy daemon, but a
            # current background-service observation must not call that
            # transitional identity healthy.
            return False
        return (
            record.complete_current_identity
            and record.state != 'shutdown-incomplete'
        )

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: Mapping[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


class ContinuityEvidenceError(ValueError):
    """The persisted continuity stream cannot support a health claim."""


class McpContinuityProvider:
    """Project raw proxy lifecycle facts into content-free shadow evidence."""

    provider_id = "background.mcp-continuity.provider"
    provider_version = "1"

    def __init__(
        self,
        home: Path,
        *,
        event_source: Callable[[], Iterable[Mapping[str, Any]]] | None = None,
        clock=utc_now,
    ) -> None:
        self._home = Path(home)
        self._event_source = event_source or self._read_events
        self._clock = clock

    def observe(self, health: HealthContract) -> ProviderResult:
        if health.provider_id != self.provider_id:
            raise ValueError("continuity provider received the wrong health contract")
        try:
            counts = self._summarize(tuple(self._event_source()))
        except ContinuityEvidenceError:
            return self._result(
                ObservationVerdict.FAIL,
                "continuity_evidence_invalid",
                {"invalid_records": 1},
            )
        except (OSError, TimeoutError, UnicodeError):
            return self._result(
                ObservationVerdict.FAIL,
                "continuity_evidence_unavailable",
                {"unavailable_sources": 1},
            )

        if counts["pending_episodes"]:
            reason = "continuity_shadow_pending"
        elif counts["continuity_events"]:
            reason = "continuity_correlated"
        else:
            reason = "continuity_idle"
        # Pending episodes remain measurement-only until a separately governed
        # false-positive review authorizes an enforcement policy.
        return self._result(ObservationVerdict.PASS, reason, counts)

    def _read_events(self) -> tuple[Mapping[str, Any], ...]:
        rows: list[Mapping[str, Any]] = []
        for _path, _line_number, line in read_rotated_lines(
            self._home / _EVENT_LOG,
            tail=_EVENT_TAIL_LIMIT,
            errors="strict",
        ):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ContinuityEvidenceError("continuity log contains invalid JSON") from exc
            if not isinstance(row, dict):
                raise ContinuityEvidenceError("continuity log row must be an object")
            rows.append(row)
        return tuple(rows)

    @staticmethod
    def _summarize(rows: tuple[Mapping[str, Any], ...]) -> dict[str, int]:
        detached_sessions = 0
        raw_close_events = 0
        planned: dict[str, str] = {}
        outages: set[str] = set()
        recovered: set[str] = set()
        abandoned: set[str] = set()

        for row in rows:
            if not isinstance(row, Mapping):
                raise ContinuityEvidenceError("continuity source row must be a mapping")
            kind = row.get("kind")
            if kind not in _KINDS:
                continue
            if parse_time(row.get("timestamp")) is None or row.get("level") != "info":
                raise ContinuityEvidenceError("continuity source has an invalid event base")

            allowed = set(_BASE_FIELDS)
            if kind in {"mcp_continuity.outage", "mcp_continuity.planned"}:
                allowed.add("reason")
            if kind == "mcp_continuity.planned":
                allowed.add("maintenance_correlation_id")
            if set(row) - allowed:
                raise ContinuityEvidenceError("continuity event contains undeclared evidence")

            correlation = row.get("correlation_id")
            if kind == "mcp_continuity.detached":
                detached_sessions += 1
                if correlation is not None:
                    abandoned.add(_identity(correlation, "continuity correlation"))
                continue

            episode_id = _identity(correlation, "continuity correlation")
            if kind == "mcp_continuity.recovered":
                recovered.add(episode_id)
                continue

            reason = row.get("reason")
            if not isinstance(reason, str) or not reason:
                raise ContinuityEvidenceError("continuity close is missing its reason")
            raw_close_events += 1
            if kind == "mcp_continuity.outage":
                if episode_id in planned:
                    raise ContinuityEvidenceError("continuity episode changed classification")
                outages.add(episode_id)
                continue

            maintenance_id = _identity(
                row.get("maintenance_correlation_id"),
                "maintenance correlation",
            )
            if episode_id in outages:
                raise ContinuityEvidenceError("continuity episode changed classification")
            prior = planned.setdefault(episode_id, maintenance_id)
            if prior != maintenance_id:
                raise ContinuityEvidenceError("planned episode changed maintenance identity")

        episodes = set(planned) | outages
        correlated_recoveries = recovered & episodes
        abandoned_episodes = abandoned & episodes
        pending = episodes - correlated_recoveries - abandoned_episodes
        return {
            "abandoned_episodes": len(abandoned_episodes),
            "continuity_events": sum(
                (detached_sessions, raw_close_events, len(recovered))
            ),
            "detached_sessions": detached_sessions,
            "orphan_recoveries": len(recovered - episodes),
            "outage_episodes": len(outages),
            "pending_episodes": len(pending),
            "planned_episodes": len(planned),
            "raw_close_events": raw_close_events,
            "recovered_episodes": len(correlated_recoveries),
        }

    def _result(
        self,
        verdict: ObservationVerdict,
        reason: str,
        counts: Mapping[str, int],
    ) -> ProviderResult:
        return ProviderResult(
            verdict,
            digest_evidence(self.provider_id, verdict, reason, counts),
            reason_code=reason,
            counts=counts,
            observed_at=self._clock(),
        )


def _identity(value: object, field: str) -> str:
    try:
        return validate_opaque_ref(value, field=field)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ContinuityEvidenceError(f"{field} is invalid") from exc


__all__ = [
    "BackgroundServicesProvider",
    "BackgroundStateInspection",
    "ContinuityEvidenceError",
    "McpContinuityProvider",
    "ServiceProbe",
    "inspect_background_state",
]
