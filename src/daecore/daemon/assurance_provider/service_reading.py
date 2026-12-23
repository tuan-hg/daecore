"""One bounded reading of the running service, shared by the checks that judge it."""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.daemon.assurance_provider.settings_file import settings_port

# A service that is warming models or finishing other work can take seconds to answer even its health route.
_HEALTH_READ_SECONDS = 5.0
# The public tier computes no private diagnostics, so a short read of it tells a busy service from a silent one.
_PUBLIC_HEALTH_SECONDS = 1.0


@dataclass(frozen=True, slots=True)
class ServiceProbe:
    """What one reading of the running service found."""

    listening: bool
    health_valid: bool = False
    pidfile_valid: bool = False
    version_current: bool = True
    # The listener did not prove the secret the pidfile published, so only its public health could be read:
    # its private blocks are unknown, not clean.
    credential_unproven: bool = False
    # The authenticated tier did not answer in time but the public one did, as this service: it is alive and
    # busy, so a restart is not the remedy.
    busy: bool = False
    # The health document of a service that answered as this installation.
    report: Mapping[str, Any] | None = None

    @property
    def readable(self) -> bool:
        """Whether the report's private blocks were read: authenticated, not the public tier alone."""
        return self.report is not None and not self.credential_unproven


@dataclass(frozen=True, slots=True)
class _Endpoint:
    host: str
    port: int
    certificate: str = ''


def _published(home: Path):
    """The service's own record, or None without one that can be read."""
    from daecore.daemon.pidfile import read_pidfile

    try:
        return read_pidfile(home / 'daemon.pid')
    except (KeyError, OSError, TypeError, ValueError):
        return None


def _current(record) -> bool:
    return bool(record is not None and record.complete_current_identity and record.state != 'shutdown-incomplete')


def _names_this_device(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host.casefold() == 'localhost'


def _endpoint(home: Path, record) -> _Endpoint:
    """Where the record says the service listens on this device, or else the configured port."""
    if _current(record):
        try:
            host = str(record.fields['host']).strip().strip('[]')
            if _names_this_device(host):
                return _Endpoint(host, int(record.fields['port']), record.fields.get('tls_certificate', ''))
        except (KeyError, TypeError, ValueError):
            pass
    try:
        chosen = os.environ.get("DAECORE_DAEMON_PORT", "").strip()
        return _Endpoint('127.0.0.1', int(chosen) if chosen else settings_port(home))
    except (OSError, ValueError):
        return _Endpoint('127.0.0.1', 7424)


def _listening(endpoint: _Endpoint) -> bool:
    try:
        with socket.create_connection((endpoint.host, endpoint.port), timeout=0.2):
            return True
    except OSError:
        return False


def _credential(endpoint: _Endpoint, record) -> tuple[dict[str, str] | None, bool]:
    """Headers for the private health tier and whether the listener failed to prove itself; None when it did
    not answer the challenge, which is the same question as no answer to the health read."""
    from daecore.relay_support.identity import credential_header_detail
    from daecore.relay_support.protocol import TICKET_TIMED_OUT, TICKET_UNREACHABLE

    token = record.fields.get("attach_token") if record is not None else None
    if not isinstance(token, str) or not token:
        return {}, False
    headers, reason = credential_header_detail(
        endpoint.host, endpoint.port, token, timeout=_HEALTH_READ_SECONDS, certificate=endpoint.certificate)
    if headers is None and reason in (TICKET_TIMED_OUT, TICKET_UNREACHABLE):
        return None, False
    return headers or {}, headers is None


def _read_health(endpoint: _Endpoint, headers: Mapping[str, str], *, timeout: float) -> tuple[object, bool]:
    """One health document as ``(payload, timed_out)``: the payload is None when the read fails, and
    ``timed_out`` separates a listener that did not answer in time from one that answered badly."""
    from urllib.error import URLError
    from urllib.request import Request

    from daecore.relay_support.identity import urlopen
    from daecore.relay_support.protocol import HEALTH_ROUTE, http_url

    request = Request(http_url(endpoint.host, endpoint.port, HEALTH_ROUTE), headers=dict(headers))
    try:
        with urlopen(request, timeout=timeout, certificate=endpoint.certificate) as response:
            return json.loads(response.read(65_536).decode("utf-8")), False
    except TimeoutError:
        return None, True
    except URLError as exc:
        return None, isinstance(exc.reason, TimeoutError)
    except (OSError, UnicodeError, ValueError):
        return None, False


def _is_service(payload: object, record) -> bool:
    """Whether a health document is this installation's service: Daecore's, from the process the record names."""
    from daecore.relay_support.identity import health_identifies_daecore

    return (isinstance(payload, dict) and health_identifies_daecore(payload)
            and record is not None and payload.get('pid') == record.pid)


def _unanswered(endpoint: _Endpoint, record) -> ServiceProbe:
    """A listener whose authenticated tier did not answer in time: busy, or not answering at all."""
    payload, _timed_out = _read_health(endpoint, {}, timeout=_PUBLIC_HEALTH_SECONDS)
    return ServiceProbe(listening=True, busy=_is_service(payload, record))


def _answered(home: Path, record, payload: object, *, unproven: bool) -> ServiceProbe:
    from daecore import __version__
    from daecore.daemon.pidfile import read_pidfile
    from daecore.relay_support.identity import health_identifies_daecore

    # Read again after the answer. Only a current record vouches: a promotion may replace an older service
    # from its transitional record, but that record is not a healthy service's.
    vouched = _current(read_pidfile(home / 'daemon.pid'))
    valid = (_is_service(payload, record) if vouched and record is not None
             else health_identifies_daecore(payload if isinstance(payload, dict) else None))
    return ServiceProbe(
        listening=True,
        health_valid=valid,
        pidfile_valid=vouched,
        version_current=not valid or str(payload.get("version")) == str(__version__),
        credential_unproven=unproven,
        report=payload if valid else None,
    )


def probe_local_service(home: Path) -> ServiceProbe:
    """Read the running service through its authenticated health, or its public health when it proves nothing."""
    record = _published(home)
    endpoint = _endpoint(home, record)
    if not _listening(endpoint):
        return ServiceProbe(listening=False)
    headers, unproven = _credential(endpoint, record)
    if headers is None:
        return _unanswered(endpoint, record)
    payload, timed_out = _read_health(endpoint, headers, timeout=_HEALTH_READ_SECONDS)
    if payload is None:
        return _unanswered(endpoint, record) if timed_out else ServiceProbe(listening=True)
    return _answered(home, record, payload, unproven=unproven)


class ServiceReading:
    """A reading that finished moments ago is reused by the checks that run back to back.

    The window starts when the reading finishes: a busy service can take several seconds to answer, and a
    window from its start would have each check wait out its own read.
    """

    # Longer than the monitor's wait between passes, so the checks a slow reading pushed into the next pass
    # still share it.
    REUSE_SECONDS = 10.0

    def __init__(self, home: Path, *, probe: Callable[[], ServiceProbe] | None = None, clock=time.monotonic) -> None:
        self._probe = probe or (lambda: probe_local_service(Path(home)))
        self._clock = clock
        self._lock = threading.Lock()
        self._taken: tuple[float, ServiceProbe | Exception] | None = None

    def __call__(self) -> ServiceProbe:
        with self._lock:
            if self._taken is None or self._clock() - self._taken[0] >= self.REUSE_SECONDS:
                outcome: ServiceProbe | Exception
                try:
                    outcome = self._probe()
                except Exception as exc:  # noqa: BLE001 - each check reading the service judges the failure
                    outcome = exc
                self._taken = (self._clock(), outcome)
            outcome = self._taken[1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


__all__ = ["ServiceProbe", "ServiceReading", "probe_local_service"]
