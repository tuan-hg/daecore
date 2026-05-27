"""Structured doctor signal payloads for operator diagnostics.

DoctorFinding replaces the legacy (name, status, message) tuple return
form. The optional ``payload`` field carries structured data for
reconciliation consumers: page-checksum mismatches name the affected
project, migration-verify-fail names the failed project and timestamp,
and keychain-unreachable names the backend tier observed. Structured
payloads keep downstream automation from regex-parsing English messages.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DoctorStatus = Literal['OK', 'WARN', 'FAIL', 'SKIP', 'INFO']


@dataclass(frozen=True, slots=True)
class DoctorFinding:
    name: str
    status: DoctorStatus
    message: str
    payload: object | None = None  # Reconciler-consumed structured data


@dataclass(frozen=True, slots=True)
class EncStoreFailure:
    """Structured payload for F-encstore-* checks."""
    failure_mode: str  # e.g. 'page_checksum_mismatch', 'project_key_decrypt_fail'
    project_id: str | None = None
    detail: str | None = None
    affected_projects: tuple[str, ...] = ()  # When > 1 project affected


__all__ = [
    'DoctorFinding',
    'DoctorStatus',
    'EncStoreFailure',
]
