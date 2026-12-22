"""Reviewed connect and disconnect plans, their outcomes and the values that prove a plan is still current."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from daecore.memory.native_providers import provider_for_kind


@dataclass(frozen=True)
class ConnectPlan:
    source_ref: str
    source_id: str
    consent_key: str
    kind: str
    paths: tuple[str, ...]
    segments: tuple[tuple[str, str], ...]
    workspace_id: str | None
    display_attribution: str
    already_current: bool
    mirror_path: str
    consent_revision: str
    fingerprint: str
    file_count: int | None = None
    scan_complete: bool | None = None


@dataclass(frozen=True)
class DisconnectPlan:
    source_ref: str
    source_id: str
    consent_key: str
    kind: str
    paths: tuple[str, ...]
    segments: tuple[tuple[str, str], ...]
    workspace_id: str | None
    display_attribution: str
    already_disconnected: bool
    mirror_path: str
    consent_revision: str
    fingerprint: str
    record_ids: tuple[str, ...] = ()

    @property
    def record_count(self) -> int:
        return len(self.record_ids)


@dataclass
class ConsentOutcome:
    plan: ConnectPlan | DisconnectPlan
    reconciled: bool
    lifecycle: str
    detail: str
    errors: list[str] = field(default_factory=list)
    # False when only the user can clear the errors, so connecting again would meet them again.
    retry_helps: bool = True


def mirror_label(kind: str, paths: tuple[str, ...]) -> str:
    label = provider_for_kind(kind).display_name
    if not paths:
        return f'{label} mirror'
    if len(paths) == 1:
        return f'{label} mirror of {paths[0]}'
    return f'{label} mirror of {len(paths)} workspace directories'


def entry_revision(entry: dict[str, Any] | None) -> str:
    return _digest(entry) if entry else 'missing'


def fingerprint(*parts: Any) -> str:
    return _digest(parts)


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()
