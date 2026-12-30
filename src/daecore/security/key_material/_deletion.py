"""Delete exactly one Daecore home's key material, by a plan frozen before the question is asked."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import daecore.security.key_material._os_keychain as _os_keychain
import daecore.security.key_material._registry as _registry
from daecore.security.key_material._artifacts import home_root
from daecore.security.key_material._records import (
    HomeIdentityError,
    ProviderRecordError,
    load_home_id,
)
from daecore.security.key_material._registry import ProviderId
from daecore.security.key_material._resolution import recorded_provider


@dataclass(frozen=True)
class KeyDeletionTarget:
    """One deletable piece of this home's key material."""

    provider: ProviderId
    locator: Any
    label: str
    primary: bool

    @property
    def external(self) -> bool:
        """Whether deletion depends on the operating-system credential store."""
        return self.provider is ProviderId.OS_KEYCHAIN

    def as_dict(self) -> dict[str, Any]:
        """Return a content-free, journal-safe description of this target."""
        return {
            'provider': self.provider.value,
            'locator': str(self.locator),
            'locator_kind': 'path' if isinstance(self.locator, Path) else 'account',
            'label': self.label,
            'primary': self.primary,
        }


@dataclass(frozen=True)
class KeyDeletionPlan:
    """The frozen, ordered plan for one home's keys. The recorded provider's key goes last, and the first failure stops it.

    A purge follows it only after the encrypted data is gone, so a failure leaves a spare key and never unreadable data.
    """

    home_id: str | None
    targets: tuple[KeyDeletionTarget, ...]
    refusal: str | None = None

    @property
    def refused(self) -> bool:
        return self.refusal is not None

    @property
    def requires_credential_backend(self) -> bool:
        return any(target.external for target in self.targets)

    def as_dict(self) -> dict[str, Any]:
        """Return the exact non-secret plan for durable uninstall recovery."""
        if self.refused:
            raise ValueError('a refusing key-deletion plan cannot be committed')
        return {
            'home_id': self.home_id,
            'targets': [target.as_dict() for target in self.targets],
        }


@dataclass(frozen=True)
class KeyDeletionOutcome:
    """What actually happened to each planned target."""

    outcomes: tuple[tuple[str, str], ...]
    complete: bool

    def as_dict(self) -> dict[str, str]:
        return dict(self.outcomes)


def credential_backend_available() -> bool:
    """Whether the OS credential store responds.

    A purge whose plan names an entry there asks before it deletes any data, because a key it cannot delete would stay behind.
    """
    return _os_keychain.available()


def plan_key_deletion(
    *, home_id: str | None = None, home: Path | None = None,
) -> KeyDeletionPlan:
    """Freeze which keys of exactly this home a purge deletes. An empty home gets an empty plan.

    Every locator comes from this home's identity or folder, so another installation's key is out of reach. Key material
    without a trustworthy record is refused, because nothing proves whose it is.
    """
    root = home_root(home)
    try:
        home_id = home_id if home_id is not None else load_home_id(create=False, home=root)
    except HomeIdentityError as exc:
        return KeyDeletionPlan(None, (), refusal=str(exc))
    try:
        recorded = recorded_provider(root)
    except ProviderRecordError as exc:
        return KeyDeletionPlan(home_id, (), refusal=str(exc))
    targets = _targets(home_id, root, None if recorded is None else recorded[0])
    if recorded is None and targets:
        return KeyDeletionPlan(
            home_id,
            (),
            refusal=(
                'this home has key material but no provider record. Daecore '
                'will not guess which provider owns the encrypted bundle; '
                'restore the matching custody record before purging.'
            ),
        )
    return KeyDeletionPlan(home_id, targets)


def _targets(home_id: str | None, root: Path, primary: ProviderId | None) -> tuple[KeyDeletionTarget, ...]:
    """Everything the providers hold for this home, the recorded provider's key last."""
    found = [
        KeyDeletionTarget(provider=provider, locator=locator, label=_label(provider, locator), primary=provider is primary)
        for provider in _registry.known_providers()
        if (module := _registry.adapter(provider)) is not None
        for locator in module.deletion_targets(home_id=home_id, home=root)
    ]
    return tuple(sorted(found, key=lambda target: (target.primary, target.label)))


def _label(provider: ProviderId, locator: Any) -> str:
    return f'{provider.value}:{locator.name if isinstance(locator, Path) else locator}'


def revalidate_key_deletion_plan(
    plan: KeyDeletionPlan, *, home: Path | None = None,
) -> str | None:
    """Return a refusal when today's exact targets differ from approval."""
    current = plan_key_deletion(home_id=plan.home_id, home=home)
    if current.refused:
        return current.refusal
    if current != plan:
        return 'key material changed after the purge plan was approved'
    if plan.requires_credential_backend and not credential_backend_available():
        return 'the operating-system credential store is not responding'
    return None


def execute_key_deletion(plan: KeyDeletionPlan) -> KeyDeletionOutcome:
    """Delete exactly the frozen plan, up to the first failure. It never raises: a purge must finish and report honestly."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.KEY_MATERIAL, Effect.DESTROY)
    if plan.refused:
        return KeyDeletionOutcome((), complete=False)
    outcomes: list[tuple[str, str]] = []
    stopped = False
    for target in plan.targets:
        result = 'skipped' if stopped else _delete(target)
        stopped = stopped or result == 'failed'
        outcomes.append((target.label, result))
    return KeyDeletionOutcome(tuple(outcomes), complete=all(result in {'removed', 'absent'} for _, result in outcomes))


def _delete(target: KeyDeletionTarget) -> str:
    module = _registry.adapter(target.provider)
    return 'failed' if module is None else module.delete(target.locator)
