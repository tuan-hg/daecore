"""Find the master key a Daecore home already has. Nothing here ever creates one."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import daecore.security.key_material._dpapi as _dpapi
import daecore.security.key_material._machine as _machine
import daecore.security.key_material._registry as _registry
from daecore.security.key_material._artifacts import (
    encrypted_artifacts_present_for_config,
    home_root,
)
from daecore.security.key_material._errors import KeyMaterialUnavailableError
from daecore.security.key_material._proof import proves_ciphertext
from daecore.security.key_material._records import (
    HomeIdentityError,
    ProviderRecordError,
    load_home_id,
    provider_record_path,
    read_provider_record,
)
from daecore.security.key_material._registry import ProviderId

MASTER_KEY_BYTES = 32
"""SQLCipher accepts a 256-bit key directly, so the master is 32 bytes."""

_NOTHING_YET = (
    'this Daecore home has no key material yet, and resolution never '
    'creates it. Run `daecore setup` to provision the installation.'
)
_NO_RECORD = (
    'this Daecore home holds encrypted state but has no valid provider '
    'record. Daecore refuses to guess which provider owns it or mint a '
    'new key over the existing store. Restore the matching home identity, '
    'provider record, and key material together, then run `daecore doctor`.'
)


@dataclass(frozen=True)
class MasterKey:
    """A resolved installation master and the provider that held it."""

    key: bytes
    provider: ProviderId

    @property
    def strong(self) -> bool:
        """Whether a real provider holds this key. The development key is recomputed from the host, so it never counts."""
        return self.provider is not ProviderId.MACHINE_DERIVED


@dataclass(frozen=True)
class ProviderStatus:
    """What holds this home's key. It carries no key bytes and no user content, so diagnostics may print it."""

    provider: ProviderId | None
    recorded: bool
    available: bool
    home_id: str | None
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            'provider': None if self.provider is None else self.provider.value,
            'recorded': self.recorded,
            'available': self.available,
            'home_id': self.home_id,
            'detail': self.detail,
        }


def usable(key) -> bytes | None:
    """The bytes a provider returned, when they can be a master at all."""
    return None if key is None or len(key) != MASTER_KEY_BYTES else bytes(key)


def recorded_provider(home: Path) -> tuple[ProviderId, str] | None:
    """The provider recorded for this home, or None when none is recorded."""
    record = read_provider_record(home)
    if record is None:
        return None
    live_home_id = load_home_id(create=False, home=home)
    if live_home_id is None or live_home_id != record['home_id']:
        raise ProviderRecordError(
            f'The Daecore key-provider record at {provider_record_path(home)} '
            'does not belong to this home. Restore the matching home identity '
            'and provider record together.'
        )
    try:
        provider = ProviderId(record['provider'])
    except ValueError as exc:
        raise ProviderRecordError(
            f'The Daecore key-provider record at {provider_record_path(home)} '
            f'names an unknown provider {record["provider"]!r}.'
        ) from exc
    return provider, record['home_id']


def development_key_enabled() -> bool:
    """Whether this admitted test run explicitly permits the development key."""
    return _machine.override_enabled()


def development_master() -> MasterKey:
    return MasterKey(_machine.derive(), ProviderId.MACHINE_DERIVED)


def resolve_master(*, config=None, home: Path | None = None, deadline: float | None = None) -> MasterKey:
    """The master this home already has. Nothing is created.

    The deadline bounds only the check against encrypted files, never a provider's own calls.
    """
    root = home_root(home)
    recorded = recorded_provider(root)
    if recorded is not None:
        key = _key_of(*recorded, root)
        if not proves_ciphertext(root, key, config, deadline=deadline):
            raise KeyMaterialUnavailableError(
                f'the {recorded[0].value} provider returned key material that '
                'does not open this home\'s encrypted state. Daecore will not '
                'publish the content plane with unproved material.'
            )
        return MasterKey(key, recorded[0])
    existing = encrypted_artifacts_present_for_config(config, home=root)
    # The development key is recomputed, so no record names it. It must still open what the home already holds.
    if development_key_enabled():
        master = development_master()
        if not existing or proves_ciphertext(root, master.key, config, deadline=deadline):
            return master
    raise KeyMaterialUnavailableError(_NO_RECORD if existing else _NOTHING_YET)


def _key_of(provider: ProviderId, home_id: str, root: Path) -> bytes:
    """What the recorded provider holds for this home. No other provider is ever asked."""
    module = _registry.adapter(provider)
    if module is None:
        raise KeyMaterialUnavailableError(
            f'this home records the {provider.value} key provider, which '
            'holds nothing durable. Restore the Daecore home from a '
            'backup, then run `daecore doctor`.'
        )
    key = usable(module.get(home_id=home_id, home=root))
    if key is None:
        raise KeyMaterialUnavailableError(
            f'the {provider.value} key provider owns this Daecore home '
            'but returned no usable key. Daecore will not consult another '
            'provider, because a different provider cannot hold this '
            "home's key. Check that provider, then run `daecore doctor`."
        )
    return key


def provider_status(*, home: Path | None = None) -> ProviderStatus:
    """Describe this home's key custody without exposing any key material."""
    root = home_root(home)
    try:
        home_id = load_home_id(create=False, home=root)
    except HomeIdentityError as exc:
        return ProviderStatus(None, False, False, None, str(exc))
    try:
        recorded = recorded_provider(root)
    except ProviderRecordError as exc:
        return ProviderStatus(None, False, False, home_id, str(exc))
    if recorded is None:
        return ProviderStatus(
            None,
            False,
            False,
            home_id,
            'no key provider is recorded for this home',
        )
    provider, record_home_id = recorded
    module = _registry.adapter(provider)
    available = bool(
        module is not None
        and module.available()
        and module.get(home_id=record_home_id, home=root) is not None
    )
    return ProviderStatus(
        provider,
        True,
        available,
        home_id,
        _registry.description(provider) if available else (
            f'the recorded {provider.value} provider is not delivering a key'
        ),
    )


def recovery_master_candidates(
    *, home_id: str, sealed_files: tuple[Path, ...],
) -> tuple[MasterKey, ...]:
    """Keys that could open a checkpoint of this installation. The caller must prove each one against it first."""
    offered: list[tuple[ProviderId, Any]] = []
    if _registry.adapter(ProviderId.WINDOWS_DPAPI).available():
        offered += [(ProviderId.WINDOWS_DPAPI, _dpapi.read_sealed_file(path))
                    for path in sealed_files if path.name == _dpapi.SEALED_FILENAME]
    offered.append((ProviderId.OS_KEYCHAIN, _registry.adapter(ProviderId.OS_KEYCHAIN).get(home_id=home_id, home=None)))
    unique: dict[bytes, MasterKey] = {}
    for provider, returned in offered:
        key = usable(returned)
        if key is not None:
            unique.setdefault(key, MasterKey(key, provider))
    return tuple(unique.values())
