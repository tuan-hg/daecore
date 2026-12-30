"""Create a Daecore home's first master key, and only for a home that holds nothing encrypted yet."""
from __future__ import annotations

import time
from pathlib import Path

import daecore.security.key_material._records as _records
import daecore.security.key_material._registry as _registry
from daecore.security.key_material._artifacts import (
    encrypted_artifacts_present_for_config,
    home_root,
)
from daecore.security.key_material._errors import KeyMaterialUnavailableError
from daecore.security.key_material._proof import proves_ciphertext
from daecore.security.key_material._registry import ProviderId, provisioning_order
from daecore.security.key_material._resolution import (
    MasterKey,
    development_key_enabled,
    development_master,
    resolve_master,
    usable,
)

_LOCK_FILENAME = 'bootstrap.lock'
_LOCK_TIMEOUT_SEC = 10.0


def bootstrap_master(*, config=None, home: Path | None = None) -> MasterKey:
    """This home's master, created only when the home is genuinely new.

    ``config`` names the index, which may live outside the home: a home whose only encrypted file is its index is not new.
    Only creating a key claims ``KEY_MATERIAL``/``MUTATE`` authority.
    """
    root = home_root(home)
    if _has_its_key(root, config):
        return resolve_master(config=config, home=root)

    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['key-material-provision'],
        authority=Authority.KEY_MATERIAL,
        effect=Effect.MUTATE,
    ), _provisioning_lock(root):
        master = _first_master(root, config)
    if master is not None:
        return master
    if development_key_enabled():
        # Deliberately unrecorded: a recomputed key is never persisted key
        # material, so it must never bind a home to a provider.
        return development_master()
    raise KeyMaterialUnavailableError(
        'at-rest encryption is mandatory but no supported key provider is '
        'usable on this host, so Daecore refuses to provision. Install or '
        'repair a supported OS credential store.'
    )


def _has_its_key(root: Path, config) -> bool:
    """Whether this home may only resolve: it records a provider, or holds encrypted files that nothing accounts for.

    A first start that was cut short can leave a key without its record. Only bootstrap repairs that, under the lock.
    """
    if _records.read_provider_record(root) is not None:
        return True
    home_id = _records.load_home_id(create=False, home=root)
    if home_id is not None and _provider_keys(root, home_id, config):
        return False
    return encrypted_artifacts_present_for_config(config, home=root)


def _provisioning_lock(root: Path):
    """Acquire the shared cross-process lock for one home's first key."""
    from daecore.held_lock import acquire_held_lock

    path = _records.keystore_dir(root) / _LOCK_FILENAME
    deadline = time.monotonic() + _LOCK_TIMEOUT_SEC
    while True:
        try:
            held = acquire_held_lock(path)
        except OSError as exc:
            raise KeyMaterialUnavailableError(
                f'cannot acquire the key-provisioning lock at {path}: {exc}'
            ) from exc
        if held is not None:
            return held
        if time.monotonic() >= deadline:
            raise KeyMaterialUnavailableError(
                'another process is still provisioning this Daecore home; '
                'retry after that operation finishes'
            )
        time.sleep(0.025)


def _first_master(root: Path, config) -> MasterKey | None:
    """Under the lock: the key another process just made, an interrupted run's, or a new one. None: no provider works."""
    if _records.read_provider_record(root) is not None:
        return resolve_master(config=config, home=root)
    recovered = _finish_interrupted(root, config)
    if recovered is not None:
        return recovered
    if encrypted_artifacts_present_for_config(config, home=root):
        return resolve_master(config=config, home=root)
    home_id = _records.load_home_id(create=True, home=root)
    for provider in provisioning_order():
        module = _registry.adapter(provider)
        if module is None or not module.available():
            continue
        key = _durable_key(module, home_id, root)
        if key is not None:
            return _record_owner(provider, key, home_id, root, config)
    return None


def _durable_key(module, home_id: str, root: Path) -> bytes | None:
    """The provider's key for this home, created when it has none, as read back from where it is kept."""
    key = module.get(home_id=home_id, home=root)
    if key is None:
        key = module.create(home_id=home_id, home=root)
    if usable(key) is None:
        return None
    return usable(module.get(home_id=home_id, home=root))


def _record_owner(provider: ProviderId, key: bytes, home_id: str, root: Path, config) -> MasterKey:
    """Record the provider that owns this home. When another process recorded its own first, that one counts."""
    if not _records.write_provider_record(provider.value, home_id, home=root):
        return resolve_master(config=config, home=root)
    confirmed = _registry.adapter(provider).get(home_id=home_id, home=root)
    if confirmed is None or bytes(confirmed) != key:
        raise KeyMaterialUnavailableError(
            f'the {provider.value} provider changed while its ownership record '
            'was being published; refusing to return process-local key material'
        )
    return MasterKey(key, provider)


def _provider_keys(root: Path, home_id: str, config) -> list[tuple[ProviderId, bytes]]:
    """Durable material from an interrupted run of the current bootstrap."""
    held: list[tuple[ProviderId, bytes]] = []
    for provider in provisioning_order():
        module = _registry.adapter(provider)
        key = None if module is None else usable(module.get(home_id=home_id, home=root))
        if key is not None and proves_ciphertext(root, key, config):
            held.append((provider, key))
    return held


def _finish_interrupted(root: Path, config) -> MasterKey | None:
    """Finish only the current mechanism's material-before-record crash state."""
    home_id = _records.load_home_id(create=False, home=root)
    held = [] if home_id is None else _provider_keys(root, home_id, config)
    if not held:
        return None
    if len({key for _provider, key in held}) != 1:
        raise KeyMaterialUnavailableError(
            'multiple key providers hold different material for this home; '
            'Daecore refuses to guess which one owns the encrypted state'
        )
    provider, key = held[0]
    return _record_owner(provider, key, home_id, root, config)
