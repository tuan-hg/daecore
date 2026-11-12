"""The one authority over this installation's key material.

Everything about local key custody lives behind this interface: which provider
holds a home's master, whether a caller may create one, how a candidate is
proved against existing ciphertext, how every named domain key is derived, and
how exactly one home's key material is deleted.

Production callers use this module. They do not import a provider adapter, do
not reproduce the provisioning order, and do not decide for themselves whether
a read may mint.

Two rules make the design fail closed:

*One provider per home.* A fresh home tries the platform's providers in order
exactly once, proves the material works, and records the winner in a
content-free, home-bound record before the first encrypted artifact exists.
Every later start consults only that provider. There is no runtime fallback to
a second provider, because a fallback that succeeds hands the installation key
material that does not open its own ciphertext.

*No minting over an existing home.* Creation is reachable only through
:func:`bootstrap_master` under explicit mutation authority, and even there a
home that already has a provider record or encrypted artifacts resolves instead
of minting. Minting over a live store makes it permanently unreadable, which no
later recovery can undo.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.security.key_material._derivation import (
    META_KEY_HKDF_INFO,
    META_KEY_HKDF_SALT,
    derive_checkpoint_key,
    derive_erasure_fingerprint_key,
    derive_erasure_ledger_key,
    derive_index_key,
    derive_memory_key,
    derive_meta_key,
    derive_project_key,
    derive_telemetry_key,
    derive_transfer_key,
)
from daecore.security.key_material._errors import (
    KeyMaterialUnavailableError,
)
from daecore.security.key_material._records import (
    HomeIdentityError,
    ProviderRecordError,
    home_id_path,
    keystore_dir,
    load_home_id,
    provider_record_path,
    read_provider_record,
    write_provider_record,
)
from daecore.security.key_material._registry import (
    ProviderId,
    adapter,
    description,
    known_providers,
    provisioning_order,
)

MASTER_KEY_BYTES = 32
"""SQLCipher accepts a 256-bit key directly, so the master is 32 bytes."""


@dataclass(frozen=True)
class MasterKey:
    """A resolved installation master and the provider that held it."""

    key: bytes
    provider: ProviderId

    @property
    def strong(self) -> bool:
        """True when a real provider holds this key durably.

        The machine-derived development key is recomputed from the host, so it
        is never a strong tier no matter how it was reached.
        """
        return self.provider is not ProviderId.MACHINE_DERIVED


@dataclass(frozen=True)
class ProviderStatus:
    """A content-free description of this home's key custody.

    Carries no key bytes, no ciphertext, and no user content, so it is safe in
    diagnostics, reports, and machine output.
    """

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
    """A frozen, ordered deletion plan for exactly one home's key material.

    Auxiliary material is deleted first and the recorded provider last.
    Execution stops at the first failure. The purge coordinator invokes this
    only after it has proved the encrypted payload absent, so a provider
    failure leaves non-content key residue for a later cleanup retry rather
    than stranding surviving ciphertext.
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


_proof_lock = threading.Lock()
_proved: set[tuple[str, str]] = set()


def _home_root(home: Path | None) -> Path:
    if home is not None:
        return Path(home)
    from daecore.paths import home as system_home

    return system_home()


def encrypted_artifacts_present(home: Path | None = None) -> bool:
    """Whether this home already holds encrypted key or store artifacts.

    Fail-closed on enumeration errors: an unscannable probe root reads as
    "present" rather than empty. This answer gates whether minting a fresh key
    is safe, and an inconclusive probe that reads as "nothing here" risks
    minting over a store the probe merely failed to see. Refusing to mint is
    recoverable once the filesystem issue clears; minting over a live store is
    not.
    """
    root = _home_root(home)
    from daecore.paths import transfer_state_paths

    try:
        if transfer_state_paths(root):
            return True
    except OSError:
        return True
    probes = (
        (root / '.keystore', '*.sealed'),
        (root, '*.enc'),
        (root / 'projects', '*/store.enc'),
        (root, '*.gen-*'),
    )
    for probe_root, pattern in probes:
        try:
            if next(file_probe.path_glob(probe_root, pattern), None) is not None:
                return True
        except OSError:
            return True
    return False


def encrypted_artifacts_present_for_config(
    config, *, home: Path | None = None,
) -> bool:
    """Probe the installation home and the configured index for ciphertext."""
    if encrypted_artifacts_present(home):
        return True
    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return False
    from daecore.storage.index.pointer import pointer_path

    base = Path(index_path)
    try:
        return (
            file_probe.path_exists(base)
            or file_probe.path_exists(pointer_path(base))
            or any(file_probe.path_glob(base.parent, base.name + '.gen-*'))
        )
    except OSError:
        return True


def home_identity(*, create: bool = False, home: Path | None = None) -> str | None:
    """This home's immutable identity, minted only when explicitly allowed."""
    return load_home_id(create=create, home=home)


_INDEX_DOMAIN = '/index'
"""Witness domain for a retrieval-index generation.

A project witness carries its store directory name as the domain, and a path
component can never contain a separator, so this sentinel cannot collide with
one.
"""


_ERASURE_DOMAIN = '/erasure'
_TRANSFER_DOMAIN = '/transfer'


def _ciphertext_witnesses(
    home: Path, config=None,
) -> list[tuple[Path, str]]:
    """Existing artifacts a candidate master can be proved against.

    Cheapest and most canonical first: the meta store, then project stores,
    then retrieval-index generations. The index is included because a home can
    legitimately hold an index and nothing else -- an installation that has
    built its index but never written memory -- and such a home must still be
    able to prove its own key.
    """
    found: list[tuple[Path, str]] = []
    seen: set[str] = set()

    def add(path: Path, domain: str) -> None:
        try:
            if not file_probe.path_is_file(path) or path.stat().st_size <= 0:
                return
            identity = str(path.resolve(strict=False))
        except OSError as exc:
            raise KeyMaterialUnavailableError(
                f'cannot inspect encrypted key witness {path}: {exc}'
            ) from exc
        if identity not in seen:
            seen.add(identity)
            found.append((path, domain))

    add(home / 'meta.enc', 'meta')
    add(home / 'erasure.enc', _ERASURE_DOMAIN)
    try:
        stores = sorted(file_probe.path_glob(home / 'projects', '*/store.enc'))
    except OSError as exc:
        raise KeyMaterialUnavailableError(
            f'cannot enumerate encrypted stores under {home}: {exc}'
        ) from exc
    for store in stores:
        add(store, store.parent.name)
    from daecore.paths import transfer_state_paths

    try:
        for request in transfer_state_paths(home):
            add(request, _TRANSFER_DOMAIN)
    except OSError as exc:
        raise KeyMaterialUnavailableError(f'cannot inspect transfer ciphertext under {home}: {exc}') from exc
    try:
        generations = sorted(file_probe.path_glob(home, '*.gen-*'), reverse=True)
    except OSError as exc:
        raise KeyMaterialUnavailableError(
            f'cannot enumerate encrypted index generations under {home}: {exc}'
        ) from exc
    for generation in generations:
        # The glob also catches a generation's journal sidecars, which sort
        # ahead of the database itself. They are another connection's working
        # state, not something to open.
        if generation.name.endswith(('-wal', '-shm')):
            continue
        add(generation, _INDEX_DOMAIN)

    from daecore.storage.index.pointer import catalog_paths

    # Payload catalogs remain ciphertext witnesses even when recovery has
    # removed a rejected descriptor before rebuilding its generation pointer.
    for catalog in catalog_paths(home / 'index.db'):
        add(catalog, _INDEX_DOMAIN)

    index_path = getattr(config, 'index_path', None)
    if index_path is not None:
        base = Path(index_path)
        try:
            for catalog in catalog_paths(base):
                add(catalog, _INDEX_DOMAIN)
            # Key proof is below serving-topology validation. A missing or
            # damaged generation pointer is exactly what a cold rebuild must
            # be able to repair; making key resolution traverse that pointer
            # wedges the repair before it can start. Inspect the encrypted
            # database files themselves and let the index owner validate the
            # pointer separately.
            add(base, _INDEX_DOMAIN)
            for generation in sorted(
                file_probe.path_glob(base.parent, base.name + '.gen-*'), reverse=True,
            ):
                if generation.name.endswith(('-wal', '-shm')):
                    continue
                add(generation, _INDEX_DOMAIN)
        except OSError as exc:
            raise KeyMaterialUnavailableError(
                f'cannot inspect configured encrypted index {base}: {exc}'
            ) from exc
    return found


def _content_artifacts_present(home: Path, config=None) -> bool:
    """Whether content ciphertext exists, excluding provider material itself."""
    from daecore.paths import transfer_state_paths

    try:
        if transfer_state_paths(home):
            return True
    except OSError:
        return True
    probes = (
        (home, '*.enc'),
        (home / 'projects', '*/store.enc'),
        (home, '*.gen-*'),
    )
    for probe_root, pattern in probes:
        try:
            if next(file_probe.path_glob(probe_root, pattern), None) is not None:
                return True
        except OSError:
            return True
    if config is None:
        return False
    index_path = getattr(config, 'index_path', None)
    if index_path is None:
        return False
    from daecore.storage.index.pointer import pointer_path

    base = Path(index_path)
    try:
        from daecore.storage.index.pointer import catalog_paths

        return (
            file_probe.path_exists(base)
            or file_probe.path_exists(pointer_path(base))
            or any(file_probe.path_glob(base.parent, base.name + '.gen-*'))
            or any(file_probe.path_is_file(path) for path in catalog_paths(base))
        )
    except OSError:
        return True


def _key_for_witness(candidate: bytes, domain: str) -> bytes:
    if domain == 'meta':
        return derive_meta_key(candidate)
    if domain == _ERASURE_DOMAIN:
        return derive_erasure_ledger_key(candidate)
    if domain == _INDEX_DOMAIN:
        return derive_index_key(candidate)
    if domain == _TRANSFER_DOMAIN:
        return derive_transfer_key(candidate)
    return derive_project_key(candidate, domain)


def _proves_ciphertext(home: Path, candidate: bytes, config=None, *, deadline: float | None = None) -> bool:
    """Whether ``candidate`` is consistent with this home's existing ciphertext.

    A provider handing back 32 bytes proves nothing: SQLCipher accepts a
    connection before it reads the first page, so the bytes must open a real
    artifact. Every witness is tried, because the newest one can be a torn
    build that opens for nobody. A runtime without its storage driver can open
    none, which says nothing about the key, so that raises
    :class:`KeyMaterialUnavailableError` naming the damaged runtime instead.

    A home with no witness at all answers True. There is no ciphertext for the
    candidate to contradict, so demanding proof would refuse a perfectly good
    key and leave the installation unable to reach its own storage. Choosing
    between two unprovable candidates falls back to provisioning order, which
    is the only evidence available.

    The verdict is memoised per home and candidate digest, so a process pays
    the page read once rather than on every store open.
    """
    witnesses = _ciphertext_witnesses(home, config)
    if not witnesses:
        # A sealed provider artifact is material, not a proof witness. It is
        # safe by itself. Unknown or uninspectable content ciphertext is not.
        return not _content_artifacts_present(home, config)
    witness_stamp: list[tuple[str, int, int]] = []
    try:
        for path, _domain in witnesses:
            stat_result = path.stat()
            witness_stamp.append(
                (str(path.resolve(strict=False)), stat_result.st_size, stat_result.st_mtime_ns)
            )
    except OSError:
        return False
    fingerprint = (
        str(home),
        hashlib.sha256(
            bytes(candidate)
            + repr(witness_stamp).encode('utf-8', errors='surrogateescape')
        ).hexdigest(),
    )
    with _proof_lock:
        if fingerprint in _proved:
            return True
    from daecore._exclusive_lock import LockHeldError
    from daecore.operation_files import WorkArea, WorkError
    from daecore.storage.database import (
        EncryptedDbUnavailable,
        is_database_interruption,
        open_encrypted_db,
        require_storage_driver,
    )

    try:
        require_storage_driver()
    except EncryptedDbUnavailable as exc:
        raise KeyMaterialUnavailableError(str(exc)) from exc
    unavailable = None
    for path, domain in witnesses:
        if deadline is not None and time.monotonic() >= deadline:
            unavailable = TimeoutError('key witness observation budget exhausted')
            break
        key = _key_for_witness(candidate, domain)
        lease = nullcontext()
        if domain == _TRANSFER_DOMAIN:
            lease = WorkArea(home).read_payload(path.parent.parent)
        proved = False
        try:
            with lease:
                try:
                    connection = open_encrypted_db(path, key, mode='recovery-ro', deadline=deadline)
                except Exception as exc:  # noqa: BLE001 — a torn witness may open for nobody
                    if isinstance(exc, TimeoutError) or is_database_interruption(exc):
                        unavailable = exc
                    continue
                proved = True
                try:
                    connection.close()
                except Exception as exc:  # noqa: BLE001 — the page read already proved the key
                    logging.getLogger(__name__).warning(
                        'key witness connection cleanup failed (%s)', exception_text.type_name(exc),
                    )
        except (LockHeldError, WorkError, OSError) as exc:
            if not proved:
                unavailable = exc
                continue
            logging.getLogger(__name__).warning(
                'key witness lease cleanup failed (%s)', exception_text.type_name(exc),
            )
        with _proof_lock:
            _proved.add(fingerprint)
        return True
    if unavailable is not None:
        raise KeyMaterialUnavailableError(
            f'key verification could not access retained ciphertext ({exception_text.error_kind(unavailable)}); '
            'retry when its owner is idle'
        ) from unavailable
    return False


def _recorded_provider(home: Path) -> tuple[ProviderId, str] | None:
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
    from daecore.security.key_material import _machine

    return _machine.override_enabled()


def _from_machine_override(home: Path, config=None, *, deadline: float | None = None) -> MasterKey | None:
    """The development key, only when an admitted test explicitly enabled it."""
    import daecore.security.key_material._machine as _machine

    if not development_key_enabled():
        return None
    candidate = _machine.derive()
    existing = (
        encrypted_artifacts_present(home)
        if config is None
        else encrypted_artifacts_present_for_config(config, home=home)
    )
    if existing and not _proves_ciphertext(home, candidate, config, deadline=deadline):
        return None
    return MasterKey(candidate, ProviderId.MACHINE_DERIVED)


def resolve_master(*, config=None, home: Path | None = None, deadline: float | None = None) -> MasterKey:
    """Resolve this installation's master without ever creating one.

    Raises :class:`KeyMaterialUnavailableError` when the home has no key
    material, or when the provider that owns it cannot deliver usable bytes.
    An optional deadline bounds SQL witness verification; OS key-provider
    and filesystem calls are not preempted. Selection and proof rules stay
    the same, and contention is unavailable evidence, never a rejected key.
    """
    root = _home_root(home)
    recorded = _recorded_provider(root)
    if recorded is not None:
        provider, record_home_id = recorded
        module = adapter(provider)
        if module is None:
            raise KeyMaterialUnavailableError(
                f'this home records the {provider.value} key provider, which '
                'holds nothing durable. Restore the Daecore home from a '
                'backup, then run `daecore doctor`.'
            )
        key = module.get(home_id=record_home_id, home=root)
        if key is None or len(key) != MASTER_KEY_BYTES:
            raise KeyMaterialUnavailableError(
                f'the {provider.value} key provider owns this Daecore home '
                'but returned no usable key. Daecore will not consult another '
                'provider, because a different provider cannot hold this '
                "home's key. Check that provider, then run `daecore doctor`."
            )
        candidate = bytes(key)
        if not _proves_ciphertext(root, candidate, config, deadline=deadline):
            raise KeyMaterialUnavailableError(
                f'the {provider.value} provider returned key material that '
                'does not open this home\'s encrypted state. Daecore will not '
                'publish the content plane with unproved material.'
            )
        return MasterKey(candidate, provider)

    artifacts = (
        encrypted_artifacts_present(root)
        if config is None
        else encrypted_artifacts_present_for_config(config, home=root)
    )
    # The development key is recomputed rather than stored, so there is nothing
    # for resolution to create and nothing a record could name. It is reachable
    # only behind the explicit override, and only when it actually opens
    # whatever ciphertext the home already holds.
    override = _from_machine_override(root, config, deadline=deadline)
    if override is not None:
        return override

    if not artifacts:
        raise KeyMaterialUnavailableError(
            'this Daecore home has no key material yet, and resolution never '
            'creates it. Run `daecore setup` to provision the installation.'
        )
    raise KeyMaterialUnavailableError(
        'this Daecore home holds encrypted state but has no valid provider '
        'record. Daecore refuses to guess which provider owns it or mint a '
        'new key over the existing store. Restore the matching home identity, '
        'provider record, and key material together, then run `daecore doctor`.'
    )


_BOOTSTRAP_LOCK_FILENAME = 'bootstrap.lock'
_BOOTSTRAP_LOCK_TIMEOUT_SEC = 10.0


def _acquire_bootstrap_lock(root: Path):
    """Acquire the shared cross-process lock for one home's first key."""
    from daecore.held_lock import acquire_held_lock

    path = keystore_dir(root) / _BOOTSTRAP_LOCK_FILENAME
    deadline = time.monotonic() + _BOOTSTRAP_LOCK_TIMEOUT_SEC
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


def _current_provider_candidates(
    root: Path, home_id: str, config=None,
) -> list[tuple[ProviderId, bytes]]:
    """Durable material from an interrupted run of the current bootstrap."""
    witnesses = _ciphertext_witnesses(root, config)
    candidates: list[tuple[ProviderId, bytes]] = []
    for provider in provisioning_order():
        module = adapter(provider)
        if module is None:
            continue
        candidate = module.get(home_id=home_id, home=root)
        if candidate is None or len(candidate) != MASTER_KEY_BYTES:
            continue
        material = bytes(candidate)
        if not witnesses or _proves_ciphertext(root, material, config):
            candidates.append((provider, material))
    return candidates


def _recover_interrupted_bootstrap(root: Path, config=None) -> MasterKey | None:
    """Finish only the current mechanism's material-before-record crash state."""
    home_id = load_home_id(create=False, home=root)
    if home_id is None:
        return None
    candidates = _current_provider_candidates(root, home_id, config)
    if not candidates:
        return None
    distinct = {key for _provider, key in candidates}
    if len(distinct) != 1:
        raise KeyMaterialUnavailableError(
            'multiple key providers hold different material for this home; '
            'Daecore refuses to guess which one owns the encrypted state'
        )
    provider, key = candidates[0]
    if not write_provider_record(provider.value, home_id, home=root):
        return resolve_master(config=config, home=root)
    durable = adapter(provider).get(home_id=home_id, home=root)
    if durable is None or bytes(durable) != key:
        raise KeyMaterialUnavailableError(
            f'the {provider.value} provider changed while its ownership record '
            'was being published; refusing to return process-local key material'
        )
    return MasterKey(key, provider)


def bootstrap_master(*, config=None, home: Path | None = None) -> MasterKey:
    """Resolve this installation's master, provisioning one if it is genuinely new.

    A home that already has a provider record or encrypted artifacts resolves
    instead of minting, so a provider that only became usable after the home
    was sealed can never win the order and strand the existing ciphertext. Only
    the minting branch admits a ``KEY_MATERIAL``/``MUTATE`` operation, so a
    resolve-only outcome never claims mutation authority it did not use.

    Passing ``config`` widens the freshness test to the configured index, which
    may live outside the home: an installation whose only ciphertext is its
    index is not a fresh home and must never be minted over.
    """
    root = _home_root(home)
    existing = (
        encrypted_artifacts_present(root)
        if config is None
        else encrypted_artifacts_present_for_config(config, home=root)
    )
    if read_provider_record(root) is not None:
        return resolve_master(config=config, home=root)

    # An interrupted current bootstrap may have published the home identity
    # and provider bytes but not their record. Only bootstrap repairs that
    # same-mechanism partial state, under the normal mutation authority and
    # cross-process lock; ordinary resolution never guesses.
    home_id_before = load_home_id(create=False, home=root)
    current_partial = bool(
        home_id_before is not None
        and _current_provider_candidates(root, home_id_before, config)
    )
    if existing and not current_partial:
        return resolve_master(config=config, home=root)

    import daecore.security.key_material._machine as _machine
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=INTERNAL_OPERATION_TYPES['key-material-provision'],
        authority=Authority.KEY_MATERIAL,
        effect=Effect.MUTATE,
    ):
        with _acquire_bootstrap_lock(root):
            if read_provider_record(root) is not None:
                return resolve_master(config=config, home=root)
            recovered = _recover_interrupted_bootstrap(root, config)
            if recovered is not None:
                return recovered
            now_existing = (
                encrypted_artifacts_present(root)
                if config is None
                else encrypted_artifacts_present_for_config(config, home=root)
            )
            if now_existing:
                return resolve_master(config=config, home=root)

            home_id = load_home_id(create=True, home=root)
            for provider in provisioning_order():
                module = adapter(provider)
                if module is None or not module.available():
                    continue
                key = module.get(home_id=home_id, home=root)
                if key is None:
                    key = module.create(home_id=home_id, home=root)
                if key is None or len(key) != MASTER_KEY_BYTES:
                    continue
                durable = module.get(home_id=home_id, home=root)
                if durable is None or len(durable) != MASTER_KEY_BYTES:
                    continue
                key = bytes(durable)
                if not write_provider_record(provider.value, home_id, home=root):
                    return resolve_master(config=config, home=root)
                confirmed = module.get(home_id=home_id, home=root)
                if confirmed is None or bytes(confirmed) != key:
                    raise KeyMaterialUnavailableError(
                        f'the {provider.value} provider changed while its '
                        'ownership record was being published; refusing to '
                        'return process-local key material'
                    )
                return MasterKey(key, provider)

    if development_key_enabled():
        # Deliberately unrecorded: a recomputed key is never persisted key
        # material, so it must never bind a home to a provider.
        return MasterKey(_machine.derive(), ProviderId.MACHINE_DERIVED)
    raise KeyMaterialUnavailableError(
        'at-rest encryption is mandatory but no supported key provider is '
        'usable on this host, so Daecore refuses to provision. Install or '
        'repair a supported OS credential store.'
    )


def validate_master(master_key: bytes, config=None, *, home: Path | None = None) -> None:
    """Prove that this home's existing content artifacts accept ``master_key``.

    Resolving 32 bytes from a provider does not prove they belong to this
    installation, so the daemon calls this read-only probe before publishing the
    content plane. A wrong key, a corrupt artifact, or an unusable generation
    pointer maps to the same locked posture as an unavailable key. A fresh home
    has nothing to prove and returns without creating files.
    """
    from daecore.storage.database import open_encrypted_db
    root = _home_root(home)
    try:
        for path, domain in _ciphertext_witnesses(root, config):
            open_encrypted_db(
                path,
                _key_for_witness(master_key, domain),
                mode='recovery-ro',
            ).close()
    except KeyMaterialUnavailableError:
        raise
    except Exception as exc:
        raise KeyMaterialUnavailableError(
            'an existing encrypted content artifact rejected the resolved '
            f'master key ({exception_text.reason(exc)}); starting without the '
            'content plane. Check the configured key provider and encrypted '
            'artifacts, then run `daecore doctor`.'
        ) from exc


def provider_status(*, home: Path | None = None) -> ProviderStatus:
    """Describe this home's key custody without exposing any key material."""
    root = _home_root(home)
    try:
        home_id = load_home_id(create=False, home=root)
    except HomeIdentityError as exc:
        return ProviderStatus(None, False, False, None, str(exc))
    try:
        recorded = _recorded_provider(root)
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
    module = adapter(provider)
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
        description(provider) if available else (
            f'the recorded {provider.value} provider is not delivering a key'
        ),
    )


def recovery_master_candidates(
    *, home_id: str, sealed_files: tuple[Path, ...],
) -> tuple[MasterKey, ...]:
    """Get-only candidates that could reopen a same-installation checkpoint.

    The caller must prove every candidate against the checkpoint before using
    it. This function never creates, records, or installs key material.
    """
    import daecore.security.key_material._dpapi as _dpapi

    candidates: list[MasterKey] = []
    if adapter(ProviderId.WINDOWS_DPAPI).available():
        for path in sealed_files:
            if path.name != _dpapi.SEALED_FILENAME:
                continue
            key = _dpapi.read_sealed_file(path)
            if key is not None and len(key) == MASTER_KEY_BYTES:
                candidates.append(MasterKey(bytes(key), ProviderId.WINDOWS_DPAPI))
    keychain = adapter(ProviderId.OS_KEYCHAIN)
    if keychain is not None:
        key = keychain.get(home_id=home_id, home=None)
        if key is not None and len(key) == MASTER_KEY_BYTES:
            candidates.append(MasterKey(bytes(key), ProviderId.OS_KEYCHAIN))

    unique: dict[bytes, MasterKey] = {}
    for candidate in candidates:
        unique.setdefault(candidate.key, candidate)
    return tuple(unique.values())


def owns_keystore_dir(path: Path) -> bool:
    """True when ``path`` is a Daecore key-custody directory.

    Ownership is proved by the artifacts Daecore actually writes there —
    sealed key material, the home identity, or the provider record — never by
    the directory's name alone. A bare file named ``.keystore`` (the default
    Java/Android keystore filename) never qualifies.
    """
    from daecore.security.key_material._records import (
        HOME_ID_FILENAME,
        PROVIDER_RECORD_FILENAME,
    )

    try:
        if not file_probe.path_is_dir(path):
            return False
        if any(file_probe.path_glob(path, '*.sealed')):
            return True
        return file_probe.path_exists(path / HOME_ID_FILENAME) or file_probe.path_exists(path / PROVIDER_RECORD_FILENAME)
    except OSError:
        return False


def credential_backend_available() -> bool:
    """Whether the OS credential store is importable and actually responds.

    Purge preflights this only when the exact approved deletion plan names a
    credential-store entry. Discovering a broken named backend after payload
    removal would leave undeleted key residue, while refusing up front leaves
    the installation coherent and retryable.
    """
    import daecore.security.key_material._os_keychain as _os_keychain

    return _os_keychain.available()


def _deletion_label(provider: ProviderId, locator: Any) -> str:
    suffix = Path(locator).name if isinstance(locator, Path) else str(locator)
    return f'{provider.value}:{suffix}'


def plan_key_deletion(
    *, home_id: str | None = None, home: Path | None = None,
) -> KeyDeletionPlan:
    """Freeze the ordered deletion plan for exactly one home's key material.

    Only material namespaced to this home is ever named. An entry belonging to
    another installation is structurally unreachable, because every locator is
    built from this home's identity or lives inside this home's directory.

    A genuinely empty home has nothing to delete and returns an empty plan. A
    home that carries key material but has no trustworthy identity/provider
    record yields a refusing plan rather than a best-effort sweep: without
    those bindings there is no way to prove which material belongs here.
    """
    root = _home_root(home)
    if home_id is None:
        try:
            home_id = load_home_id(create=False, home=root)
        except HomeIdentityError as exc:
            return KeyDeletionPlan(None, (), refusal=str(exc))

    try:
        recorded = _recorded_provider(root)
    except ProviderRecordError as exc:
        return KeyDeletionPlan(home_id, (), refusal=str(exc))
    primary = recorded[0] if recorded is not None else None

    targets: list[KeyDeletionTarget] = []
    for provider in known_providers():
        module = adapter(provider)
        if module is None:
            continue
        for locator in module.deletion_targets(home_id=home_id, home=root):
            targets.append(
                KeyDeletionTarget(
                    provider=provider,
                    locator=locator,
                    label=_deletion_label(provider, locator),
                    primary=provider is primary,
                )
            )
    if primary is None and targets:
        return KeyDeletionPlan(
            home_id,
            (),
            refusal=(
                'this home has key material but no provider record. Daecore '
                'will not guess which provider owns the encrypted bundle; '
                'restore the matching custody record before purging.'
            ),
        )
    ordered = tuple(
        sorted(targets, key=lambda target: (target.primary, target.label))
    )
    return KeyDeletionPlan(home_id, ordered)


def key_deletion_plan_from_dict(
    value: Any, *, home: Path | None = None,
) -> KeyDeletionPlan:
    """Rehydrate one journaled plan without accepting arbitrary delete targets.

    The journal contains paths and credential-account names. Treating either as
    executable input without checking it would turn a corrupt control file into
    a deletion primitive. Every target is therefore rebuilt from its provider
    and this home's identity, then compared with the serialized spelling.
    """
    import daecore.security.key_material._dpapi as _dpapi
    import daecore.security.key_material._os_keychain as _os_keychain

    if not isinstance(value, dict):
        raise ValueError('key-deletion intent is not an object')
    home_id = value.get('home_id')
    if home_id is not None and not isinstance(home_id, str):
        raise ValueError('key-deletion home identity is invalid')
    raw_targets = value.get('targets')
    if not isinstance(raw_targets, list):
        raise ValueError('key-deletion targets are invalid')

    root = _home_root(home)
    current_sealed = _dpapi.sealed_path(root)
    allowed_paths = {
        str(current_sealed.resolve(strict=False)): current_sealed,
    }
    allowed_account = _os_keychain.account_for(home_id) if home_id else None
    targets: list[KeyDeletionTarget] = []
    seen: set[tuple[ProviderId, str]] = set()
    for raw in raw_targets:
        if not isinstance(raw, dict):
            raise ValueError('key-deletion target is not an object')
        try:
            provider = ProviderId(raw['provider'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('key-deletion target provider is invalid') from exc
        locator_text = raw.get('locator')
        locator_kind = raw.get('locator_kind')
        if not isinstance(locator_text, str) or not locator_text:
            raise ValueError('key-deletion target locator is invalid')
        if provider is ProviderId.WINDOWS_DPAPI:
            if locator_kind != 'path':
                raise ValueError('sealed key target must be a path')
            normalized = str(Path(locator_text).resolve(strict=False))
            locator = allowed_paths.get(normalized)
            if locator is None:
                raise ValueError('sealed key target lies outside this home')
        elif provider is ProviderId.OS_KEYCHAIN:
            if locator_kind != 'account' or locator_text != allowed_account:
                raise ValueError('credential target does not belong to this home')
            locator = locator_text
        else:
            raise ValueError('key-deletion target names a non-persistent provider')
        identity = (provider, str(locator))
        if identity in seen:
            raise ValueError('key-deletion target is duplicated')
        seen.add(identity)
        label = _deletion_label(provider, locator)
        primary = raw.get('primary')
        if raw.get('label') != label or not isinstance(primary, bool):
            raise ValueError('key-deletion target description is inconsistent')
        targets.append(KeyDeletionTarget(provider, locator, label, primary))
    if [target.primary for target in targets] != sorted(
        target.primary for target in targets
    ):
        raise ValueError('key-deletion targets are not in safe order')
    return KeyDeletionPlan(home_id, tuple(targets))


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
    """Delete exactly the frozen plan, stopping at the first failure.

    Never raises: a purge must finish and report honestly even when the
    credential store is down.
    """
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.KEY_MATERIAL, Effect.DESTROY)
    if plan.refused:
        return KeyDeletionOutcome((), complete=False)
    outcomes: list[tuple[str, str]] = []
    stopped = False
    for target in plan.targets:
        if stopped:
            outcomes.append((target.label, 'skipped'))
            continue
        module = adapter(target.provider)
        if module is None:
            outcomes.append((target.label, 'failed'))
            stopped = True
            continue
        result = module.delete(target.locator)
        outcomes.append((target.label, result))
        if result == 'failed':
            stopped = True
    complete = all(result in {'removed', 'absent'} for _, result in outcomes)
    return KeyDeletionOutcome(tuple(outcomes), complete=complete)


__all__ = [
    'derive_checkpoint_key',
    'MASTER_KEY_BYTES',
    'META_KEY_HKDF_INFO',
    'META_KEY_HKDF_SALT',
    'HomeIdentityError',
    'KeyDeletionOutcome',
    'KeyDeletionPlan',
    'KeyDeletionTarget',
    'KeyMaterialUnavailableError',
    'MasterKey',
    'ProviderId',
    'ProviderRecordError',
    'ProviderStatus',
    'bootstrap_master',
    'credential_backend_available',
    'development_key_enabled',
    'derive_erasure_fingerprint_key',
    'derive_erasure_ledger_key',
    'derive_index_key',
    'derive_memory_key',
    'derive_meta_key',
    'derive_project_key',
    'derive_telemetry_key',
    'derive_transfer_key',
    'encrypted_artifacts_present',
    'encrypted_artifacts_present_for_config',
    'execute_key_deletion',
    'home_id_path',
    'home_identity',
    'key_deletion_plan_from_dict',
    'keystore_dir',
    'owns_keystore_dir',
    'plan_key_deletion',
    'provider_record_path',
    'provider_status',
    'revalidate_key_deletion_plan',
    'recovery_master_candidates',
    'resolve_master',
    'validate_master',
]
