"""Prove that a later setup can adopt the memory uninstall keeps."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore import exception_text, file_probe
from daecore.paths import home


@dataclass(frozen=True)
class BundleStoreProof:
    """One encrypted store proved readable through the product schema."""

    relative_path: str
    physical_path: Path
    identity: tuple[int, int, int, int]
    record_count: int

    def as_dict(self) -> dict[str, Any]:
        return {
            'relative_path': self.relative_path,
            'physical_path': str(self.physical_path),
            'identity': list(self.identity),
            'record_count': self.record_count,
        }


@dataclass(frozen=True)
class BundleAdoptionProof:
    """Read-only proof that a later install can adopt the preserved bundle."""

    home: Path
    home_id: str | None
    provider: str | None
    stores: tuple[BundleStoreProof, ...]
    erasure_present: bool
    erasure_marker_count: int

    @property
    def record_count(self) -> int:
        return sum(store.record_count for store in self.stores)

    def as_dict(self) -> dict[str, Any]:
        return {
            'home': str(self.home),
            'home_id': self.home_id,
            'provider': self.provider,
            'stores': [store.as_dict() for store in self.stores],
            'erasure_present': self.erasure_present,
            'erasure_marker_count': self.erasure_marker_count,
            'record_count': self.record_count,
        }


def _bundle_file_identity(path: Path) -> tuple[int, int, int, int]:
    # Device and file number name the store file. Size and modification time
    # are kept in the recorded proof but never compared: see bundle_unchanged.
    stat_result = path.stat()
    return (
        stat_result.st_dev,
        stat_result.st_ino,
        stat_result.st_size,
        stat_result.st_mtime_ns,
    )


def prove_bundle_adoptable(
    daecore_home: Path | None = None, *, config: Any = None,
) -> BundleAdoptionProof:
    """Prove every preserved encrypted authority is readable and current.

    A standard uninstall promises that a later install can adopt the bundle.
    That promise is load-bearing: an unavailable key, corrupt SQLCipher page,
    or unsupported store schema refuses before any host or home mutation.
    Empty homes are valid and need no key.
    """
    from daecore.memory.canonical.erasure_ledger import (
        ErasureAuthority,
        erasure_ledger_path,
    )
    from daecore.memory.canonical.store_schema import validate_encrypted_schema
    from daecore.paths import memory_store_dirs
    from daecore.security.key_material import (
        derive_project_key,
        home_identity,
        resolve_master,
    )
    from daecore.storage.database import open_encrypted_db, verify_page_integrity

    target = Path(daecore_home if daecore_home is not None else home())
    store_dirs = tuple(sorted(memory_store_dirs(target)))
    erasure_path = erasure_ledger_path(target)
    erasure_present = file_probe.path_is_file(erasure_path)
    try:
        home_id = home_identity(create=False, home=target)
    except Exception as exc:
        raise RuntimeError(f'home identity is not readable: {exc}') from exc
    if not store_dirs and not erasure_present:
        return BundleAdoptionProof(
            target.resolve(strict=False), home_id, None, (), False, 0,
        )

    try:
        master = resolve_master(config=config, home=target)
    except Exception as exc:
        raise RuntimeError(
            f'the encrypted memory bundle cannot resolve its key: '
            f'{exception_text.reason(exc)}'
        ) from exc

    proved: list[BundleStoreProof] = []
    for store_dir in store_dirs:
        store_path = store_dir / 'store.enc'
        connection = None
        try:
            connection = open_encrypted_db(
                store_path,
                derive_project_key(master.key, store_dir.name),
                mode='recovery-ro',
            )
            if not verify_page_integrity(connection):
                raise RuntimeError('SQLCipher page integrity check failed')
            validate_encrypted_schema(connection)
            row = connection.execute('SELECT COUNT(*) FROM records').fetchone()
            count = int(row[0])
        except Exception as exc:
            raise RuntimeError(
                f'encrypted memory store {store_path} is not adoptable: '
                f'{exception_text.reason(exc)}'
            ) from exc
        finally:
            if connection is not None:
                connection.close()
        proved.append(BundleStoreProof(
            relative_path=str(store_dir.relative_to(target)),
            physical_path=store_dir.resolve(strict=False),
            identity=_bundle_file_identity(store_path),
            record_count=count,
        ))

    marker_count = 0
    if erasure_present:
        authority = None
        try:
            authority = ErasureAuthority.open(
                target,
                master_key=master.key,
                create=False,
                read_only=True,
            )
            marker_count = authority.marker_count()
        except Exception as exc:
            raise RuntimeError(
                f'erasure authority {erasure_path} is not adoptable: '
                f'{exception_text.reason(exc)}'
            ) from exc
        finally:
            if authority is not None:
                authority.close()

    return BundleAdoptionProof(
        target.resolve(strict=False),
        home_id,
        master.provider.value,
        tuple(proved),
        erasure_present,
        marker_count,
    )


def bundle_unchanged(
    approved: BundleAdoptionProof | Mapping[str, Any], current: BundleAdoptionProof,
) -> bool:
    """Whether the bundle approved for keeping is still the one there.

    It must have the same home, key provider and erasure record, and each store
    must be the same file holding the same number of memories. A store file's
    size and modification time change while every memory stays the same: the
    running service copies its write-ahead log into the file when it
    checkpoints, as its hourly maintenance and its own stop both do.
    """
    def kept(proof: BundleAdoptionProof | Mapping[str, Any]) -> dict[str, Any]:
        recorded = proof.as_dict() if isinstance(proof, BundleAdoptionProof) else dict(proof)
        stores = [{**store, 'identity': list(store['identity'])[:2]} for store in recorded['stores']]
        return {**recorded, 'stores': stores}

    return kept(approved) == kept(current)
