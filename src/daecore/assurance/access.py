"""Strict, non-provisioning access to the encrypted assurance authority."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class AuthorityState(str, Enum):
    ABSENT = "absent"
    LOCKED = "locked"
    UNAVAILABLE = "unavailable"


class AssuranceAuthorityError(RuntimeError):
    def __init__(self, state: AuthorityState, message: str) -> None:
        super().__init__(message)
        self.state = state


@dataclass(frozen=True, slots=True)
class AssuranceAuthority:
    home: Path
    key_verdict: Any
    meta_store: Any
    ledger: Any
    integrity: Any


def resolve_assurance_home(
    home_dir: Path | str | None = None,
    config_override: Any | None = None,
) -> Path:
    if home_dir is not None:
        return Path(home_dir)
    memory_root = getattr(config_override, "memory_root", None)
    if memory_root is not None:
        return Path(memory_root).parent
    from daecore.paths import home

    return home()


def _resolve_key(*, existing_store: bool):
    from daecore.security.sqlcipher_keystore import resolve_key

    return resolve_key(
        config=None,
        encryption_required=False,
        create=False,
        existing_store=existing_store,
    )


@contextmanager
def open_assurance_authority(
    *,
    home_dir: Path | str | None = None,
    config_override: Any | None = None,
    key_resolver=_resolve_key,
    store_opener=None,
    read_only: bool = True,
) -> Iterator[AssuranceAuthority]:
    """Open existing assurance state without provisioning or repair."""
    home = resolve_assurance_home(home_dir, config_override)
    try:
        exists = (home / "meta.enc").is_file()
    except OSError as exc:
        raise AssuranceAuthorityError(
            AuthorityState.UNAVAILABLE,
            "the assurance authority could not be inspected",
        ) from exc
    if not exists:
        raise AssuranceAuthorityError(
            AuthorityState.ABSENT,
            "the assurance authority has not been initialized",
        )

    try:
        key_verdict = key_resolver(existing_store=True)
    except Exception as exc:  # key backends have implementation-specific failures
        raise AssuranceAuthorityError(
            AuthorityState.LOCKED,
            "the assurance authority is locked",
        ) from exc
    master_key = getattr(key_verdict, "key", None)
    if not isinstance(master_key, bytes | bytearray) or len(master_key) != 32:
        raise AssuranceAuthorityError(
            AuthorityState.LOCKED,
            "the assurance authority is locked",
        )

    if store_opener is None:
        from daecore.storage.meta_store import open_meta_store

        store_opener = open_meta_store
    store = None
    try:
        store = store_opener(
            home,
            bytes(master_key),
            allow_provision=False,
            read_only=read_only,
        )
        ledger = store.assurance_ledger()
        ledger.head()
    except (OSError, RuntimeError, ValueError) as exc:
        if store is not None:
            store.close()
        raise AssuranceAuthorityError(
            AuthorityState.UNAVAILABLE,
            "the assurance record could not be opened",
        ) from exc

    try:
        from daecore.assurance.integrity.proof import AssuranceIntegrityOwner

        integrity = AssuranceIntegrityOwner(
            home=home,
            ledger=ledger,
            meta_store=store,
            master_key=bytes(master_key),
        )
        yield AssuranceAuthority(home, key_verdict, store, ledger, integrity)
    finally:
        store.close()


__all__ = [
    "AssuranceAuthority",
    "AssuranceAuthorityError",
    "AuthorityState",
    "open_assurance_authority",
    "resolve_assurance_home",
]
