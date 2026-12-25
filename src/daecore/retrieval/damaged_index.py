"""Take a damaged search index out of service, so that a refresh can build a new one."""
from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Any


def unselect_if_damaged(config: Any, *, every_page: bool) -> bool:
    """Stop selecting the served index when it is proven damaged, and say whether it was.

    Without a selected index every search refuses, and the next build starts from the files and memories. Reading
    ``every_page`` finds damage that opening the index does not, and takes as long as reading the file. Only a
    command a person runs may call this: the service must show the fault, never repair it unseen.
    """
    from daecore.storage.index.generations.lease import generation_lease
    from daecore.storage.index.pointer import unselect_generation

    if not is_damaged(config, every_page=every_page):
        return False
    with generation_lease(config.index_path):
        # A build that finished in between has already replaced the index just read.
        if not is_damaged(config, every_page=every_page):
            return False
        unselect_generation(config.index_path)
    return True


def build_past_damage(build: Callable[[], Any], replace_damaged: Callable[[], bool]) -> Any:
    """Build once more when the first build failed on a damaged index that ``replace_damaged`` took out of service."""
    from daecore.sqlite_identity import DatabaseIntegrityError
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable

    try:
        return build()
    except (DatabaseIntegrityError, EncryptedDbUnavailable, *DB_ERRORS):
        if not replace_damaged():
            raise
    return build()


def is_damaged(config: Any, *, every_page: bool) -> bool:
    """Whether the served index is proven unusable: its pointer leads nowhere, its file cannot be read, or its build
    never finished."""
    from daecore.storage.index import pointer

    try:
        served = pointer.read_pointer(config.index_path)
    except pointer.GenerationActivationError:
        return True
    except (pointer.GenerationSchemaError, OSError):
        # Another version may have written it, so the build refuses and names the file.
        return False
    return served is not None and _file_is_damaged(config, served.path, every_page=every_page)


def _file_is_damaged(config: Any, index: Path, *, every_page: bool) -> bool:
    from daecore.retrieval.build.ledger_publication import unfinished_handoff
    from daecore.retrieval.build.state import BuildStateIntegrityError
    from daecore.schema_versions import INDEX_SCHEMA_VERSION
    from daecore.sqlite_identity import DatabaseIntegrityError, require_database_integrity
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable, require_storage_driver
    from daecore.storage.index import connections, metadata
    from daecore.storage.index.key import PlaintextIndexAfterEncryptionError

    require_storage_driver()
    try:
        with closing(connections.open_db_readonly(index, allow_wal=True, metadata_only=True)) as connection:
            if metadata.get_meta(connection, 'schema_version') == str(INDEX_SCHEMA_VERSION):
                # Every build first completes the publication before it. One that cannot be completed stops them all.
                unfinished_handoff(connection)
            if every_page:
                require_database_integrity(connection)
    except (BuildStateIntegrityError, PlaintextIndexAfterEncryptionError):
        return True
    except (DatabaseIntegrityError, EncryptedDbUnavailable, *DB_ERRORS) as exc:
        return blames_the_file(config, exc)
    return False


def blames_the_file(config: Any, exc: BaseException) -> bool:
    """Whether an index read failed because of the file, not another reader, the machine or a key that is wrong."""
    from daecore.storage.database import is_database_interruption
    from daecore.storage.integrity import is_machine_fault

    return not (is_database_interruption(exc) or is_machine_fault(exc)) and _key_opens_memory(config)


def _key_opens_memory(config: Any) -> bool:
    """A wrong key fails just as a damaged file does. The memory store is sealed under the same master key, so it
    decides; without one, no other data depends on the key."""
    from daecore.memory.store import (
        EcsRequiredButUnavailableError,
        StoreNotProvisionedError,
        resolve_store_key,
    )
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable, open_encrypted_db

    try:
        directory, key = resolve_store_key(config, create=False)
        open_encrypted_db(directory / 'store.enc', key, mode='recovery-ro').close()
    except StoreNotProvisionedError:
        return True
    except (EcsRequiredButUnavailableError, EncryptedDbUnavailable, *DB_ERRORS):
        return False
    return True


__all__ = ['blames_the_file', 'build_past_damage', 'is_damaged', 'unselect_if_damaged']
