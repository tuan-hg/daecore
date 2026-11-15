"""The SQLCipher database layer: opening an encrypted database with its key, the filesystem checks
that guard where one may live, and the pool of read connections."""
from daecore.sqlite_space import database_family_paths
from daecore.storage.database.encrypted import (
    DB_DATABASE_ERRORS,
    DB_ERRORS,
    DB_OPERATIONAL_ERRORS,
    EncryptedDbUnavailable,
    format_key_pragma,
    is_database_interruption,
    open_encrypted_db,
    require_storage_driver,
    sql_read_budget,
    store_home_for_db,
    verify_page_integrity,
)
from daecore.storage.database.fs_probe import (
    FsVirtualizationFinding,
    detect_virtualized_path,
    read_virtualization_ack,
    write_virtualization_ack,
)
from daecore.storage.database.fs_safety import (
    FsSafetyVerdict,
    StoreFsUnsafeError,
    ensure_active_config_filesystems,
    ensure_active_store_fs,
    fixed_drive_refusal,
    invalidate_path,
    probe_path_safety,
)
from daecore.storage.database.read_pool import (
    PAYLOAD_PAGE_CACHE_KIB,
    READ_PAGE_CACHE_KIB,
    READ_POOL_CAPACITY,
    ReadPool,
    ReadPoolBusy,
    ReadPoolRetired,
)

__all__ = [
    'DB_DATABASE_ERRORS',
    'DB_ERRORS',
    'DB_OPERATIONAL_ERRORS',
    'EncryptedDbUnavailable',
    'FsSafetyVerdict',
    'FsVirtualizationFinding',
    'PAYLOAD_PAGE_CACHE_KIB',
    'READ_PAGE_CACHE_KIB',
    'READ_POOL_CAPACITY',
    'ReadPool',
    'ReadPoolBusy',
    'ReadPoolRetired',
    'StoreFsUnsafeError',
    'database_family_paths',
    'detect_virtualized_path',
    'ensure_active_config_filesystems',
    'ensure_active_store_fs',
    'fixed_drive_refusal',
    'format_key_pragma',
    'invalidate_path',
    'is_database_interruption',
    'open_encrypted_db',
    'require_storage_driver',
    'sql_read_budget',
    'probe_path_safety',
    'read_virtualization_ack',
    'store_home_for_db',
    'verify_page_integrity',
    'write_virtualization_ack',
]
