"""Full-store backup and restore.

Snapshot + manifest + rollback for the memory store, SQLite index, and app
WAL (``core``), including the encrypted-store variants. Consumers import
from ``daecore.backup``; the internal layout is not part of the contract.
"""
from daecore.backup.core import (
    BackupRestoreError,
    FullBackupResult,
    FullRestoreResult,
    backup_encrypted_store,
    create_full_backup,
    restore_encrypted_store,
    restore_full_backup,
)

__all__ = [
    'BackupRestoreError',
    'FullBackupResult',
    'FullRestoreResult',
    'backup_encrypted_store',
    'create_full_backup',
    'restore_encrypted_store',
    'restore_full_backup',
]
