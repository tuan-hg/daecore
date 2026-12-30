"""An uninstall that stopped before it finished, for the next one to take over.

The next uninstall plans from what is there now and asks again. This module adds what only the earlier
record still knows: agent files that setup's own list lost with the home, and memory folders behind links.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from daecore.setup.uninstall_types import UninstallItem


@dataclass(frozen=True)
class EarlierUninstall:
    """Its record with the agent files it was to change, or ``damage``: why nobody can follow the record."""

    record: Any | None  # daecore.daemon.uninstall_transaction.UninstallTransaction
    agent_files: tuple[UninstallItem, ...] = ()
    damage: str = ''

    @property
    def purge(self) -> bool:
        return self.record is not None and self.record.purge

    def elsewhere(self, home: Path) -> Path | None:
        """The home it was taking apart, when that is not ``home``."""
        if self.record is None or self.record.home == home.resolve():
            return None
        return self.record.home

    def replaced(self, home: Path) -> bool:
        """Whether another installation now lives in the home it was taking apart."""
        from daecore.security.key_material import HomeIdentityError, load_home_id

        approved = self.record.intent['home_id'] if self.record is not None else None
        try:
            current = load_home_id(create=False, home=home)
        except HomeIdentityError:
            return False  # The checks of this uninstall refuse an identity that nobody can read.
        return None not in (approved, current) and approved != current

    def stores(self) -> tuple[Path, ...]:
        """The memory folders a purge was to delete, where they really are."""
        if self.record is None:
            return ()
        return tuple(Path(target['physical_path']) for target in self.record.intent['store_targets'])

    def left_memory_whole(self, home: Path) -> bool:
        """Whether a stopped purge deleted none of the memory. It deletes a store's own file before the rest of it."""
        from daecore.paths import memory_store_dirs

        return set(self.stores()) <= {store.resolve() for store in memory_store_dirs(home)}


def earlier_uninstall() -> EarlierUninstall | None:
    """The uninstall that stopped, if one did. A record this account cannot read is raised, never taken over."""
    from daecore.daemon.uninstall_transaction import (
        RecordUnreadableError,
        TransactionIntegrityError,
        read_uninstall_transaction,
    )
    from daecore.setup.uninstall_intent import recorded_item

    try:
        record = read_uninstall_transaction()
        if record is None or not record.unfinished:
            return None
        return EarlierUninstall(record, tuple(recorded_item(value) for value in record.intent['host_items']))
    except RecordUnreadableError:
        raise
    except (TransactionIntegrityError, KeyError, TypeError) as exc:
        return EarlierUninstall(None, damage=str(exc))


__all__ = ['EarlierUninstall', 'earlier_uninstall']
