"""Behavior helpers for the memory-owned query-withdrawal worker."""

from daecore.memory.projection_outbox import (
    IndexQueryWithdrawalJournal,
    OutboxDrainer,
)
from daecore.memory.store import MemoryStore


def pending_query_withdrawal_ids(config) -> set[str]:
    journal = IndexQueryWithdrawalJournal(config.index_path)
    return {
        result_id
        for item in journal.pending()
        for result_id in item.result_ids
    }


def drain_query_withdrawals(config) -> int:
    store = MemoryStore(config, create=False)
    worker = store.backend.projection_worker_backend()
    drainer = OutboxDrainer(
        worker,
        project=lambda _record: None,
        remove=lambda _record_id: None,
        withdrawal_journal=IndexQueryWithdrawalJournal(config.index_path),
        withdraw_results=worker.commit_query_result_link_removal,
        start=False,
    )
    try:
        return drainer.drain_once()
    finally:
        drainer.stop(timeout=0)
        store.close()
