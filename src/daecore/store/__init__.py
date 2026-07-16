"""Durable-store projection helpers.

Generated-memory writes commit synchronously to the canonical store.  The
encrypted outbox then carries reference-only obligations to the derived
retrieval index.
"""
from daecore.store.outbox import OutboxDrainer

__all__ = ['OutboxDrainer']
