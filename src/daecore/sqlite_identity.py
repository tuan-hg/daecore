"""Deterministic semantic identity for SQLite database snapshots."""

from __future__ import annotations

from hashlib import sha256
from typing import Any


class DatabaseIntegrityError(RuntimeError):
    """SQLite reported structural corruption during identity capture."""


def require_database_integrity(conn: Any) -> None:
    """Require a complete successful ``PRAGMA quick_check`` result."""
    rows = tuple(tuple(row) for row in conn.execute("PRAGMA quick_check"))
    if rows != (("ok",),):
        detail = "; ".join(str(tuple(row)[0]) for row in rows[:8]) or "no result"
        raise DatabaseIntegrityError(f"SQLite quick_check failed: {detail}")


def _framed(value: bytes) -> bytes:
    return len(value).to_bytes(8, "big") + value


def _encoded_value(value: Any) -> bytes:
    if value is None:
        return b"n"
    if isinstance(value, bytes):
        return b"b" + value
    if isinstance(value, str):
        return b"s" + value.encode("utf-8")
    if isinstance(value, int):
        return b"i" + str(value).encode("ascii")
    if isinstance(value, float):
        return b"f" + value.hex().encode("ascii")
    return b"r" + repr(value).encode("utf-8")


def semantic_database_digest(conn: Any) -> str:
    """Hash user-table schemas and row multisets from one SQLite snapshot.

    Each row is reduced to a fixed-width digest before sorting. Memory use is
    therefore proportional to row count rather than row width, which matters
    for databases containing large text or vector values.
    """
    digest = sha256()
    tables = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    for table in tables:
        name = str(table[0])
        schema = str(table[1] or "")
        digest.update(_framed(name.encode("utf-8")))
        digest.update(_framed(schema.encode("utf-8")))
        quoted = '"' + name.replace('"', '""') + '"'
        row_hashes: list[bytes] = []
        for row in conn.execute(f"SELECT * FROM {quoted}"):
            row_digest = sha256()
            for value in tuple(row):
                row_digest.update(_framed(_encoded_value(value)))
            row_hashes.append(row_digest.digest())
        digest.update(len(row_hashes).to_bytes(8, "big"))
        for row_hash in sorted(row_hashes):
            digest.update(row_hash)
    return digest.hexdigest()


__all__ = [
    "DatabaseIntegrityError",
    "require_database_integrity",
    "semantic_database_digest",
]
