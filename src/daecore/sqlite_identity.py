"""Deterministic semantic identity for SQLite database snapshots."""

from __future__ import annotations

import re
from hashlib import sha256
from typing import Any


class DatabaseIntegrityError(RuntimeError):
    """SQLite reported structural corruption during identity capture."""


_SQL_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
    |(?P<line_comment>--[^\r\n]*)
    |(?P<block_comment>/\*.*?\*/)
    |(?P<string>'(?:''|[^'])*')
    |(?P<double>"(?:""|[^"])*")
    |(?P<backtick>`(?:``|[^`])*`)
    |(?P<bracket>\[(?:\]\]|[^\]])*\])
    |(?P<word>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
    |(?P<operator><>|!=|<=|>=|==|\|\||<<|>>|[-+*/%<>=~(),.;])
    """,
    re.VERBOSE | re.DOTALL,
)


def sql_contract_tokens(sql: str) -> tuple[str, ...]:
    """Return formatting-insensitive tokens for one SQLite statement."""

    tokens: list[str] = []
    position = 0
    while position < len(sql):
        match = _SQL_TOKEN.match(sql, position)
        if match is None:
            raise ValueError(
                f'unrecognized SQL contract text at offset {position}'
            )
        position = match.end()
        kind = match.lastgroup
        value = match.group(0)
        if kind in {'space', 'line_comment', 'block_comment'}:
            continue
        if kind == 'word':
            tokens.append(value.casefold())
        elif kind == 'double':
            tokens.append(value[1:-1].replace('""', '"').casefold())
        elif kind == 'backtick':
            tokens.append(value[1:-1].replace('``', '`').casefold())
        elif kind == 'bracket':
            tokens.append(value[1:-1].replace(']]', ']').casefold())
        else:
            tokens.append(value)
    if tokens and tokens[-1] == ';':
        tokens.pop()
    return tuple(tokens)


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


def semantic_database_digest(conn: Any, *, exclude_tables=()) -> str:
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
        if name in exclude_tables:
            continue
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
    "sql_contract_tokens",
]
