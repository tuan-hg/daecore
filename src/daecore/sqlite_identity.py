"""Deterministic semantic identity for SQLite database snapshots."""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from typing import Any


class DatabaseIntegrityError(RuntimeError):
    """SQLite reported structural corruption during identity capture."""


@contextmanager
def read_snapshot(conn: Any):
    """Keep related reads together without ending a caller's transaction.

    The caller owns the connection and any thread lock it needs. A nested
    inspection joins its existing snapshot; only this scope's transaction is
    rolled back on exit. No read scope commits pending caller writes.
    """
    owned = not conn.in_transaction
    if owned:
        conn.execute('BEGIN')
    try:
        yield conn
    except BaseException as exc:
        if owned:
            try:
                conn.rollback()
            except Exception as cleanup:  # noqa: BLE001 - the original failure is raised with this one noted
                exc.add_note(f'Read snapshot cleanup also failed: {cleanup}')
        raise
    else:
        if owned:
            conn.rollback()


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


def schema_contract_faults(conn: Any, contracts: Mapping[str, tuple[str, tuple[str, ...]]], *, skip=None) -> list[str]:
    """Names of the objects whose stored definition differs from its contract, sorted.

    ``contracts`` maps each object to its kind and definition tokens. ``skip``
    takes a name and what the database holds, and answers for objects another
    contract covers.
    """
    present = {row[0]: (row[1], row[2]) for row in conn.execute('SELECT name, type, sql FROM sqlite_master')}
    faults = []
    for name, (kind, expected) in contracts.items():
        if skip is not None and skip(name, present):
            continue
        actual_kind, definition = present.get(name, (None, None))
        try:
            matches = actual_kind == kind and sql_contract_tokens(definition or '') == expected
        except ValueError:
            matches = False
        if not matches:
            faults.append(name)
    return sorted(faults)


def require_database_integrity(conn: Any) -> None:
    """Verify structure and row checks, including on a read-only connection."""
    with read_snapshot(conn):
        rows = tuple(tuple(row) for row in conn.execute("PRAGMA quick_check"))
        if rows != (("ok",),):
            detail = "; ".join(str(tuple(row)[0]) for row in rows[:8]) or "no result"
            raise DatabaseIntegrityError(f"SQLite quick_check failed: {detail}")
        # The bundled engine omits CHECK expressions when loading a read-only
        # database. Its quick_check/integrity_check then silently skip those rules.
        # Evaluate the saved expressions explicitly, with SQLite's own semantics:
        # zero fails; NULL passes. One query per checked table, no payload hydration.
        for table, sql in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL",
        ).fetchall():
            checks = _check_expressions(sql)
            if not checks:
                continue
            name = '"' + table.replace('"', '""') + '"'
            predicate = ' OR '.join(f'NOT ({expression})' for expression in checks)
            if conn.execute(f'SELECT 1 FROM {name} WHERE {predicate} LIMIT 1').fetchone() is not None:
                raise DatabaseIntegrityError(f'SQLite CHECK constraint failed in {table}')


def _check_expressions(sql: str) -> tuple[str, ...]:
    """Extract balanced CHECK bodies without interpreting their SQL expressions."""
    tokens = [match for match in _SQL_TOKEN.finditer(sql)
              if match.lastgroup not in {'space', 'line_comment', 'block_comment'}]
    expressions = []
    cursor = 0
    while cursor < len(tokens):
        token = tokens[cursor]
        cursor += 1
        if token.lastgroup != 'word' or token.group().casefold() != 'check':
            continue
        # A non-ASCII identifier may precede the ASCII suffix matched above.
        if token.start() and (sql[token.start() - 1].isalnum() or sql[token.start() - 1] in '_$'):
            continue
        if cursor == len(tokens) or tokens[cursor].group() != '(':
            continue
        start = tokens[cursor].end()
        depth = 1
        cursor += 1
        while cursor < len(tokens) and depth:
            token = tokens[cursor]
            if token.lastgroup == 'operator':
                depth += (token.group() == '(') - (token.group() == ')')
            cursor += 1
        if depth:
            raise DatabaseIntegrityError('unclosed CHECK expression in the stored schema')
        expressions.append(sql[start:token.start()])
    return tuple(expressions)


def framed(value: bytes) -> bytes:
    """``value`` behind its 8-byte length, so joined fields cannot run together."""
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


def row_digest(row) -> bytes:
    """One row's SHA-256 over its framed, type-tagged values."""
    digest = sha256()
    for value in tuple(row):
        digest.update(framed(_encoded_value(value)))
    return digest.digest()


def _rowset_bytes(rows) -> bytes:
    """A row multiset: its size, then its sorted row digests."""
    row_hashes = sorted(row_digest(row) for row in rows)
    return len(row_hashes).to_bytes(8, "big") + b"".join(row_hashes)


def update_with_rowset(digest, rows) -> None:
    """Add a row multiset to ``digest``."""
    digest.update(_rowset_bytes(rows))


@dataclass(frozen=True)
class DigestView:
    """One digest of a database: the tables it leaves out, and whether it covers schemas."""

    exclude_tables: Collection[str] = ()
    schemas: bool = True


def semantic_database_digests(conn: Any, views: Sequence[DigestView]) -> tuple[str, ...]:
    """Hash several views of one SQLite snapshot, reading each table's rows once.

    Each row is reduced to a fixed-width digest before sorting. Memory use is
    therefore proportional to row count rather than row width, which matters
    for databases containing large text or vector values.
    """
    digests = [sha256() for _view in views]
    tables = conn.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    for table in tables:
        name = str(table[0])
        covering = [(digest, view) for digest, view in zip(digests, views, strict=True)
                    if name not in view.exclude_tables]
        if not covering:
            continue
        schema = str(table[1] or "")
        quoted = '"' + name.replace('"', '""') + '"'
        rowset = _rowset_bytes(conn.execute(f"SELECT * FROM {quoted}"))
        for digest, view in covering:
            digest.update(framed(name.encode("utf-8")))
            if view.schemas:
                digest.update(framed(schema.encode("utf-8")))
            digest.update(rowset)
    return tuple(digest.hexdigest() for digest in digests)


def semantic_database_digest(conn: Any, *, exclude_tables=()) -> str:
    """Hash user-table schemas and row multisets from one SQLite snapshot."""
    return semantic_database_digests(conn, (DigestView(exclude_tables),))[0]


__all__ = [
    "DatabaseIntegrityError",
    "DigestView",
    "framed",
    "require_database_integrity",
    "read_snapshot",
    "row_digest",
    "semantic_database_digest",
    "semantic_database_digests",
    "schema_contract_faults",
    "sql_contract_tokens",
    "update_with_rowset",
]
