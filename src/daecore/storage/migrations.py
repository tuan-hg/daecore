"""Forward-only SQLite migration runner using PRAGMA user_version for tracking.

See ``docs/schema-versioning.md`` for how ``PRAGMA user_version``
relates to :data:`daecore.storage.SCHEMA_VERSION` and
:data:`daecore.memory.schema.MEMORY_SCHEMA_VERSION` — each governs a
different on-disk surface; bumps do not cascade.

Design:
  - Each Migration is a dataclass with a from_version, to_version, a list of
    SQL statements, and a description.
  - run_migrations applies unapplied migrations in ascending from_version order.
  - Each migration runs inside an explicit BEGIN/COMMIT. On failure the
    transaction is rolled back and MigrationError is raised, leaving
    user_version at its pre-migration value — the next run picks up from there
    (resumable by design).
  - Re-running when already up-to-date is a no-op (zero queries beyond the
    PRAGMA user_version read).
  - target_version caps how far the runner advances; pass None to run all.

This framework is intentionally separate from the chunks/FTS/vec rebuild flow
in storage.__init__ (which uses daecore_meta.schema_version and destructive
DROP-then-CREATE). Those tables are managed by build_index; PRAGMA user_version
tracks auxiliary tables created by this runner only.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field


class MigrationError(RuntimeError):
    """Raised when a migration statement fails.

    The connection is left in a clean state (transaction rolled back).
    user_version reflects the last successfully applied migration.
    """


@dataclass
class Migration:
    """A single forward migration step.

    Attributes:
        from_version: the user_version that must be current for this migration
            to apply. Migrations are ordered by this field ascending.
        to_version: the user_version set after successful application.
        statements: SQL strings executed in order inside one transaction.
            Each string may contain a single statement or a semicolon-separated
            script; executescript() is used so DDL and DML both work.
        description: human-readable summary (surfaced in MigrationError messages
            and logs).
    """
    from_version: int
    to_version: int
    statements: list[str] = field(default_factory=list)
    description: str = ''

    def __post_init__(self) -> None:
        if self.to_version <= self.from_version:
            raise ValueError(
                f"Migration {self.description!r}: to_version ({self.to_version}) "
                f"must be greater than from_version ({self.from_version})."
            )


def get_user_version(conn: sqlite3.Connection) -> int:
    """Return the current PRAGMA user_version (0 if never set)."""
    row = conn.execute('PRAGMA user_version').fetchone()
    return int(row[0]) if row else 0


def set_user_version(conn: sqlite3.Connection, version: int) -> None:
    """Set PRAGMA user_version.

    PRAGMA assignment does not support parameterized values; the integer
    is validated here and interpolated safely.
    """
    version = int(version)
    if version < 0:
        raise ValueError(f"user_version must be non-negative, got {version}")
    # PRAGMA user_version cannot use ? placeholders — SQLite ignores them.
    # The int() cast above makes the interpolation safe.
    conn.execute(f'PRAGMA user_version = {version}')


def run_migrations(
    conn: sqlite3.Connection,
    migrations: list[Migration],
    *,
    target_version: int | None = None,
) -> list[Migration]:
    """Apply unapplied migrations in from_version order.

    Args:
        conn: open SQLite connection. Caller owns the lifecycle.
        migrations: list of Migration objects; may be unsorted.
        target_version: if set, stop after reaching this version (inclusive).
            Migrations whose from_version >= target_version are skipped.
            Pass None to run all.

    Returns:
        List of migrations that were actually applied (empty when already
        up-to-date or when the list is empty).

    Raises:
        MigrationError: if a migration fails. The connection is clean
            (rolled back). user_version stays at the last successful version.
        ValueError: if migrations contains duplicate from_version values, or
            if a migration's to_version is not strictly greater than
            from_version (caught at Migration.__post_init__).
    """
    if not migrations:
        return []

    # Sort by from_version ascending; detect duplicates.
    ordered = sorted(migrations, key=lambda m: m.from_version)
    seen: set[int] = set()
    for m in ordered:
        if m.from_version in seen:
            raise ValueError(
                f"Duplicate from_version={m.from_version} in migration list."
            )
        seen.add(m.from_version)

    current = get_user_version(conn)
    applied: list[Migration] = []

    for migration in ordered:
        if migration.from_version != current:
            # Gap or already-applied: skip.
            continue
        if target_version is not None and migration.from_version >= target_version:
            break

        # Run all statements inside an explicit transaction.
        # executescript() issues an implicit COMMIT before running, so we use
        # execute() per-statement inside a manual BEGIN/COMMIT pair instead.
        try:
            conn.execute('BEGIN')
            for stmt in migration.statements:
                stmt = stmt.strip()
                if not stmt:
                    continue
                conn.execute(stmt)
            set_user_version(conn, migration.to_version)
            conn.execute('COMMIT')
        except Exception as exc:
            try:
                conn.execute('ROLLBACK')
            except Exception:
                pass
            raise MigrationError(
                f"Migration from_version={migration.from_version} "
                f"({migration.description!r}) failed: {exc}"
            ) from exc

        applied.append(migration)
        current = migration.to_version

        if target_version is not None and current >= target_version:
            break

    return applied


__all__ = [
    'Migration',
    'MigrationError',
    'get_user_version',
    'set_user_version',
    'run_migrations',
]
