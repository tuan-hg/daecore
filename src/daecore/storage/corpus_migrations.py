"""In-place forward migrations for the chunks corpus schema.

The chunks/FTS/vec corpus is versioned by the ``daecore_meta.schema_version``
string (see :data:`daecore.storage.SCHEMA_VERSION`). Historically any drift
between the on-disk version and the running code forced the destructive
DROP-then-CREATE rebuild in :func:`daecore.storage.init_schema`, which discards
every chunk and forces a full re-embed on the next refresh.

A MINOR (decimal) bump under the versioning convention only renames or relabels
within the same table shape — the embeddings are unchanged. For those bumps a
registered migration here rewrites the existing index in place (ALTER / UPDATE /
index swap) and advances ``schema_version``, so the upgrade costs milliseconds
instead of a corpus-wide re-embed. A MAJOR (integer) structural bump has no
registered path and falls back to the rebuild — the caller asks for a path and
rebuilds when none exists.

This is the float-``schema_version`` sibling of the PRAGMA ``user_version``
runner in :mod:`daecore.storage.migrations`; the two track different on-disk
surfaces (chunks corpus vs. auxiliary tables) and do not interact. The
transactional discipline is the same: each step runs inside an explicit
BEGIN/COMMIT, the version advances atomically with the DDL, and a failed step
rolls back leaving the recorded version where it was (resumable).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from daecore.storage.migrations import MigrationError


class NoMigrationPathError(RuntimeError):
    """No registered in-place path reaches the target schema version.

    Raised (not returned) so a caller cannot silently treat "must rebuild" as
    "migrated". The connection is untouched; the caller falls back to a full
    rebuild.
    """


@dataclass
class CorpusMigration:
    """One in-place corpus-schema migration step.

    Attributes:
        from_version: the ``daecore_meta.schema_version`` string this step
            applies to. Steps chain by matching ``to_version`` -> ``from_version``.
        to_version: the ``schema_version`` recorded after this step succeeds.
        statements: SQL executed in order inside one transaction. Each must be a
            single statement (executed via ``Connection.execute``); embeddings
            (the ``vec_chunks`` table) must be preserved — a step that re-embeds
            belongs in the rebuild path, not here.
        description: human-readable summary (surfaced in logs / CLI output).
    """

    from_version: str
    to_version: str
    statements: list[str] = field(default_factory=list)
    description: str = ""


# Registry of in-place corpus migrations. Keyed (implicitly) by ``from_version``;
# a path is the unique chain whose first step matches the on-disk version and
# whose last step reaches the target. Keep these data-only — no embedding work.
#
# Note on integer bumps: the versioning convention labels structural changes
# with an integer and defaults them to a rebuild, but a *nullable* ADD COLUMN is
# the one structural change that needs no re-embed (existing rows take NULL,
# vec_chunks is untouched). Registering such a path here serves the convention's
# intent — avoid needless re-embeds — without violating it: the rebuild remains
# the default whenever no path is registered.
_CORPUS_MIGRATIONS: list[CorpusMigration] = [
    CorpusMigration(
        from_version="12",
        to_version="13.1",
        statements=[
            # v12 predates the scope column; it has every 13.1 column except
            # workspace_id, so a single nullable ADD COLUMN reaches the 13.1
            # shape directly (skipping the intermediate proj- id that v13 used).
            # NULL is the correct value: a v12 index is single-repo, and
            # single-repo / legacy rows carry NULL workspace_id by design.
            "ALTER TABLE chunks ADD COLUMN workspace_id TEXT",
            "CREATE INDEX IF NOT EXISTS idx_chunks_workspace_id "
            "ON chunks(workspace_id) WHERE workspace_id IS NOT NULL",
        ],
        description="add nullable workspace_id scope column (single-repo v12 index)",
    ),
    CorpusMigration(
        from_version="13",
        to_version="13.1",
        statements=[
            # The id-prefix changed proj- -> ws- with identical hash material,
            # so the base32 body is byte-stable: a substring swap (proj- is 5
            # chars) is exact and needs no re-derivation from workspace roots.
            "ALTER TABLE chunks RENAME COLUMN project_id TO workspace_id",
            "UPDATE chunks SET workspace_id = 'ws-' || substr(workspace_id, 6) "
            "WHERE workspace_id LIKE 'proj-%'",
            "DROP INDEX IF EXISTS idx_chunks_project_id",
            "CREATE INDEX IF NOT EXISTS idx_chunks_workspace_id "
            "ON chunks(workspace_id) WHERE workspace_id IS NOT NULL",
        ],
        description="project_id -> workspace_id column + ws- id prefix",
    ),
]


def _plan_path(
    current: str,
    target: str,
    migrations: list[CorpusMigration],
) -> list[CorpusMigration]:
    """Resolve the unique chain of steps from ``current`` to ``target``.

    Returns [] when already at target. Raises NoMigrationPathError when the
    chain cannot be completed (a missing or branching step). Branching is a
    registry bug, not a runtime state, so it fails loud here.
    """
    if current == target:
        return []
    by_from: dict[str, list[CorpusMigration]] = {}
    for m in migrations:
        by_from.setdefault(m.from_version, []).append(m)

    path: list[CorpusMigration] = []
    seen: set[str] = set()
    cursor = current
    while cursor != target:
        steps = by_from.get(cursor)
        if not steps:
            raise NoMigrationPathError(
                f"no in-place migration from schema v{cursor or 'pre-versioned'} "
                f"toward v{target}"
            )
        if len(steps) > 1:
            raise NoMigrationPathError(
                f"ambiguous migration registry: {len(steps)} steps leave "
                f"v{cursor} (expected exactly one)"
            )
        step = steps[0]
        if cursor in seen:  # defensive: a cycle in the registry
            raise NoMigrationPathError(
                f"cyclic migration registry detected at v{cursor}"
            )
        seen.add(cursor)
        path.append(step)
        cursor = step.to_version
    return path


def migrate_corpus_schema(
    conn: sqlite3.Connection,
    *,
    target: str | None = None,
    migrations: list[CorpusMigration] | None = None,
) -> list[CorpusMigration]:
    """Bring the corpus schema from its on-disk version up to ``target`` in place.

    Args:
        conn: open index connection (own its lifecycle). Open it through
            :func:`daecore.storage.open_db` so encryption / PRAGMAs match every
            other reader.
        target: schema_version to reach; defaults to ``str(SCHEMA_VERSION)``.
        migrations: registry override (tests); defaults to ``_CORPUS_MIGRATIONS``.

    Returns:
        The steps applied (empty when already at target — a true no-op).

    Raises:
        NoMigrationPathError: no in-place chain reaches ``target``; the caller
            must rebuild. The connection is untouched.
        MigrationError: a step's SQL failed; the step is rolled back and the
            recorded ``schema_version`` stays at the last success.
    """
    from daecore.storage import SCHEMA_VERSION, get_meta, set_meta

    if target is None:
        target = str(SCHEMA_VERSION)
    if migrations is None:
        migrations = _CORPUS_MIGRATIONS

    current = get_meta(conn, "schema_version") or ""
    path = _plan_path(current, target, migrations)
    if not path:
        return []

    applied: list[CorpusMigration] = []
    for step in path:
        try:
            conn.execute("BEGIN")
            for stmt in step.statements:
                stmt = stmt.strip()
                if stmt:
                    conn.execute(stmt)
            # The version advances atomically with the DDL so an interrupted
            # process never leaves the data shape and the recorded version out
            # of sync.
            set_meta(conn, "schema_version", step.to_version)
            conn.execute("COMMIT")
        except Exception as exc:  # noqa: BLE001 — re-raised as MigrationError
            try:
                conn.execute("ROLLBACK")
            except Exception:
                pass
            raise MigrationError(
                f"corpus migration v{step.from_version} -> v{step.to_version} "
                f"({step.description!r}) failed: {exc}"
            ) from exc
        applied.append(step)
    return applied


__all__ = [
    "CorpusMigration",
    "NoMigrationPathError",
    "migrate_corpus_schema",
]
