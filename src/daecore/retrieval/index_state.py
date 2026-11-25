"""Observe existing search state before a build can replace it."""
from pathlib import Path

from daecore import file_probe


def derived_index_artifacts_exist(config) -> bool:
    value = getattr(config, "index_path", None)
    if value is None:
        return False
    from daecore.storage.index.pointer import generation_activation_marker, pointer_path

    base = Path(value)
    fixed = (
        base,
        Path(str(base) + "-wal"),
        Path(str(base) + "-shm"),
        pointer_path(base),
        generation_activation_marker(base),
    )
    if any(file_probe.path_exists(path) for path in fixed):
        return True
    return any(file_probe.path_is_file(path) for path in file_probe.path_glob(base.parent, base.name + ".gen-*"))


def memory_only_index_exists(config) -> bool:
    """Prove an existing shared index has no corpus rows and no file rows.

    A memory projection can exist before the first corpus workspace is
    absorbed.  ``refresh --all`` is the migration owner for that index too,
    but an absent registry must never authorize deleting corpus rows whose
    registry was lost.  Read the served generation without mutation and fail
    closed on every unreadable or ambiguous state.
    """
    from daecore.storage.index import connections, pointer
    from daecore.storage.index import generations as gens

    try:
        if not gens.index_exists(config.index_path):
            return False
        conn = connections.open_db_readonly(
            pointer.resolve_index_path(config.index_path),
            allow_wal=True,
        )
        try:
            corpus_row = conn.execute(
                "SELECT 1 FROM chunks WHERE memory_id IS NULL LIMIT 1"
            ).fetchone()
            if corpus_row is None:
                corpus_row = conn.execute(
                    'SELECT 1 FROM chunk_parents WHERE memory_id IS NULL LIMIT 1'
                ).fetchone()
            if corpus_row is None:
                # A workspace whose files all wait or are left out stores no passages, but holds file rows.
                corpus_row = conn.execute('SELECT 1 FROM ledger_files LIMIT 1').fetchone()
        finally:
            conn.close()
    except Exception:  # noqa: BLE001 - uncertainty must preserve the refusal
        return False
    return corpus_row is None
