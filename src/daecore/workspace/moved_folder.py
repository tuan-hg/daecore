"""Whether an unregistered folder is a registered workspace's own folder, moved."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path

from daecore.workspace.reattach import Likeness


def moved_workspace(registry, root: Path) -> tuple[str, Likeness | None] | None:
    """The workspace whose folder is now at ``root``, an unregistered folder, by ID.

    It comes alone when the filesystem proves that this is the same folder. It comes with a ``Likeness`` when its folder
    is gone and this one holds at least half of its recorded files, which a person has to confirm: a copy or a fresh
    clone looks the same. None when no workspace fits. Only names and sizes in ``root`` are compared, and the other folders are
    looked at behind the probes' deadline, so an unplugged drive cannot hold up ``add``.
    """
    from daecore.workspace.filesystem import root_identity
    from daecore.workspace.identity import root_key
    from daecore.workspace.probes import probe_workspaces

    # A removal the person asked for stands. One that only a missing folder started does not.
    entries = [entry for entry in registry.workspaces if entry.availability != 'removing' or entry.missing_since]
    alike = _alike([entry for entry in entries if not entry.disabled], root)
    identity = root_identity(root)
    samples = probe_workspaces([entry for entry in entries
                                if entry.workspace_id in alike or entry.root_identity == identity])
    present = {key: root_key(sample.path) for key, sample in samples.items() if sample.state == 'present'}
    for key, found_at in present.items():
        if found_at == root_key(root):
            return key, None
    # A workspace whose own folder is still there has not moved, so this one is a copy.
    gone = [(key, likeness) for key, likeness in alike.items() if key not in present]
    return max(gone, key=lambda item: item[1].found, default=None)


def _alike(entries, root: Path) -> dict[str, Likeness]:
    """The workspaces at least half of whose recorded files are in ``root``, by ID."""
    from daecore.config import load_config
    from daecore.storage.index import connections, file_ledger

    alike = {}
    try:
        with closing(connections.open_db_readonly(load_config().index_path, require_current_schema=True,
                                                  allow_wal=True, metadata_only=True)) as conn:
            for entry in entries:
                # An empty file looks like any other.
                files = [(row.source_path, row.observed_size) for row in file_ledger.iter_files(conn, entry.workspace_id)
                         if row.observed_size]
                if likeness := _likeness(files, root):
                    alike[entry.workspace_id] = likeness
    except Exception:  # noqa: BLE001 - without an index to compare with, this is a folder like any other
        return {}
    return alike


def _likeness(files: list[tuple[str, int]], root: Path) -> Likeness | None:
    # A few files are enough to rule out an unrelated folder.
    few = files[::max(1, len(files) // 100)]
    if not files or 4 * _here(few, root) < len(few):
        return None
    found = _here(files, root)
    return Likeness(found, len(files)) if 2 * found >= len(files) else None


def _here(files: list[tuple[str, int]], root: Path) -> int:
    def held(path: str, size: int) -> bool:
        try:
            return (root / path).stat().st_size == size
        except OSError:
            return False

    return sum(held(*file) for file in files)


__all__ = ['moved_workspace']
