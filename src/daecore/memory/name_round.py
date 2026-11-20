"""Which code name check results a read sees, and what a paged read binds them by.

The store keeps one row per name and project, which each check rewrites in
short batches. A project's rows are its current result when they came from
the project's current complete scan in the serving process (``current``);
whether the check over that scan reached its end, so that it reached every
name, is a separate question (``finished``), since a check stopped partway
leaves the rows it reached matching that scan. Every reader of name history
asks here, so these rules have one owner.
"""
from __future__ import annotations

from dataclasses import asdict


class NameRound:
    """One read's view of each enabled project's current check result.

    ``entries`` maps each enabled project to its registry entry, ``policy_hashes`` each to its effective policy
    hash, and ``boot_id`` is the verified serving process. ``index`` is an open index snapshot, or None when no
    index can be read. Each project counts only through its own current complete scan: one that has none leaves
    its names awaiting a check, and no name can be missing everywhere until every project has one.
    """

    def __init__(self, reader, index, *, entries, policy_hashes, boot_id):
        self.reader, self.entries, self.boot_id = reader, entries, boot_id
        self.scans = {}
        # False when the scans could not be read, as distinct from not finished:
        # then no count can be given, and memory reads go on without warnings.
        self.readable = True
        self._markers = self._settled = None
        if index is None or not boot_id or not entries:
            return
        from daecore.storage.database import DB_ERRORS
        from daecore.storage.index.name_inventory import read_scan

        if not index.in_transaction:
            raise ValueError('name support requires an index snapshot')
        for key, entry in entries.items():
            if entry.availability != 'available' or not entry.root_identity:
                continue
            try:
                scan = read_scan(index, key)
            except (OSError, ValueError, *DB_ERRORS):
                # A derived cache failure. Canonical history reads happen
                # later and keep their own error policy.
                self.scans.clear()
                self.readable = False
                return
            if (scan is None or not scan.complete or scan.boot_id != boot_id or scan.coverage_hash is None
                    or scan.policy_hash != policy_hashes.get(key) or scan.root_identity != entry.root_identity):
                continue
            self.scans[key] = scan

    @property
    def complete(self) -> bool:
        """Whether every project has a current complete scan, so a name can be missing everywhere."""
        return bool(self.scans) and len(self.scans) == len(self.entries)

    def markers(self) -> dict:
        """Each enabled project's round marker, read once for this view."""
        if self._markers is None:
            self._markers = round_markers(self.reader, tuple(sorted(self.entries)))
        return self._markers

    def finished(self, key) -> bool:
        """Whether the check over ``key``'s current scan reached its end, so it checked every name it could."""
        marker, scan = self.markers()[key], self.scans[key]
        return (marker.scan_id, marker.finished_at) == (scan.scan_id, scan.finished_at)

    def settled(self) -> bool:
        """Whether the check of every current scan reached its end, so stored names are complete.

        A check that stops partway through a very long new memory has stored
        only the names it reached.
        """
        if self._settled is None:
            self._settled = bool(self.scans) and all(self.finished(key) for key in self.scans)
        return self._settled

    def current(self, rows) -> dict:
        """The rows of ``rows`` (one name's, by project) that came from their project's current scan.

        Both independent snapshots must match the same completed scan: a newer
        partial scan, rebuilt index or lagging canonical commit cannot make the
        preceding observation look current.
        """
        return {key: row for key, scan in self.scans.items()
                if (row := rows.get(key)) is not None and _same_scan(row, scan)}

    def inconclusive(self, key, reference, row, *, recheck_after: float, stored: bool) -> bool:
        """Whether ``key``'s latest finished check reached ``reference`` and could not conclude whether it is there.

        It concluded about the name since the memory was saved and could not
        conclude again, or, the name being stored for this text, the check began after
        the memory was saved and a file being written then could hold it, as
        the round itself decides. A check still writing its results has
        concluded nothing yet.
        """
        scan = self.scans.get(key)
        if scan is None or not self.finished(key):
            return False
        if row is not None and row.checked_start > recheck_after:
            return True
        return (stored and scan.started_at > recheck_after and scan.coverage is not None
                and scan.coverage.unstable_could_hold(None if row is None else row.coverage, reference))

    def facts(self) -> tuple:
        """What a cached or paged read of these results binds: the projects with their roots, their round
        markers, the serving process and the current scans."""
        return (sorted((key, asdict(marker)) for key, marker in self.markers().items()), self.boot_id,
                sorted((key, entry.root_identity) for key, entry in self.entries.items()),
                sorted((key, scan.scan_id, scan.boot_id, scan.coverage_hash, scan.policy_hash, scan.started_at,
                        scan.finished_at) for key, scan in self.scans.items()))


def _same_scan(history, scan) -> bool:
    return (history.checked_basis == 'scan' and history.scan_id == scan.scan_id
            and history.boot_id == scan.boot_id and history.checked_coverage_hash == scan.coverage_hash
            and history.checked_start == scan.started_at and history.checked_finish == scan.finished_at)


def round_markers(reader, workspace_ids) -> dict:
    """Each project's round marker: its paging revision and the last scan a check finished with."""
    return reader.name_observation_markers(workspace_ids)


def markers_binding(markers) -> dict:
    """What a paged read of file matches binds: each selected project's round marker."""
    return {key: asdict(value) for key, value in markers.items()}


def file_evidence_current(observation, marker) -> bool:
    """Whether a project's file observation came from the scan its latest finished check used.

    File filters accept evidence on the scan's identity alone, where name support (``NameRound.current``) also
    requires that scan to be the project's current one in the serving process.
    """
    return observation.scan_id == marker.scan_id


def assertion_targets(reader, record_ids, *, assertion_ids=None) -> dict:
    """The names each assertion's checks stored, by record and assertion."""
    return reader.name_assertion_targets(record_ids, assertion_ids=assertion_ids)


def alias_paths(index, workspace_id):
    """The logical and physical path of every file ``workspace_id``'s current complete scan listed, or None
    when it has no complete scan. Raises what reading the index raises."""
    from daecore.storage.index.name_inventory import inventory_paths, read_scan

    scan = read_scan(index, workspace_id)
    if scan is None or not scan.complete:
        return None
    return inventory_paths(index, scan)


__all__ = ['NameRound', 'alias_paths', 'assertion_targets', 'file_evidence_current', 'markers_binding',
           'round_markers']
