"""One project's file listing: its identity, and the change that turns a stored copy into it."""
from __future__ import annotations

import hashlib
import heapq
import json
from collections.abc import Callable, Generator, Iterable
from contextlib import closing
from dataclasses import dataclass
from itertools import batched
from operator import itemgetter

from daecore.memory.code_references import limits


def _path_bytes(page) -> bytes:
    return json.dumps(page, separators=(',', ':')).encode('ascii')[1:-1]


def ordered_path_digest(values, *, receipts: list[bytes] | None = None) -> str:
    """Hash the original sorted JSON array without keeping the complete listing."""
    checksum = hashlib.sha256(b'[')
    for index, page in enumerate(batched(values, limits.ROUND_BATCH_ROWS if receipts is not None else 256)):
        if index:
            checksum.update(b',')
        data = _path_bytes(page)
        checksum.update(data)
        if receipts is not None:
            receipts.append(hashlib.sha256(data).digest())
    checksum.update(b']')
    return checksum.hexdigest()


class ListingChanged(ValueError):
    """A missing or changed source page must stop the round before its next write."""


type AliasPage = tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class AliasListing:
    """A path map's identity and how to read it again if the store lacks a complete copy."""

    identity: str
    receipts: tuple[bytes, ...]
    reread: Callable[[int], Generator[AliasPage, None, None]]

    @classmethod
    def capture(cls, ordered_pairs: Iterable[tuple[str, str]], reread) -> AliasListing:
        receipts = []
        identity = ordered_path_digest(ordered_pairs, receipts=receipts)
        return cls(identity, tuple(receipts), reread)

    def verified_pages(self):
        """Never stage a different pair under the captured identity, even on a failed round."""
        if not self.receipts:
            return  # Nothing is tracked, so no file was captured although the scan may list some.
        with closing(self.reread(limits.ROUND_BATCH_ROWS)) as pages:
            for receipt in self.receipts:
                page = next(pages, ())
                if not page or hashlib.sha256(_path_bytes(page)).digest() != receipt:
                    raise ListingChanged('the file listing changed before publication')
                yield page
            if next(pages, ()):
                raise ListingChanged('the file listing grew before publication')

    def stored_as(self, workspace_id: str, round_id: int) -> str:
        """The name of a whole copy that round ``round_id`` writes for a project. Never the content's own identity:
        later rounds change the copy in place, and a version that names copies by content must not take it for one."""
        return hashlib.sha256(json.dumps(['listing', workspace_id, round_id, self.identity]).encode('ascii')).hexdigest()


def _differences(stored, current):
    """Walk two listings in path order: each path that differs, with its current pair, or None for one that is gone."""
    earlier = iter(stored)
    old = next(earlier, None)
    for new in current:
        while old is not None and old[0] < new[0]:
            yield old[0], None
            old = next(earlier, None)
        if old is None or old[0] != new[0]:
            yield new[0], new
            continue
        if old[1] != new[1]:
            yield new[0], new
        old = next(earlier, None)
    while old is not None:
        yield old[0], None
        old = next(earlier, None)


@dataclass(frozen=True, slots=True)
class ListingChange:
    """The files that turn a project's stored listing into the one its round checked."""

    alias_map: str
    gone: tuple[str, ...]
    written: tuple[tuple[str, str], ...]

    @classmethod
    def between(cls, alias_map: str, stored, listing: AliasListing, *, limit: int) -> ListingChange | None:
        """Compare two lists in path order; None once more than ``limit`` files differ."""
        gone, written = [], []
        with closing(listing.verified_pages()) as pages:
            for path, pair in _differences(stored, (pair for page in pages for pair in page)):
                if pair is None:
                    gone.append(path)
                else:
                    written.append(pair)
                if len(gone) + len(written) > limit:
                    return None
        return cls(alias_map, tuple(gone), tuple(written))

    def applied(self, stored):
        """The stored files in path order as they will be once this change is made."""
        changed = {*self.gone, *(logical for logical, _physical in self.written)}
        return heapq.merge((pair for pair in stored if pair[0] not in changed), self.written, key=itemgetter(0))


__all__ = ['AliasListing', 'ListingChange', 'ListingChanged', 'ordered_path_digest']
