"""Decide which stored memory each passage of an agent-memory file is."""
from __future__ import annotations

import hashlib
from collections import Counter, deque
from collections.abc import Callable, Iterable
from typing import Any

from daecore.evidence_identity import EvidenceKind, derive
from daecore.memory.canonical.imported_file_schema import ImportedFile
from daecore.memory.native_import.contracts import FileTarget, NativeMemoryChunk
from daecore.memory.records.origin_rights import IMPORTED_SOURCE_UID_KEY, mirrored_header_length

# A stored or parsed passage as its heading lines and its own words.
type _Passage = tuple[str, str]


def assign_native_identities(
    target: FileTarget,
    chunks: list[NativeMemoryChunk],
    prior: list[Any],
    imported: ImportedFile | None = None,
) -> dict[int, tuple[str, str]]:
    """Decide which stored mirror each parsed passage IS, for the whole file before anything writes.

    The stored mirrors are the file's members: its accepted version's passages
    in file order, and the mirrors without a place, which left the file or lost
    their places when the version stopped holding, and await withdrawal. A file
    never read has none. A passage is its heading lines (the headings above it)
    and its own words. Strongest evidence first:

    * the same heading lines and words as a member: the passage stood still, or moved with its section; copies of one
      passage keep their identities in file order, as many as both versions hold;
    * the same heading lines and words as one mirror awaiting withdrawal, and found once among the passages left:
      the passage returned before its removal was confirmed;
    * the same own heading and words as a member, found once in each whole version: a heading above it was renamed;
    * the same words, found once in each whole version: the passage moved, or its own heading was renamed;
    * the same heading lines, holding one unclaimed member and one unclaimed passage: its words were edited in place;
      a passage without a heading has no such evidence, short of a file that holds one passage in both versions.

    Where nothing decides, a fresh identity beats moving a note by guesswork: anything left mints one, and anything
    stored and unclaimed falls to the ordinary withdrawal path. A withdrawn mirror is deleted, so the same words
    returning mint the identity they had; the notes and history of the deleted mirror do not come back with it.
    """
    members, pending = _members_and_pending(prior, imported)
    matched = _matched_records(members, pending, chunks)
    assigned = {
        chunks[index].index: (record.id, str((record.metadata or {}).get(IMPORTED_SOURCE_UID_KEY) or ''))
        for index, record in matched.items()
    }
    taken = {record.id for record in prior}
    minted: dict[str, int] = {}
    for index, chunk in enumerate(chunks):
        if index in matched:
            continue
        occurrence, identity = _mint(target, chunk, minted.get(chunk.chunk_hash, 0), taken)
        minted[chunk.chunk_hash] = occurrence + 1
        taken.add(identity[0])
        assigned[chunk.index] = identity
    return assigned


def _members_and_pending(prior: list[Any], imported: ImportedFile | None) -> tuple[list[Any], list[Any]]:
    if imported is None:
        return [], []
    stored = {record.id: record for record in prior}
    return ([stored[member.record_id] for member in imported.members],
            sorted((stored[record_id] for record_id in imported.awaiting), key=lambda record: record.id))


def _matched_records(members: list[Any], pending: list[Any], chunks: list[NativeMemoryChunk]) -> dict[int, Any]:
    """The stored record of each passage the evidence decides, by the passage's position."""
    matching = _Matching(
        [_stored_passage(record) for record in members],
        [_passage_key(chunk.content, chunk.header_length) for chunk in chunks],
        [_stored_passage(record) for record in pending],
    )
    matching.run()
    return {
        **{index: members[held] for index, held in matching.matched.items()},
        **{index: pending[held] for index, held in matching.returned.items()},
    }


def _mint(
    target: FileTarget, chunk: NativeMemoryChunk, occurrence: int, taken: set[str],
) -> tuple[int, tuple[str, str]]:
    """The first free identity for a passage, as its record id and source uid, with the occurrence that gave it."""
    while True:
        uid = _native_source_uid(target, chunk, occurrence)
        record_id = derive(EvidenceKind.IMPORTED, uid)
        if record_id not in taken:
            return occurrence, (record_id, uid)
        occurrence += 1


def _native_source_uid(target: FileTarget, chunk: NativeMemoryChunk, occurrence: int) -> str:
    """Mint one mirror's source identity from the words it holds.

    Position does not decide it, so renaming a heading or inserting a paragraph
    leaves the identity of unchanged text alone. ``occurrence`` separates the
    rare file that repeats a passage verbatim. This mints and never re-derives:
    once a mirror exists, :func:`assign_native_identities` matches it against
    stored state, and the minted key stays on the record as proof.
    """
    key = f'{target.source.consent_key}\n{target.relative_path}\n{chunk.chunk_hash}\n{occurrence}'
    return 'native:' + hashlib.sha256(key.encode('utf-8')).hexdigest()[:32]


class _Matching:
    """Pair a file's passages with its stored ones, all by position in their lists.

    ``matched`` maps a new passage to a member and ``returned`` one to a mirror awaiting withdrawal.
    """

    def __init__(self, old: list[_Passage], new: list[_Passage], pending: list[_Passage]) -> None:
        self.old = old
        self.new = new
        self.pending = pending
        self.matched: dict[int, int] = {}
        self.returned: dict[int, int] = {}
        self._claimed: set[int] = set()

    def run(self) -> None:
        """Weigh the evidence in the order :func:`assign_native_identities` gives it."""
        self._unmoved()
        self._came_back()
        self._unique_in_both(_own_heading_and_words)
        self._unique_in_both(_words)
        self._edited_in_place()
        if len(self.old) == len(self.new) == 1 and not self.matched and not self.returned:
            self._pair(0, 0)

    def _pair(self, index: int, held: int) -> None:
        self.matched[index] = held
        self._claimed.add(held)

    def _left(self) -> list[tuple[int, _Passage]]:
        """The new passages no evidence has decided yet."""
        return [(index, passage) for index, passage in enumerate(self.new)
                if index not in self.matched and index not in self.returned]

    def _unmoved(self) -> None:
        copies: dict[_Passage, deque[int]] = {}
        for held, passage in enumerate(self.old):
            copies.setdefault(passage, deque()).append(held)
        for index, passage in enumerate(self.new):
            if held_copies := copies.get(passage):
                self._pair(index, held_copies.popleft())

    def _came_back(self) -> None:
        left = self._left()
        copies = Counter(passage for _index, passage in left)
        waiting = _unique_positions(self.pending, lambda passage: passage)
        self.returned.update(
            (index, waiting[passage]) for index, passage in left if passage in waiting and copies[passage] == 1)

    def _unique_in_both(self, key_of: Callable[[_Passage], Any]) -> None:
        # Unique in each whole version, not merely among what is left: a key two stored passages share proves neither.
        stored = _unique_positions(self.old, key_of)
        left = {index for index, _passage in self._left()}
        for key, index in _unique_positions(self.new, key_of).items():
            held = stored.get(key)
            if index in left and held is not None and held not in self._claimed:
                self._pair(index, held)

    def _edited_in_place(self) -> None:
        stored = _by_heading_lines(
            (held, passage) for held, passage in enumerate(self.old) if held not in self._claimed)
        for lines, found in _by_heading_lines(self._left()).items():
            held = stored.get(lines, [])
            if len(found) == len(held) == 1:
                self._pair(found[0], held[0])


def _unique_positions(passages: list[_Passage], key_of: Callable[[_Passage], Any]) -> dict[Any, int]:
    """Where each key that only one of ``passages`` has is found."""
    counts = Counter(key_of(passage) for passage in passages)
    return {key: position for position, passage in enumerate(passages) if counts[key := key_of(passage)] == 1}


def _by_heading_lines(passages: Iterable[tuple[int, _Passage]]) -> dict[str, list[int]]:
    grouped: dict[str, list[int]] = {}
    for position, (lines, _own) in passages:
        if lines:
            grouped.setdefault(lines, []).append(position)
    return grouped


def _own_heading_and_words(passage: _Passage) -> _Passage:
    return passage[0].rpartition('\n\n')[2], passage[1]


def _words(passage: _Passage) -> str:
    return passage[1]


def _stored_passage(record: Any) -> _Passage:
    return _passage_key(record.content, mirrored_header_length(record))


def _passage_key(content: str, header_length: int) -> _Passage:
    """A passage from the boundary the parser recorded between its heading lines and its own words."""
    return content[:max(header_length - 2, 0)], content[header_length:]
