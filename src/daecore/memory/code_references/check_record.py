"""The record an hourly check leaves in the daemon log, and the reasons it can give."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar

# A round wrote nothing for a name it set out to check: the memory was saved again, or its text or instance
# changed, while it ran. An erasure, or a rewrite that removes names already stored, stops the round instead.
CHANGED = 'changed'
# A finished round's counts for each project it checked: the names it set out to check there, then each way it
# treated them.
TALLY_KEYS = ('eligible', 'concluded', 'unstable', 'out_of_view', 'awaiting', CHANGED)


class UncheckedReason(StrEnum):
    """Why a round could not check an enabled workspace."""

    REGISTRY_CHANGED = 'registry_changed'
    WORKSPACE_UNAVAILABLE = 'workspace_unavailable'
    NOT_SCANNED = 'not_scanned'
    SCAN_INCOMPLETE = 'scan_incomplete'
    SCAN_FROM_EARLIER_START = 'scan_from_earlier_start'
    POLICY_CHANGED = 'policy_changed'
    ROOT_CHANGED = 'root_changed'
    SCAN_REPLACED = 'scan_replaced'
    INVENTORY_UNREADABLE = 'inventory_unreadable'
    # The project's scan began before the latest check its stored rows record, as after the clock was set
    # back; its rows keep their order of dates by waiting until the clock passes that check.
    CLOCK_SET_BACK = 'clock_set_back'


class UnfinishedReason(StrEnum):
    """Why a round ended without publishing."""

    INDEX_UNAVAILABLE = 'index_unavailable'
    MUST_RUN_AGAIN = 'must_run_again'  # the registry, a policy or the index changed, or the store was busy
    CANCELLED = 'cancelled'  # a stop, an update or an index rebuild
    FAILED = 'failed'
    # Its results did not match the names it set out to check: a defect, so it published nothing.
    UNACCOUNTED = 'unaccounted'


# What a record can carry beside its kind and reason: a finished one, and an unfinished one by its reason.
_FINISHED_PARTS = frozenset({'workspaces', 'unchecked', 'stuck'})
_UNFINISHED_PARTS = {
    UnfinishedReason.MUST_RUN_AGAIN: frozenset({'unchecked'}),
    UnfinishedReason.FAILED: frozenset({'detail'}),
    UnfinishedReason.UNACCOUNTED: frozenset({'missing', 'unexpected'}),
}
_PARTS = _FINISHED_PARTS.union(*_UNFINISHED_PARTS.values())


@dataclass(frozen=True, slots=True)
class CheckRecord:
    """The one record a round leaves in the daemon's log when it ends. The round writes it with ``checked`` or
    ``unfinished`` and Doctor reads it with ``parse``, which accepts the shapes those can write and no record whose
    parts contradict each other; a zero count written out is the only difference it lets through.

    A finished round names each project it checked, with its counts, and each enabled project it could not
    check, with the reason, and counts per project the names a file being written blocked through
    ``UNSTABLE_LIMIT`` published checks in a row (``stuck``); an unfinished one names its reason and, when it
    must run again, the projects it could not check. A failed round's ``detail`` names the error; an unaccounted one
    counts the results missing and those it did not expect.
    """

    finished: bool
    workspaces: Mapping[str, Mapping[str, int]] = field(default_factory=dict)
    unchecked: Mapping[str, tuple[UncheckedReason, str | None]] = field(default_factory=dict)
    reason: UnfinishedReason | None = None
    detail: str | None = None
    missing: int = 0
    unexpected: int = 0
    stuck: Mapping[str, int] = field(default_factory=dict)

    FINISHED: ClassVar[str] = 'code_references.round_checked'
    UNFINISHED: ClassVar[str] = 'code_references.round_unfinished'

    def __post_init__(self) -> None:
        # No caller can make a record that contradicts itself, so none is ever written.
        carried = {part for part in _PARTS if getattr(self, part) not in (None, 0, {})}
        if not (self._finished_agrees(carried) if self.finished else self._unfinished_agrees(carried)):
            raise ValueError('a finished check names no end reason, no workspace both checked and not, and blocked names '
                             'only in a workspace it names' if self.finished else
                             'an unfinished check names only its reason, a failure its error, a rerun the workspaces it '
                             'could not check, and an unaccounted one what it missed')

    def _finished_agrees(self, carried) -> bool:
        if self.reason is not None or not carried <= _FINISHED_PARTS or self.workspaces.keys() & self.unchecked.keys():
            return False
        return self.stuck.keys() <= self.workspaces.keys() | self.unchecked.keys()

    def _unfinished_agrees(self, carried) -> bool:
        if self.reason is None or not carried <= _UNFINISHED_PARTS.get(self.reason, frozenset()):
            return False
        return bool(carried) or self.reason is not UnfinishedReason.UNACCOUNTED

    @classmethod
    def checked(cls, counts, unchecked, stuck=None) -> CheckRecord:
        """A finished round: ``counts`` maps each project it checked to its counts (``TALLY_KEYS``),
        ``unchecked`` holds ``(workspace_id, reason, detail)`` for each project it could not check, and ``stuck``
        maps a project to its names blocked through ``UNSTABLE_LIMIT`` checks in a row."""
        return cls(True, workspaces={key: {name: value for name, value in value.items() if value or name == 'eligible'}
                                     for key, value in sorted(counts.items())},
                   unchecked=_why_unchecked(unchecked),
                   stuck={key: value for key, value in sorted((stuck or {}).items()) if value})

    @classmethod
    def unfinished(cls, reason: UnfinishedReason, *, detail: str | None = None, unchecked=(), missing: int = 0,
                   unexpected: int = 0) -> CheckRecord:
        return cls(False, unchecked=_why_unchecked(unchecked), reason=UnfinishedReason(reason), detail=detail or None,
                   missing=missing, unexpected=unexpected)

    @property
    def kind(self) -> str:
        return self.FINISHED if self.finished else self.UNFINISHED

    @property
    def miscounted(self) -> bool:
        """Whether the round's results did not match the names it set out to check."""
        return self.reason is UnfinishedReason.UNACCOUNTED

    @property
    def level(self) -> str:
        """A warning when the round miscounted, could not check a workspace, or failed."""
        return 'warn' if self.miscounted or self.unchecked or self.reason is UnfinishedReason.FAILED else 'info'

    def fields(self) -> dict:
        """The record's fields as the daemon's log stores them."""
        unchecked = {workspace_id: {'reason': str(reason), **({'detail': detail} if detail else {})}
                     for workspace_id, (reason, detail) in sorted(self.unchecked.items())}
        if self.finished:
            return {'workspaces': {key: dict(counts) for key, counts in self.workspaces.items()},
                    'unchecked': unchecked, 'stuck_unstable': dict(self.stuck)}
        return {'reason': str(self.reason), **({'detail': self.detail} if self.detail else {}),
                **({'unchecked': unchecked} if self.reason is UnfinishedReason.MUST_RUN_AGAIN else {}),
                **({'missing': self.missing, 'unexpected': self.unexpected}
                   if self.reason is UnfinishedReason.UNACCOUNTED else {})}

    @classmethod
    def parse(cls, kind: str, row: Mapping) -> CheckRecord:
        """The record a log row of ``kind`` holds; ValueError for any shape ``fields`` cannot write."""
        if kind == cls.FINISHED:
            return cls._parse_finished(row)
        if kind == cls.UNFINISHED:
            return cls._parse_unfinished(row)
        raise ValueError(f'{kind!r} is not a code reference check record')

    @classmethod
    def _parse_finished(cls, row: Mapping) -> CheckRecord:
        workspaces, stuck, unchecked = row.get('workspaces'), row.get('stuck_unstable'), _parse_unchecked(row.get('unchecked'))
        if row.keys() & {'reason', 'detail', 'missing', 'unexpected'} or not _counts(stuck):
            raise _unreadable()
        if not isinstance(workspaces, dict) or not all(map(_tally, workspaces.values())):
            raise _unreadable()
        if not stuck.keys() <= workspaces.keys() | unchecked.keys():
            raise _unreadable()
        return cls(True, workspaces=workspaces, unchecked=unchecked,
                   stuck={key: value for key, value in stuck.items() if value})

    @classmethod
    def _parse_unfinished(cls, row: Mapping) -> CheckRecord:
        reason = _reason(UnfinishedReason, row)
        parts = _UNFINISHED_PARTS.get(reason, frozenset())
        # A failure can go without its error's name; every other part is written whenever its reason carries it.
        always = {'workspaces', 'unchecked', 'missing', 'unexpected'}
        if row.keys() & always != parts & always:
            raise _unreadable()
        counts = {part: row[part] for part in parts & {'missing', 'unexpected'}}
        if not _counts(counts):
            raise _unreadable()
        unchecked = _parse_unchecked(row['unchecked']) if 'unchecked' in parts else {}
        return cls(False, unchecked=unchecked, reason=reason, detail=row.get('detail'), **counts)


def _unreadable() -> ValueError:
    return ValueError('a code reference check left a record that cannot be read')


def _why_unchecked(unchecked) -> dict[str, tuple[UncheckedReason, str | None]]:
    return {workspace_id: (UncheckedReason(reason), detail or None) for workspace_id, reason, detail in unchecked}


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _counts(value: object) -> bool:
    return isinstance(value, dict) and all(map(_count, value.values()))


def _tally(counts: object) -> bool:
    return _counts(counts) and 'eligible' in counts and counts.keys() <= set(TALLY_KEYS)


def _reason(reasons: type[StrEnum], fields: Mapping):
    """The reason ``fields`` gives, one of ``reasons``, with no error name or a non-empty one, as a record is written."""
    reason, detail = fields.get('reason'), fields.get('detail', 'none given')
    if not isinstance(reason, str) or not isinstance(detail, str) or not detail:
        raise _unreadable()
    return reasons(reason)


def _parse_unchecked(value: object) -> dict[str, tuple[UncheckedReason, str | None]]:
    if not isinstance(value, dict):
        raise _unreadable()
    return {workspace_id: _parse_why(why) for workspace_id, why in value.items()}


def _parse_why(why: object) -> tuple[UncheckedReason, str | None]:
    if not isinstance(why, dict) or not why.keys() <= {'reason', 'detail'}:
        raise _unreadable()
    return _reason(UncheckedReason, why), why.get('detail')


__all__ = ['CHANGED', 'CheckRecord', 'TALLY_KEYS', 'UncheckedReason', 'UnfinishedReason']
