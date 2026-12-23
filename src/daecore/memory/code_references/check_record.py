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
        if self.finished:
            if (self.reason is not None or self.detail is not None or self.missing or self.unexpected
                    or self.workspaces.keys() & self.unchecked.keys()
                    or not self.stuck.keys() <= self.workspaces.keys() | self.unchecked.keys()):
                raise ValueError('a finished check names no end reason, no workspace both checked and not, and '
                                 'blocked names only in a workspace it names')
        elif (self.workspaces or self.stuck or self.reason is None
              or (self.unchecked and self.reason is not UnfinishedReason.MUST_RUN_AGAIN)
              or (self.detail is not None and self.reason is not UnfinishedReason.FAILED)
              or ((self.missing or self.unexpected) and self.reason is not UnfinishedReason.UNACCOUNTED)
              or (self.reason is UnfinishedReason.UNACCOUNTED and not (self.missing or self.unexpected))):
            raise ValueError('an unfinished check names only its reason, a failure its error, a rerun the '
                             'workspaces it could not check, and an unaccounted one what it missed')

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
        if kind == cls.UNFINISHED:
            reason, detail = row.get('reason'), row.get('detail')
            rerun = reason == UnfinishedReason.MUST_RUN_AGAIN
            counted = reason == UnfinishedReason.UNACCOUNTED
            if not (isinstance(reason, str) and reason in _UNFINISHED_REASONS and _detail(row)
                    and 'workspaces' not in row and ('unchecked' in row) == rerun
                    and (counted == ('missing' in row) == ('unexpected' in row))
                    and (not counted or (_count(row['missing']) and _count(row['unexpected'])))):
                raise ValueError('an unfinished code reference check left a record that cannot be read')
            return cls(False, unchecked=_parse_unchecked(row['unchecked']) if rerun else {},
                       reason=UnfinishedReason(reason), detail=detail,
                       missing=row.get('missing', 0), unexpected=row.get('unexpected', 0))
        if kind != cls.FINISHED:
            raise ValueError(f'{kind!r} is not a code reference check record')
        if row.keys() & {'reason', 'detail', 'missing', 'unexpected'}:
            raise ValueError('a finished code reference check left a record that cannot be read')
        workspaces, stuck = row.get('workspaces'), row.get('stuck_unstable')
        unchecked = _parse_unchecked(row.get('unchecked'))
        if not (isinstance(workspaces, dict) and not workspaces.keys() & unchecked.keys()
                and all(_tally(counts) for counts in workspaces.values())
                and isinstance(stuck, dict) and all(_count(count) for count in stuck.values())
                and stuck.keys() <= workspaces.keys() | unchecked.keys()):
            raise ValueError('a finished code reference check left a record that cannot be read')
        return cls(True, workspaces=workspaces, unchecked=unchecked,
                   stuck={key: value for key, value in stuck.items() if value})


_UNFINISHED_REASONS = frozenset(UnfinishedReason)
_UNCHECKED_REASONS = frozenset(UncheckedReason)


def _why_unchecked(unchecked) -> dict[str, tuple[UncheckedReason, str | None]]:
    return {workspace_id: (UncheckedReason(reason), detail or None) for workspace_id, reason, detail in unchecked}


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _detail(fields: Mapping) -> bool:
    """Whether ``fields`` has no error name, or a non-empty one, as a record is written."""
    return 'detail' not in fields or isinstance(fields['detail'], str) and bool(fields['detail'])


def _tally(counts: object) -> bool:
    return (isinstance(counts, dict) and 'eligible' in counts
            and all(key in TALLY_KEYS and _count(value) for key, value in counts.items()))


def _parse_unchecked(value: object) -> dict[str, tuple[UncheckedReason, str | None]]:
    if not (isinstance(value, dict) and all(
            isinstance(why, dict) and set(why) <= {'reason', 'detail'} and isinstance(why.get('reason'), str)
            and why['reason'] in _UNCHECKED_REASONS and _detail(why) for why in value.values())):
        raise ValueError('a code reference check left a record that cannot be read')
    return {workspace_id: (UncheckedReason(why['reason']), why.get('detail')) for workspace_id, why in value.items()}


__all__ = ['CHANGED', 'CheckRecord', 'TALLY_KEYS', 'UncheckedReason', 'UnfinishedReason']
