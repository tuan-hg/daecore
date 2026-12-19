"""How the dispatcher's work ended, and who acts next."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, StrEnum

from daecore.retrieval import sweep

# Why a file got no turn: the index could not be used now, or the workspace's policy waits for its pass.
NO_TURN = frozenset({'deferred', 'policy', 'index-fault', 'no-index', 'contract'})


@dataclass(frozen=True)
class PassResult:
    """Why the writer stopped and how many files took each action."""
    end: str
    counts: dict[str, int]


class NextStep(Enum):
    """Who acts after a walk, and when."""
    NOBODY = 'nobody'
    USER = 'user'  # Approves a held loss with `daecore sync`.
    REGULAR_SWEEP = 'regular-sweep'  # The next regular sweep, or an event in the folder.
    AVAILABILITY = 'availability'  # Workspace availability, which watches for the folder's return.
    RETRY_SOON = 'retry-soon'  # The caller, soon, backing off from one second to a minute.
    NEXT_TICK = 'next-tick'  # The timer's next tick, which finds the workspace owed again.
    CALLER = 'caller'  # Another walk of the workspace runs: the caller's own rule.
    LATER = 'later'  # Once the workspace is available, or a manual build lets go of the index.
    REBUILD = 'rebuild'  # The index cannot serve until it is built again, by the user or by the first build.


class Walked(StrEnum):
    """How a walk of a workspace ended. Its value names it in the walk log, ``word`` is what callers outside the
    service still see, and ``next_step`` who acts next. ``compared`` says whether it compared a listing taken under
    the rules still in force, so the reads it marked can start and the listing counts as the regular sweep."""

    word: str
    next_step: NextStep
    compared: bool

    def __new__(cls, label, word, next_step, compared):
        member = str.__new__(cls, label)
        member._value_ = label
        member.word, member.next_step, member.compared = word, next_step, compared
        return member

    COMPLETE = 'complete', 'complete', NextStep.NOBODY, True
    CURRENT = 'current', 'current', NextStep.NOBODY, True  # Nothing changed since the last comparison.
    HELD = 'held', 'held', NextStep.USER, True
    # It recorded all it could list. Some folders or files it could not.
    FOLDERS_UNLISTED = 'folders-unlisted', 'incomplete', NextStep.REGULAR_SWEEP, True
    # The workspace's own folder could not be listed, so its policy stays owed.
    ROOT_UNLISTED = 'root-unlisted', 'incomplete', NextStep.AVAILABILITY, True
    # Another writer changed the workspace's record first. Within the service only another process can.
    OVERTAKEN = sweep.OVERTAKEN, 'incomplete', NextStep.RETRY_SOON, True
    NEW_INDEX = 'new-index', 'incomplete', NextStep.RETRY_SOON, True  # A new index generation was served meanwhile.
    ROWS_CHANGED = 'rows-changed', 'incomplete', NextStep.NEXT_TICK, True  # Edits changed rows it would change.
    EDIT_WAITING = 'edit-waiting', 'incomplete', NextStep.NEXT_TICK, True  # It gave way to a waiting edit.
    # Settings or an ignore file changed while it listed, so it recorded only what is owed.
    RULES_CHANGED = sweep.RULES_CHANGED, 'policy', NextStep.NEXT_TICK, False
    BUSY = 'busy', 'busy', NextStep.CALLER, False
    DEFERRED = 'deferred', 'deferred', NextStep.LATER, False
    INDEX_FAULT = 'index-fault', 'index-fault', NextStep.REBUILD, False
    CONTRACT = 'contract', 'contract', NextStep.REBUILD, False
    NO_INDEX = 'no-index', 'no-index', NextStep.REBUILD, False


@dataclass(frozen=True)
class WalkResult:
    """How one walk of a workspace ended, how many files it examined, how many seconds it waited for another walk of
    the workspace to end, and whether it listed the workspace. ``end`` is the word callers outside the service see."""
    kind: Walked
    examined: int = 0
    turn_wait: float = 0.0
    listed: bool = False

    @property
    def end(self) -> str:
        return self.kind.word
