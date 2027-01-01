"""Shared types for `daecore setup` merge engines.

Engines never write to disk during planning; `MergePlan` carries the
fully-resolved write payload so approval and apply share one frozen answer.
`apply` is the only side-effectful step.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


def require_setup_write_authority() -> None:
    """Refuse host-file publication outside an admitted operation."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)


class SetupError(Exception):
    """Surface failure during plan / apply.

    Carries `host` so the CLI can keep going across the other hosts
    when one engine aborts.
    """

    def __init__(self, message: str, *, host: str | None = None) -> None:
        super().__init__(message)
        self.host = host


class MergeAction(str, enum.Enum):
    """Outcome of `plan(...)`.

    The CLI uses this to colour diffs and pick the right confirmation
    prompt; the engine itself never branches on the action.
    """

    CREATE = 'create'
    """File does not exist on disk; `apply` writes the rendered template wholesale."""

    MERGE_SECTION = 'merge-section'
    """File exists but Daecore-owned section is absent; section will be appended."""

    MERGE_KEYS = 'merge-keys'
    """Structured-format upsert by sentinel keys (JSON / TOML)."""

    STALE_REFRESH = 'stale-refresh'
    """Daecore-owned content present at an older version; `apply` replaces it."""

    CUSTOMIZED = 'customized'
    """Installed content has been edited off-template; `apply` requires explicit user resolution."""

    NOOP = 'noop'
    """Installed content already matches the template at the current version."""

    ORPHAN_FILE_NO_MARKER = 'orphan-file-no-marker'
    """Target path holds a file lacking the Daecore sentinel — safe refusal.

    Per-item refusal rather than per-host abort so sibling targets still
    install. Surface in CLI as "skip with reason"; resolution is manual
    backup-and-remove, then re-run setup. Used by `WholeFileSentinelEngine`
    when a code/config file at a Daecore-owned target path lacks the
    required `_daecore_owned` comment line. `apply` is a no-op.
    """

    AWAITS_HOST_FILE = 'awaits-host-file'
    """The host creates this file itself and has not yet; setup never does.

    A host that writes its own defaults only while a file is absent would
    lose them to a file setup created first. Per-item skip like the refusal
    above, so sibling targets still install; resolution is starting the host
    once, then re-running setup. `apply` is a no-op.
    """


UNPLACED_ACTIONS = frozenset({MergeAction.ORPHAN_FILE_NO_MARKER, MergeAction.AWAITS_HOST_FILE})
"""Targets setup declined to write for a reason only the user can resolve."""

OWN_ENTRY = 'own_entry'
"""Set in the metadata of a NOOP whose file holds the person's own entry in place of Daecore's."""


@dataclass
class MergePlan:
    """What `apply` will do, fully resolved at plan time.

    `payload` carries the full new file content for `CREATE` / `MERGE_SECTION`
    / `STALE_REFRESH` actions. For `MERGE_KEYS`, engines that prefer
    structured mutations may stash an intermediate representation in
    `metadata` and ignore `payload`; the `apply` method is the contract.
    """

    action: MergeAction
    target_path: Path
    payload: str | None = None
    diff_preview: str = ''
    rationale: str = ''
    metadata: dict[str, Any] = field(default_factory=dict)
    """Engine-specific scratch space (e.g. parsed AST nodes)."""

    @property
    def is_writable(self) -> bool:
        """A plan is safe to apply unconditionally unless it needs user resolution."""
        return self.action not in (MergeAction.NOOP, MergeAction.CUSTOMIZED, *UNPLACED_ACTIONS)


class MergeEngine(Protocol):
    """Protocol every format-specific engine satisfies.

    Both methods may raise `SetupError`; the CLI converts the
    exception into a per-host skip + report line.
    """

    name: str
    """Human-friendly engine identifier surfaced in CLI output."""

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan: ...

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        """Write the plan if the target still holds ``preimage``: the SHA-256
        of the bytes it was planned against, or ``None`` for an absent file."""
