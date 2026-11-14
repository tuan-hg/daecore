"""What a runtime change must leave selected, and the steps every runtime changer shares.

A :class:`RuntimeSelection` states the runtime, execution profile and update
receipts a change must leave selected, and proves that expectation against
the installation. The update candidate proves its forward and restored
selections with it; ``daecore update`` and accelerator setup prove what their
committed change left selected. Both changers also name a fresh candidate
directory that no live or pending runtime owns, and register the
acceleration capability afterwards, through this module.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


class _Unset:
    """A selection part the proof neither reads nor compares."""

    def __repr__(self) -> str:
        return 'UNSET'


UNSET = _Unset()


def profile_payload_matches(actual: dict, expected: dict) -> bool:
    """Compare stored execution profiles, ignoring when each was written."""
    left = dict(actual)
    right = dict(expected)
    left.pop('updated_at', None)
    right.pop('updated_at', None)
    return left == right


@dataclass(frozen=True)
class RuntimeSelection:
    """The runtime, profile and update receipts a change must leave selected.

    A part left :data:`UNSET` is neither read nor compared, so a proof touches
    only what its caller vouches for. ``runtime`` is compared exactly with the
    runtime pointer: every writer records the resolved candidate path.
    ``profile`` is a stored profile payload, compared without its write time;
    ``settled`` means the change installed it, so it must parse, be present
    and carry no pending change. ``receipt`` and ``pending`` are the active and
    pending update receipts, compared by provenance; ``None`` expects absence.
    """

    runtime: Path | None | _Unset = UNSET
    profile: dict | None | _Unset = UNSET
    settled: bool = False
    receipt: object = UNSET
    pending: object = UNSET

    def mismatch(self) -> str | None:
        """Read the expected parts in proof order and name the first that differs.

        Returns ``'runtime'``, ``'profile'``, ``'receipt'`` or ``'pending'``, or
        ``None`` when every expected part is selected. Read failures propagate.
        """
        from daecore.daemon import runtime
        from daecore.daemon.update import state as update_state

        if self.runtime is not UNSET and runtime.current_target() != self.runtime:
            return 'runtime'
        if self.profile is not UNSET and not self._profile_selected():
            return 'profile'
        if self.receipt is not UNSET and not update_state.same_update_provenance(
            update_state.read_update_state(), self.receipt,
        ):
            return 'receipt'
        if self.pending is not UNSET and not update_state.same_update_provenance(
            update_state.read_pending_update_state(), self.pending,
        ):
            return 'pending'
        return None

    def _profile_selected(self) -> bool:
        from daecore.inference import profile

        observed = profile.load_state_strict()
        if self.settled:
            expected = profile.record_from_payload(self.profile)
            return (
                observed is not None
                and profile_payload_matches(observed.payload(), expected.payload())
                and observed.pending is None
            )
        if observed is None or self.profile is None:
            return observed is None and self.profile is None
        return profile_payload_matches(observed.payload(), self.profile)


def flavored_candidate(
    version: str, flavor: str, *, current_runtime: Path | None,
) -> tuple[str, list[tuple[str, str, str]]]:
    """Name a fresh runtime directory for ``version`` built for one execution flavor.

    The flavor suffix names a directory only; the installed package keeps
    ``version``. The runtime a staged profile or a pending receipt still names,
    like the current one, never loses its directory to the new candidate.
    Returns the directory version and any staging notes.
    """
    from daecore.daemon import runtime_install, runtime_retirement
    from daecore.daemon.update import state as update_state

    separator = '.' if '+' in version else '+'
    staged = runtime_retirement.durable_pending_target()
    pending = update_state.read_pending_update_state()
    protected = [
        target
        for target in (staged, Path(pending.runtime_target) if pending is not None else None)
        if target is not None
    ]
    return runtime_install.resolve_candidate_target(
        runtime_install.default_runtime_root(),
        f'{version}{separator}{flavor}',
        current_runtime=current_runtime,
        protected=protected,
    )


def assurance_intent_pending() -> bool:
    """Whether the update-owned acceleration capability still needs registering."""
    from daecore.assurance.intent import (
        ActivationIntent,
        intent_registry_path,
        read_intent_registry,
    )

    registry = read_intent_registry(intent_registry_path())
    record = registry.records.get('models.acceleration')
    return (
        record is None
        or (
            record.source != 'operator'
            and record.intent is not ActivationIntent.ENABLED
        )
    )


def reconcile_assurance_intents(*, source='update') -> str | None:
    """Register the verified acceleration capability after a runtime change."""
    from daecore import __version__, term
    from daecore.assurance_runtime.builtin import reconcile_builtin_intents

    try:
        reconcile_builtin_intents(
            source=source, source_version=__version__,
            managed_capability_ids=frozenset({'models.acceleration'}),
            enabled_capability_ids=frozenset({'models.acceleration'}),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return term.reason(exc)
    return None


__all__ = [
    'UNSET',
    'RuntimeSelection',
    'assurance_intent_pending',
    'flavored_candidate',
    'profile_payload_matches',
    'reconcile_assurance_intents',
]
