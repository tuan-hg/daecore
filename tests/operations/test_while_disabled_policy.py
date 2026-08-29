"""Construction-time validation of the while-disabled exemption policy.

The kill switch is only as narrow as the effect ceiling each exemption
declares. These pin the two ways a row can stop matching the operation it
exempts -- a widened effect and a retired operation -- as import-time
failures, so neither can be discovered at the gate.
"""
from __future__ import annotations

import pytest

from daecore.operations.contract import Authority, Effect
from daecore.operations.registry import (
    OPERATION_REGISTRY,
    WHILE_DISABLED_POLICY,
    WhileDisabledRule,
    _checked_while_disabled_policy,
    _permits,
    while_disabled_permission,
)


def test_a_row_whose_operation_outgrew_its_ceiling_fails_construction():
    """A read exemption must not survive the read growing a write.

    `reports stats` is exempt because it observes. Handing that same
    observe-only ceiling to `doctor --fix` stands in for the real regression:
    an operation gaining authority under an exemption written for the narrower
    one. Construction refuses rather than admitting the wider effect.
    """
    with pytest.raises(RuntimeError, match='permits less than'):
        _checked_while_disabled_policy({
            'daecore.cli.doctor.fix': WhileDisabledRule(
                _permits((Authority.CONFIGURATION, Effect.OBSERVE)),
            ),
        })


def test_the_ceiling_is_per_claim_not_per_authority():
    # Naming the right authority at a weaker effect is the near miss that a
    # coarse check would pass: `doctor --fix` REPLACES the index generation.
    permitted = _permits(
        (Authority.CONTROL_PLANE, Effect.MUTATE),
        (Authority.CONFIGURATION, Effect.REPLACE),
        (Authority.CANONICAL_STORE, Effect.MUTATE),
        (Authority.INDEX_GENERATION, Effect.MUTATE),
        (Authority.RUNTIME, Effect.REPLACE),
        (Authority.HOST_INTEGRATION, Effect.MUTATE),
    )

    with pytest.raises(RuntimeError, match='index_generation:replace'):
        _checked_while_disabled_policy({
            'daecore.cli.doctor.fix': WhileDisabledRule(permitted),
        })


def test_a_row_naming_an_unregistered_operation_fails_construction():
    with pytest.raises(RuntimeError, match='unregistered operation'):
        _checked_while_disabled_policy({
            'daecore.cli.telepathy': WhileDisabledRule(
                _permits((Authority.CONTROL_PLANE, Effect.OBSERVE)),
            ),
        })


def test_an_exact_ceiling_is_accepted():
    # Kills a mutant that rejects everything: the shipped rows must pass the
    # same validator they were built through.
    table = {
        'daecore.cli.version': WHILE_DISABLED_POLICY['daecore.cli.version'],
    }

    assert _checked_while_disabled_policy(table) is table


def test_every_shipped_row_still_covers_its_live_descriptor():
    # The module-level construction already ran this; re-running it against the
    # live registry proves the table was not assembled from a stale snapshot.
    assert _checked_while_disabled_policy(
        WHILE_DISABLED_POLICY, OPERATION_REGISTRY,
    ) is WHILE_DISABLED_POLICY


def test_an_unlisted_operation_is_refused_and_a_condition_is_honored():
    assert not while_disabled_permission('daecore.cli.refresh', dry_run=False)
    assert not while_disabled_permission('daecore.cli.refresh', dry_run=True)
    assert not while_disabled_permission('daecore.cli.doctor.fix', dry_run=False)
    assert while_disabled_permission('daecore.cli.doctor.fix', dry_run=True)
    # An unconditional row ignores the dry-run flag entirely.
    assert while_disabled_permission('daecore.cli.status', dry_run=False)
    assert while_disabled_permission('daecore.cli.status', dry_run=True)
    # Update-owned children need both their policy row and proven live update
    # ownership; the marker/lock check is supplied by CLI dispatch.
    assert not while_disabled_permission(
        'daecore.cli.setup', dry_run=False, active_update=False,
    )
    assert while_disabled_permission(
        'daecore.cli.setup', dry_run=False, active_update=True,
    )
