"""Pure fingerprint-diff planner for `daecore update`'s reconcile step.

The self-reconciling reconcile registry design (invariants I1-I6, the
registry table, verification hooks) is what this implements.
This module owns ONLY the pure comparison (I1): given what is STORED (index
+ store meta anchors) and what the installed PACKAGE expects, which
reconcile commands are required. It has no side effects and touches no
database -- callers (`daecore.cli.reconcile_commands.cmd_reconcile`) resolve
the fingerprints and execute the plan; both `daecore update` paths (in-process
POSIX, detached Windows) drive that ONE executor (I5), so this planner is
the single place a future fingerprint gets registered.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class ReconcileRule:
    """One row of the reconcile registry table.

    `meta_key` is the anchor name read from stored fingerprints and compared
    against `package_fp()`. `command` is the CLI invocation this rule maps to
    (argv tail, e.g. ``['refresh', '--all']``) -- informational/display for
    most rules; the schema rule's executor additionally tries a cheaper
    in-place migration first (see `cli.reconcile_commands`), but the
    fingerprint comparison itself never knows that.
    """

    name: str
    meta_key: str
    package_fp: Callable[[], str | None]
    command: list[str]
    cost: str  # 'cheap' | 'expensive'
    order: int


def _schema_package_fp() -> str:
    from daecore import storage
    return str(storage.SCHEMA_VERSION)


def _embedder_package_fp() -> str:
    from daecore.config import load_config
    return load_config().embedder_model


def _classifier_package_fp() -> str:
    from daecore.inference.comprehension_classifier import CLASSIFIER_BUNDLE
    return CLASSIFIER_BUNDLE.classifier_version


# The registry. Extensible: a future fingerprint is picked up by adding a
# row here, never by editing `update`'s control flow (I1). Order is the
# dependency rank the spec's I3 pins: refresh (0) before reclassify (1).
RECONCILE_RULES: tuple[ReconcileRule, ...] = (
    ReconcileRule(
        name='schema',
        meta_key='schema_version',
        package_fp=_schema_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
    ),
    ReconcileRule(
        name='embedder',
        meta_key='embedder_model',
        package_fp=_embedder_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
    ),
    ReconcileRule(
        name='classifier',
        meta_key='classifier_version',
        package_fp=_classifier_package_fp,
        command=['reclassify', '--all'],
        cost='cheap',
        order=1,
    ),
)


def plan_reconciliations(
    stored_fingerprints: dict[str, str | None],
    package_fingerprints: dict[str, str | None],
    *,
    rules: tuple[ReconcileRule, ...] = RECONCILE_RULES,
) -> list[ReconcileRule]:
    """Pure diff: which rules are required, given what is stored vs. what the
    installed package expects. No I/O, no side effects -- this is what I1 and
    the parity between the POSIX and Windows update paths (I5) hinge on.

    A rule fires when ``stored_fingerprints.get(rule.meta_key) !=
    package_fingerprints.get(rule.meta_key)`` (a missing/None stored
    fingerprint always counts as a mismatch, so a fresh or never-anchored
    store always plans everything it is eligible for). Dedup by
    ``tuple(command)`` -- schema and embedder both map to ``refresh --all``,
    so if both changed only ONE rule survives (first-declared wins: schema,
    since it is declared first in `RECONCILE_RULES`). The result is sorted by
    ``(order, name)`` so refresh-class rules (order 0) always precede
    reclassify-class rules (order 1) -- I3.
    """
    needed = [
        rule for rule in rules
        if stored_fingerprints.get(rule.meta_key) != package_fingerprints.get(rule.meta_key)
    ]
    deduped: list[ReconcileRule] = []
    seen_commands: set[tuple[str, ...]] = set()
    for rule in needed:
        key = tuple(rule.command)
        if key in seen_commands:
            continue
        seen_commands.add(key)
        deduped.append(rule)
    return sorted(deduped, key=lambda r: (r.order, r.name))


__all__ = ['ReconcileRule', 'RECONCILE_RULES', 'plan_reconciliations']
