"""Pure fingerprint-diff planner for `daecore update`'s reconcile step.

This module owns ONLY the pure comparison: given what is STORED (index
+ store meta anchors) and what the installed PACKAGE expects, which
reconcile commands are required. It has no side effects and touches no
database -- callers (`daecore.cli.reconcile_commands.cmd_reconcile`) resolve
the fingerprints and execute the plan; both `daecore update` paths (in-process
POSIX, detached Windows) drive that SAME ONE executor, so this planner is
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
    (argv tail, e.g. ``['refresh', '--all']``). The fingerprint comparison
    itself never performs the action.

    `subject` names the on-disk artifact this rule converges ('index' or
    'store'). A rule is only ELIGIBLE for planning when its subject exists:
    absence is not drift -- a never-installed home has nothing to converge,
    and planning against it would report drift on a fresh system (and the
    rule's command would provision state as a side effect of what should be
    a read-only probe). Callers filter by subject via
    `cli.reconcile_commands._eligible_rules` before planning; a new rule
    must declare its subject rather than rely on the default.
    """

    name: str
    meta_key: str
    package_fp: Callable[..., str | None]
    command: list[str]
    cost: str  # 'cheap' | 'expensive'
    order: int
    subject: str = 'index'  # 'index' | 'store'


def _schema_package_fp(config=None) -> str:
    from daecore import storage
    return str(storage.SCHEMA_VERSION)


def _embedder_package_fp(config=None) -> str:
    # Composite fingerprint: the resolved model id AND its dense clamp
    # (`max_seq_len`). Two indexes built at the SAME model id but different
    # clamps are different dense geometries (the composite-fingerprint pattern --
    # the `|maxseq=` component busts a stale-geometry reuse), so the embedder reconcile
    # fingerprint pairs geometry with embedder identity rather than the bare id.
    # The stored side (`reconcile_commands._stored_fingerprints_for`) mirrors this
    # format from the index's `embedder_model` meta, so a steady-state index
    # matches and no reconcile is planned. The PRIMARY clamp-drift detector is
    # `config.Config.index_signature()` (folded into `daecore_meta.config_hash`
    # -> `_index_is_stale`), because the index's stored embedder anchor is
    # written per-build by the indexer as the bare model id.
    #
    # `config`, when passed (the daemon convergence pass), pins the model to the
    # SAME resolved config the stored side read -- so a workspace-launch env
    # cannot make the package side disagree with the stored side and loop a
    # false embedder-rebuild every pass. Absent (operator / update), the ambient
    # config is resolved as before.
    from daecore.config import load_config
    from daecore.config.schema import _effective_embedder_max_seq
    model = (config if config is not None else load_config()).embedder_model
    return f'{model}|maxseq={_effective_embedder_max_seq(model)}'


def _classifier_package_fp(config=None) -> str:
    from daecore.inference.comprehension_classifier import CLASSIFIER_BUNDLE
    return CLASSIFIER_BUNDLE.classifier_version


# The registry. Extensible: a future fingerprint is picked up by adding a
# row here, never by editing `update`'s control flow. Order is the
# fixed dependency rank: refresh-class rules (0) always precede
# reclassify-class rules (1).
RECONCILE_RULES: tuple[ReconcileRule, ...] = (
    ReconcileRule(
        name='schema',
        meta_key='schema_version',
        package_fp=_schema_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='embedder',
        meta_key='embedder_model',
        package_fp=_embedder_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='classifier',
        meta_key='classifier_version',
        package_fp=_classifier_package_fp,
        command=['memory', 'reclassify', '--all'],
        # A store-wide restamp is lifecycle migration, not routine daemon
        # convergence. Detection remains automatic; execution belongs to an
        # explicit promotion runbook under the installation fence.
        cost='expensive',
        order=1,
        subject='store',
    ),
)


def plan_reconciliations(
    stored_fingerprints: dict[str, str | None],
    package_fingerprints: dict[str, str | None],
    *,
    rules: tuple[ReconcileRule, ...] = RECONCILE_RULES,
) -> list[ReconcileRule]:
    """Pure diff: which rules are required, given what is stored vs. what the
    installed package expects. No I/O, no side effects -- this pure-comparison
    design is what keeps the POSIX and Windows update paths in parity.

    A rule fires when ``stored_fingerprints.get(rule.meta_key) !=
    package_fingerprints.get(rule.meta_key)`` (a missing/None stored
    fingerprint always counts as a mismatch, so a fresh or never-anchored
    store always plans everything it is eligible for). Dedup by
    ``tuple(command)`` -- schema and embedder both map to ``refresh --all``,
    so if both changed only ONE rule survives (first-declared wins: schema,
    since it is declared first in `RECONCILE_RULES`). The result is sorted by
    ``(order, name)`` so refresh-class rules (order 0) always precede
    reclassify-class rules (order 1).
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


CORPUS_RESTAMP_ADVISORY = (
    'corpus chunks were indexed before the comprehension classifier was '
    'staged and still carry deterministic facet stamps; run `daecore refresh '
    '--all` to re-stamp them. Advisory only — corpus recall works either way, '
    'and this is separate from the store-side `daecore memory reclassify '
    '--all` restamp.'
)


def corpus_restamp_advised(
    *,
    has_index: bool,
    index_classifier_version: str | None,
    bundle_staged: bool,
) -> bool:
    """Whether the corpus carries pre-classifier stamps a refresh would fix.

    True only when there IS an index, the classifier bundle IS on disk, and the
    index carries NO classifier anchor — the exact shape of a corpus indexed
    before the classifier arrived. The reconcile registry cannot express this:
    its classifier rule converges the STORE (`memory reclassify --all`), which
    never re-stamps a corpus chunk, so an index missing the anchor stays
    missing it forever with nothing reporting the fact.

    Deliberately NOT a reconcile rule: this is a suggestion, never an
    automatic action. A corpus re-stamp means a full rebuild, which is an
    operator decision.

    Silent on every other shape: no index (nothing to stamp), no staged bundle
    (nothing better to stamp WITH — the deterministic stamps are correct for
    that install), and an anchor already present (already stamped).
    """
    return bool(has_index and bundle_staged and not index_classifier_version)


__all__ = [
    'CORPUS_RESTAMP_ADVISORY',
    'RECONCILE_RULES',
    'ReconcileRule',
    'corpus_restamp_advised',
    'plan_reconciliations',
]
