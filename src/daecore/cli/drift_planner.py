"""Pure fingerprint-diff planner for package-owned data migrations.

This module owns ONLY the pure comparison: given what is STORED (index
+ store meta anchors) and what the installed PACKAGE expects, which
migration commands are required. It has no side effects and touches no
database. Update, Doctor, readiness checks, and the daemon read this same
planner, so a future fingerprint is registered in one place without creating
another public wrapper verb.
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
    `cli.drift_commands._eligible_rules` before planning; a new rule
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
    # Bind the registered model's pinned artifact revision, tokenizer, and
    # embedding geometry rather than only its public id. `config`, when passed,
    # pins resolution to the same workspace whose stored anchor is being read.
    from daecore.config import load_config
    from daecore.inference.model.registry import embed_model_fingerprint

    model = (config if config is not None else load_config()).embedder_model
    return embed_model_fingerprint(model)


def _classifier_package_fp(config=None) -> str:
    from daecore.inference.classifier import CLASSIFIER_BUNDLE
    return CLASSIFIER_BUNDLE.classifier_version


def _embed_compat_package_fp(config=None) -> str:
    # The expected value is installation state (the active execution
    # profile's registered compatibility contract), not a pure package
    # constant: a pending profile transition changes what the stored vectors
    # must converge to, and this same rule is what plans that rebuild.
    from daecore.inference.profile import active_profile

    return active_profile().profile.embedding_compatibility.contract_id


def _corpus_provider_package_fp(config=None) -> str:
    from daecore.inference.profile import ModelRole, active_profile

    return str(
        active_profile().profile.placement(ModelRole.CORPUS_EMBEDDING).provider
    )


def _corpus_realization_package_fp(config=None) -> str:
    from daecore.inference.profile import ModelRole, active_profile

    return str(
        active_profile().profile.placement(ModelRole.CORPUS_EMBEDDING).realization
    )


def _query_realization_package_fp(config=None) -> str:
    from daecore.inference.profile import ModelRole, active_profile

    return str(
        active_profile().profile.placement(ModelRole.QUERY_EMBEDDING).realization
    )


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
        meta_key='embedder_fingerprint',
        package_fp=_embedder_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='embedding-compatibility',
        meta_key='embed_compat_contract',
        package_fp=_embed_compat_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='corpus-embedding-provider',
        meta_key='corpus_embed_provider',
        package_fp=_corpus_provider_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='corpus-embedding-realization',
        meta_key='corpus_embed_realization',
        package_fp=_corpus_realization_package_fp,
        command=['refresh', '--all'],
        cost='expensive',
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='query-embedding-realization',
        meta_key='query_embed_realization',
        package_fp=_query_realization_package_fp,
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
    'corpus chunks were indexed before the classifier was '
    'staged and still carry deterministic facet stamps; run `daecore memory '
    'reclassify --all` to re-stamp corpus facets and generated memory without '
    're-embedding. Advisory only — corpus recall works either way.'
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
    before the classifier arrived. The advisory makes that condition visible
    even when store eligibility does not independently plan the classifier
    rule; the owning `memory reclassify --all` command covers both corpus facets
    and generated memory.

    Deliberately NOT a second drift rule: this is a suggestion, never an
    automatic action, and duplicating the classifier rule would produce two
    findings for the same owning command.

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
