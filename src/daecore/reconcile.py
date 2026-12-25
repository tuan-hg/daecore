"""Package-data reconciliation planning: rules, fingerprints, and the diff.

One neutral owner answers "which data migrations does this installation owe"
for every consumer: the explicit update flow, the daemon's boot detection and
convergence surfacing, installation readiness, and the internal `_drift-plan`
protocol adapter. The registry rows, the stored-versus-package fingerprint
reads, and the pure plan comparison all live here so a future fingerprint is
registered in one place without creating another public wrapper verb.

Everything here is read-only: fingerprint reads never provision a home,
index, or store, and planning never executes a migration. Execution belongs
to the explicit owner command (`refresh --all`) that update runs and
findings name.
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

    Every rule converges the corpus index, so a rule is only ELIGIBLE for
    planning when an index exists: absence is not drift -- a never-installed
    home has nothing to converge, and planning against it would report drift
    on a fresh system (and the rule's command would provision state as a side
    effect of what should be a read-only probe). Callers filter through
    :func:`eligible_rules` before planning.
    """

    name: str
    meta_key: str
    package_fp: Callable[..., str | None]
    command: list[str]


def _schema_package_fp(config=None) -> str:
    from daecore.storage.index import schema
    return str(schema.SCHEMA_VERSION)


def _embedder_package_fp(config=None) -> str:
    # Binds the revision whose vectors the model makes, its tokenizer and its
    # geometry, not only its public id. `config`, when passed, pins resolution
    # to the same workspace whose stored anchor is being read.
    from daecore.config import load_config
    from daecore.inference.model.registry import embed_model_fingerprint

    model = (config if config is not None else load_config()).embedder_model
    return embed_model_fingerprint(model)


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


def _passage_contract_package_fp(key: str) -> Callable[..., str]:
    # The serving check refuses an index whose passages were cut under other
    # rules, so the update must rebuild it rather than start a runtime that
    # cannot serve it.
    def package_fp(config=None) -> str:
        from daecore.chunking.contract import passage_contract_meta

        return passage_contract_meta()[key]

    return package_fp


def _word_rule_package_fp(config=None) -> str:
    # The serving check refuses an index whose keywords another rule cut. The
    # rebuild this plans can start as a copy, which cuts its stored text again.
    from daecore.storage.index.lexical import WORD_RULE

    return WORD_RULE


def _authority_geometry_package_fp(config=None) -> str | None:
    # The service refuses an index published under other refresh-requiring
    # settings, so an update that changes those settings, or how their
    # identity is computed, rebuilds the index rather than start a runtime that
    # cannot serve it.
    from daecore.config import load_config

    return (config if config is not None else load_config()).authority_geometry_hash


# The registry. Extensible: a future fingerprint is picked up by adding a
# row here, never by editing `update`'s control flow. Declaration order is the
# dependency rank: an earlier rule's command runs first.
RECONCILE_RULES: tuple[ReconcileRule, ...] = (
    ReconcileRule(
        name='schema',
        meta_key='schema_version',
        package_fp=_schema_package_fp,
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='embedder',
        meta_key='embedder_fingerprint',
        package_fp=_embedder_package_fp,
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='embedding-compatibility',
        meta_key='embed_compat_contract',
        package_fp=_embed_compat_package_fp,
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='corpus-embedding-provider',
        meta_key='corpus_embed_provider',
        package_fp=_corpus_provider_package_fp,
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='corpus-embedding-realization',
        meta_key='corpus_embed_realization',
        package_fp=_corpus_realization_package_fp,
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='query-embedding-realization',
        meta_key='query_embed_realization',
        package_fp=_query_realization_package_fp,
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='chunking-contract',
        meta_key='chunking_contract_version',
        package_fp=_passage_contract_package_fp('chunking_contract_version'),
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='passage-geometry',
        meta_key='geometry_version',
        package_fp=_passage_contract_package_fp('geometry_version'),
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='word-rule',
        meta_key='word_rule',
        package_fp=_word_rule_package_fp,
        command=['refresh', '--all'],
    ),
    ReconcileRule(
        name='authority-geometry',
        meta_key='authority_geometry_hash',
        package_fp=_authority_geometry_package_fp,
        command=['refresh', '--all'],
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
    since it is declared first in `RECONCILE_RULES`). The result keeps
    registry order.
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
    return deduped


def index_fingerprints(config) -> tuple[dict[str, str | None], bool]:
    """Read the index-side anchor of every registered rule with pure reads that never open the store.

    Returns ``(fingerprints, has_index)``, keyed by each rule's ``meta_key``. On
    a memory-only workspace (no corpus index) the fingerprints are ``None`` and
    ``has_index`` is False.
    """
    from daecore.storage.index import connections, metadata
    from daecore.storage.index.generations import index_exists

    fingerprints: dict[str, str | None] = dict.fromkeys(rule.meta_key for rule in RECONCILE_RULES)
    if not index_exists(config.index_path):
        return fingerprints, False
    conn = connections.open_db_readonly(config.index_path, allow_wal=True)
    try:
        for key in fingerprints:
            fingerprints[key] = metadata.get_meta(conn, key)
    finally:
        conn.close()
    return fingerprints, True


def stored_fingerprints_for(config) -> dict[str, str | None]:
    """Read every rule's anchor from the index meta of `config`.

    Taking an already-resolved `config` lets a caller that knows exactly which
    config it means -- the daemon surfacing pass observing the GLOBAL config it
    serves -- read fingerprints from that index instead of re-resolving from a
    workspace-launch environment, so eligibility, fingerprints, and planning
    all stay on one index.
    """
    fingerprints, _has_index = index_fingerprints(config)
    return fingerprints


def package_fingerprints(
    rules: tuple[ReconcileRule, ...], config=None,
) -> dict[str, str | None]:
    """Package-expected anchors for each rule.

    `config`, when given (the daemon surfacing pass), is threaded to each
    rule's `package_fp` so the config-dependent ones (embedder) resolve from the
    SAME config the stored side read -- not the ambient workspace-launch env.
    Otherwise a workspace-launched daemon compares a global stored anchor
    against a workspace package anchor and reports a false embedder rebuild.
    """
    return {rule.meta_key: rule.package_fp(config) for rule in rules}


def eligible_rules(
    config, rules: tuple[ReconcileRule, ...] = RECONCILE_RULES,
) -> tuple[ReconcileRule, ...]:
    """The rules owed planning: every rule when an index exists, none otherwise.

    A pure path probe that opens nothing and never provisions absent state.
    """
    from daecore.storage.index.generations import index_exists

    return tuple(rules) if index_exists(config.index_path) else ()


def plan_current(config) -> tuple[ReconcileRule, ...]:
    """The complete live plan for `config`: eligible rules whose stored anchor
    differs from the installed package. One composed read for the callers that
    need the whole answer (installation readiness, the `_drift-plan` adapter,
    the daemon surfacing pass); detection passes that manage axes themselves
    compose the pieces directly.
    """
    rules = eligible_rules(config)
    return tuple(
        plan_reconciliations(
            stored_fingerprints_for(config),
            package_fingerprints(rules, config),
            rules=rules,
        )
    )


def plan_beside_service(config, *, wait_seconds: float = 30.0) -> tuple[ReconcileRule, ...]:
    """``plan_current`` while the service runs, which may be publishing its first index.

    Between its two writes that publication looks like an index whose pointer is lost. Its lease is free once the
    index is published, so a pointer still missing then is really lost, and the error stands.
    """
    from daecore.storage.index.generations import generation_lease
    from daecore.storage.index.pointer import GenerationActivationError

    try:
        return plan_current(config)
    except GenerationActivationError:
        with generation_lease(config.index_path, wait_seconds=wait_seconds):
            return plan_current(config)


__all__ = [
    'RECONCILE_RULES',
    'ReconcileRule',
    'eligible_rules',
    'index_fingerprints',
    'package_fingerprints',
    'plan_beside_service',
    'plan_current',
    'plan_reconciliations',
    'stored_fingerprints_for',
]
