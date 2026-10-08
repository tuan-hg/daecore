"""Package-data reconciliation planning: rules, fingerprints, and the diff.

One neutral owner answers "which data migrations does this installation owe"
for every consumer: the explicit update flow, the daemon's boot detection and
convergence surfacing, installation readiness, and the internal `_drift-plan`
protocol adapter. The registry rows, the stored-versus-package fingerprint
reads, and the pure plan comparison all live here so a future fingerprint is
registered in one place without creating another public wrapper verb.

Everything here is read-only: fingerprint reads never provision a home,
index, or store, and planning never executes a migration. Execution belongs
to the explicit owner commands (`refresh --all`, `memory reclassify`)
that update runs and findings name.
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

    `subject` names the artifact or population this rule converges ('index',
    'store', or 'facets'). Facets cover populated memory or corpus. A rule
    is only ELIGIBLE for planning when its subject exists:
    absence is not drift -- a never-installed home has nothing to converge,
    and planning against it would report drift on a fresh system (and the
    rule's command would provision state as a side effect of what should be
    a read-only probe). Callers filter by subject via :func:`eligible_rules`
    before planning; every rule declares its subject explicitly and an
    unknown subject is refused at construction.
    """

    name: str
    meta_key: str
    package_fp: Callable[..., str | None]
    command: list[str]
    order: int
    subject: str  # 'index' | 'store' | 'facets'; validated at construction

    def __post_init__(self) -> None:
        # An unknown subject would silently pass the absence-is-not-drift
        # eligibility filter and plan against a home that has nothing to
        # converge; refuse it at construction instead.
        if self.subject not in _KNOWN_SUBJECTS:
            raise ValueError(
                f"reconcile rule {self.name!r} declares unknown subject "
                f"{self.subject!r}; known subjects: {sorted(_KNOWN_SUBJECTS)}"
            )


_KNOWN_SUBJECTS = frozenset({'index', 'store', 'facets'})


def _schema_package_fp(config=None) -> str:
    from daecore.storage.index import schema
    return str(schema.SCHEMA_VERSION)


def _embedder_package_fp(config=None) -> str:
    # Bind the registered model's pinned artifact revision, tokenizer, and
    # embedding geometry rather than only its public id. `config`, when passed,
    # pins resolution to the same workspace whose stored anchor is being read.
    from daecore.config import load_config
    from daecore.inference.model.registry import embed_model_fingerprint

    model = (config if config is not None else load_config()).embedder_model
    return embed_model_fingerprint(model)


def _classifier_package_fp(config=None) -> str:
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE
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
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='embedder',
        meta_key='embedder_fingerprint',
        package_fp=_embedder_package_fp,
        command=['refresh', '--all'],
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='embedding-compatibility',
        meta_key='embed_compat_contract',
        package_fp=_embed_compat_package_fp,
        command=['refresh', '--all'],
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='corpus-embedding-provider',
        meta_key='corpus_embed_provider',
        package_fp=_corpus_provider_package_fp,
        command=['refresh', '--all'],
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='corpus-embedding-realization',
        meta_key='corpus_embed_realization',
        package_fp=_corpus_realization_package_fp,
        command=['refresh', '--all'],
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='query-embedding-realization',
        meta_key='query_embed_realization',
        package_fp=_query_realization_package_fp,
        command=['refresh', '--all'],
        order=0,
        subject='index',
    ),
    ReconcileRule(
        name='classifier',
        meta_key='classifier_version',
        package_fp=_classifier_package_fp,
        # A store-wide restamp is lifecycle migration, never an unattended
        # background action. Detection remains automatic; execution belongs
        # to an explicit promotion runbook under the installation fence.
        command=['memory', 'reclassify'],
        order=1,
        subject='facets',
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


def index_fingerprints(config) -> tuple[dict[str, str | None], str | None, bool]:
    """Read the index-side anchors with pure reads that never open the store.

    Returns ``(fingerprints, index_classifier_version, has_index)`` where
    ``fingerprints`` holds ``schema_version`` + ``embedder_fingerprint`` +
    the complete embedding execution identity. The index's
    classifier anchor is returned SEPARATELY (not folded in) because the final
    classifier fingerprint also depends on the store side -- see
    :func:`resolve_classifier_fingerprint`. On a memory-only workspace (no
    corpus index) the fingerprints are ``None`` and ``has_index`` is False.

    This is the axis set a detection pass that must not touch the encrypted
    store (the CLI dispatch preamble) takes alone.
    """
    from daecore.storage.index import connections, metadata
    from daecore.storage.index.generations import index_exists

    fingerprints: dict[str, str | None] = {
        'schema_version': None,
        'embedder_fingerprint': None,
        'embed_compat_contract': None,
        'corpus_embed_provider': None,
        'corpus_embed_realization': None,
        'query_embed_realization': None,
    }
    if not index_exists(config.index_path):
        return fingerprints, None, False
    conn = connections.open_db_readonly(config.index_path, allow_wal=True)
    try:
        fingerprints['schema_version'] = metadata.get_meta(conn, 'schema_version')
        fingerprints['embedder_fingerprint'] = metadata.get_meta(
            conn,
            'embedder_fingerprint',
        )
        fingerprints['embed_compat_contract'] = metadata.get_meta(
            conn,
            'embed_compat_contract',
        )
        fingerprints['corpus_embed_provider'] = metadata.get_meta(
            conn, 'corpus_embed_provider',
        )
        fingerprints['corpus_embed_realization'] = metadata.get_meta(
            conn, 'corpus_embed_realization',
        )
        fingerprints['query_embed_realization'] = metadata.get_meta(
            conn, 'query_embed_realization',
        )
        index_classifier_version = metadata.get_meta(conn, 'classifier_version')
    finally:
        conn.close()
    return fingerprints, index_classifier_version, True


def store_classifier_state(config) -> tuple[str | None, bool]:
    """Read the classifier anchor and store presence together, get-only.

    ``create=False`` (open-existing): a broad home probe may find a
    project-scoped audit store while the installation-global memory store is
    absent. Open-existing raises rather than provisioning a fresh encrypted
    authority inside what must stay a read-only probe. An absent,
    unprovisioned store reads as absent. An unsafe store remains present with
    an unknown anchor, so a corpus anchor cannot conceal an unreadable store.
    """
    from daecore.memory.facet_restamp import read_store_meta
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.paths import store_presence
    from daecore.storage.database import StoreFsUnsafeError

    presence, _ = store_presence(config)
    if presence != 'present':
        return None, presence != 'absent'
    try:
        # recovery_ro=True is the STRONGER read-only open (read-only URI,
        # query_only=ON, no WAL, never mints key material). `create=False` alone
        # still opens active/writable and can promote legacy key material, which
        # would violate this probe's read-only contract -- it runs from doctor,
        # boot detection, and update probes.
        store = MemoryStore(config, create=False, recovery_ro=True)
        try:
            return read_store_meta(store).get('classifier_version'), True
        finally:
            store.close()
    except StoreNotProvisionedError:
        return None, False
    except StoreFsUnsafeError:
        return None, True


def resolve_classifier_fingerprint(
    index_classifier_version: str | None,
    store_classifier_version: str | None,
    has_index: bool,
    *,
    has_store: bool,
) -> str | None:
    """Combine the index + store classifier anchors per the split-brain rule.

    - Both present: `memory reclassify` writes the anchor on BOTH sides, so a
      split-brain between them (one reconciled, the other not -- e.g. a
      reclassify crashed between the two writes) must never read as "current":
      a mismatch resolves to a guaranteed-mismatching ``None`` so the rule
      re-fires and both sides converge.
    - No index (memory-only workspace): `_anchor_classifier_version` writes
      ONLY the store anchor -- there is no corpus to stamp -- so requiring
      index==store would be permanently unsatisfiable and re-fire
      `memory reclassify` (growing its backup set) on EVERY update. Trust the
      store anchor alone; a crash before it is written leaves the OLD value,
      so the fail-safe re-fire still holds.
    - No store (corpus-only): trust the index anchor alone. Reclassification
      never provisions a memory store just to publish a second anchor.
    """
    if not has_store:
        return index_classifier_version if has_index else None
    if has_index:
        return (
            index_classifier_version
            if index_classifier_version == store_classifier_version
            else None
        )
    return store_classifier_version


def stored_fingerprints_for(config) -> dict[str, str | None]:
    """Read every rule's anchor from the index + memory-store meta of `config`.

    Composes the pure index reads (:func:`index_fingerprints`) with the
    store classifier read (:func:`store_classifier_state`); the two
    are split so a detection pass that must not open the store (the CLI
    dispatch preamble) can take the index axes alone. Taking an already-resolved
    `config` lets a caller that knows exactly which config it means -- the daemon
    surfacing pass observing the GLOBAL config it serves -- read fingerprints
    from that index/store instead of re-resolving from a workspace-launch
    environment, so eligibility, fingerprints, and planning all stay on
    one index/store.
    """
    fingerprints, index_classifier, has_index = index_fingerprints(config)
    store_classifier, has_store = store_classifier_state(config)
    fingerprints['classifier_version'] = resolve_classifier_fingerprint(
        index_classifier, store_classifier, has_index, has_store=has_store,
    )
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


def subjects_on_disk(config) -> frozenset[str]:
    """Which rule subjects exist as files: a pure path probe that opens nothing.

    Callers that only need "is anything installed to have drifted" use this
    instead of :func:`eligible_rules`, whose store-subject check has to open
    the store to tell an empty authority from one with records.
    """
    from daecore.paths import store_on_disk
    from daecore.storage.index.generations import index_exists

    present = set()
    if index_exists(config.index_path):
        present.add('index')
    if store_on_disk(config):
        present.add('store')
    return frozenset(present)


def eligible_rules(
    config, rules: tuple[ReconcileRule, ...] = RECONCILE_RULES,
) -> tuple[ReconcileRule, ...]:
    """Filter to existing artifacts and populated memory or corpus subjects.

    An empty index or store has no facets to migrate. Corpus includes both
    passages and parents, excluding generated-memory projection rows. Reads
    never provision absent state; unreadable populations are not called empty.
    """
    from daecore.paths import store_on_disk
    from daecore.storage.index.generations import index_exists

    subjects = {rule.subject for rule in rules}
    store_has_records = False
    if subjects & {'store', 'facets'} and store_on_disk(config):
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError

        try:
            store = MemoryStore(config, create=False, recovery_ro=True)
        except StoreNotProvisionedError:
            # The file disappeared between the path probe and the open.  That
            # is absence, not migration debt; the next pass re-observes it.
            pass
        else:
            try:
                store_has_records = store.has_records()
            finally:
                store.close()

    has_index = bool(subjects & {'index', 'facets'}) and index_exists(config.index_path)
    corpus_has_rows = False
    if 'facets' in subjects and has_index and not store_has_records:
        from daecore.storage.index import connections, metadata, schema

        conn = connections.open_db_readonly(config.index_path, allow_wal=True)
        try:
            # A schema rebuild precedes restamping. Old indexes need not have
            # today's parent/projection columns; reassess their population
            # after the schema owner has rebuilt the serving generation.
            if metadata.get_meta(conn, 'schema_version') == str(schema.SCHEMA_VERSION):
                corpus_has_rows = any(
                    conn.execute(f'SELECT 1 FROM {table} WHERE memory_id IS NULL LIMIT 1').fetchone() is not None
                    for table in ('chunks', 'chunk_parents')
                )
        finally:
            conn.close()
    present = {
        'index': has_index,
        # An empty authority has no records to restamp.  Daemon startup may
        # provision the database before the first remember, but existence
        # alone must not manufacture an operator migration.
        'store': store_has_records,
        'facets': store_has_records or corpus_has_rows,
    }
    # Strict indexing: construction validates subjects, and an unknown one
    # must fail loudly here too rather than default to "eligible".
    return tuple(rule for rule in rules if present[rule.subject])


def plan_current(config, *, verify_stamps: bool = False) -> tuple[ReconcileRule, ...]:
    """The complete live plan for `config`: eligible rules whose stored anchor
    differs from the installed package. One composed read for the callers that
    need the whole answer (installation readiness, the `_drift-plan` adapter,
    the daemon surfacing pass); detection passes that manage axes themselves
    compose the pieces directly. Explicit update verification also inspects
    incomplete record stamps through the reclassification owner; routine
    diagnostic polling stays on its bounded metadata path.
    """
    rules = eligible_rules(config)
    planned = tuple(
        plan_reconciliations(
            stored_fingerprints_for(config),
            package_fingerprints(rules, config),
            rules=rules,
        )
    )
    if verify_stamps and not planned:
        from daecore.memory.reclassification import owed_classifier_transition

        if owed_classifier_transition(config) is not None:
            return tuple(rule for rule in RECONCILE_RULES if rule.name == 'classifier')
    return planned


__all__ = [
    'RECONCILE_RULES',
    'ReconcileRule',
    'eligible_rules',
    'subjects_on_disk',
    'index_fingerprints',
    'package_fingerprints',
    'plan_current',
    'plan_reconciliations',
    'resolve_classifier_fingerprint',
    'store_classifier_state',
    'stored_fingerprints_for',
]
