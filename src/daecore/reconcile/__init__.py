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

    `subject` names the on-disk artifact this rule converges ('index' or
    'store'). A rule is only ELIGIBLE for planning when its subject exists:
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
    subject: str  # 'index' | 'store' — required; validated at construction

    def __post_init__(self) -> None:
        # An unknown subject would silently pass the absence-is-not-drift
        # eligibility filter and plan against a home that has nothing to
        # converge; refuse it at construction instead.
        if self.subject not in _KNOWN_SUBJECTS:
            raise ValueError(
                f"reconcile rule {self.name!r} declares unknown subject "
                f"{self.subject!r}; known subjects: {sorted(_KNOWN_SUBJECTS)}"
            )


_KNOWN_SUBJECTS = frozenset({'index', 'store'})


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
    from daecore import storage
    from daecore.storage.index_generations import index_exists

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
    conn = storage.open_db(config.index_path)
    try:
        fingerprints['schema_version'] = storage.get_meta(conn, 'schema_version')
        fingerprints['embedder_fingerprint'] = storage.get_meta(
            conn,
            'embedder_fingerprint',
        )
        fingerprints['embed_compat_contract'] = storage.get_meta(
            conn,
            'embed_compat_contract',
        )
        fingerprints['corpus_embed_provider'] = storage.get_meta(
            conn, 'corpus_embed_provider',
        )
        fingerprints['corpus_embed_realization'] = storage.get_meta(
            conn, 'corpus_embed_realization',
        )
        fingerprints['query_embed_realization'] = storage.get_meta(
            conn, 'query_embed_realization',
        )
        index_classifier_version = storage.get_meta(conn, 'classifier_version')
    finally:
        conn.close()
    return fingerprints, index_classifier_version, True


def store_classifier_version(config) -> str | None:
    """Read the classifier anchor from the memory store, get-only.

    ``create=False`` (open-existing): a broad home probe may find a
    project-scoped audit store while the installation-global memory store is
    absent. Open-existing raises rather than provisioning a fresh encrypted
    authority inside what must stay a read-only probe. An absent,
    unprovisioned, or unsafe store reads as no anchor.
    """
    from daecore.memory.facet_restamp import read_store_meta
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.paths import store_on_disk
    from daecore.storage.fs_safety import StoreFsUnsafeError

    if not store_on_disk(config):
        return None
    try:
        # recovery_ro=True is the STRONGER read-only open (read-only URI,
        # query_only=ON, no WAL, never mints key material). `create=False` alone
        # still opens active/writable and can promote legacy key material, which
        # would violate this probe's read-only contract -- it runs from doctor,
        # boot detection, and update probes.
        store = MemoryStore(config, create=False, recovery_ro=True)
        try:
            return read_store_meta(store).get('classifier_version')
        finally:
            store.close()
    except (StoreNotProvisionedError, StoreFsUnsafeError):
        return None


def resolve_classifier_fingerprint(
    index_classifier_version: str | None,
    store_classifier_version: str | None,
    has_index: bool,
) -> str | None:
    """Combine the index + store classifier anchors per the split-brain rule.

    - Index present: `memory reclassify` writes the anchor on BOTH sides, so a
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
    """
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
    store-gated classifier read (:func:`store_classifier_version`); the two
    are split so a detection pass that must not open the store (the CLI
    dispatch preamble) can take the index axes alone. Taking an already-resolved
    `config` lets a caller that knows exactly which config it means -- the daemon
    surfacing pass observing the GLOBAL config it serves -- read fingerprints
    from that index/store instead of re-resolving from a workspace-launch
    environment, so eligibility, fingerprints, and planning all stay on
    one index/store.
    """
    fingerprints, index_classifier, has_index = index_fingerprints(config)
    fingerprints['classifier_version'] = resolve_classifier_fingerprint(
        index_classifier, store_classifier_version(config), has_index,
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
    from daecore.storage.index_generations import index_exists

    present = set()
    if index_exists(config.index_path):
        present.add('index')
    if store_on_disk(config):
        present.add('store')
    return frozenset(present)


def eligible_rules(
    config, rules: tuple[ReconcileRule, ...] = RECONCILE_RULES,
) -> tuple[ReconcileRule, ...]:
    """Filter the registry to rules whose subject exists on disk.

    Absence is not drift: a home with no index gives the schema/embedder
    rules nothing to converge, and a home with no store gives the classifier
    rule nothing to reclassify. Planning those rules anyway reports drift on
    a system that was never installed — and their commands would provision
    state as a side effect of what the caller meant as a read-only probe.
    The None-anchor fail-safe in :func:`plan_reconciliations` (a missing
    anchor always mismatches) still applies whenever the subject DOES exist,
    so a crashed half-reconcile keeps re-firing. Both probes are pure path
    checks.
    """
    from daecore.paths import store_on_disk
    from daecore.storage.index_generations import index_exists

    subjects = {rule.subject for rule in rules}
    store_present = 'store' in subjects and store_on_disk(config)
    store_has_records = False
    if store_present:
        from daecore.memory.store import MemoryStore, StoreNotProvisionedError

        try:
            store = MemoryStore(config, create=False, recovery_ro=True)
        except StoreNotProvisionedError:
            # The file disappeared between the path probe and the open.  That
            # is absence, not migration debt; the next pass re-observes it.
            store_present = False
        else:
            try:
                store_has_records = store.has_records()
            finally:
                store.close()

    present = {
        'index': 'index' in subjects and index_exists(config.index_path),
        # An empty authority has no records to restamp.  Daemon startup may
        # provision the database before the first remember, but existence
        # alone must not manufacture an operator migration.
        'store': store_present and store_has_records,
    }
    # Strict indexing: construction validates subjects, and an unknown one
    # must fail loudly here too rather than default to "eligible".
    return tuple(rule for rule in rules if present[rule.subject])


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
    'store_classifier_version',
    'stored_fingerprints_for',
]
