"""Internal fingerprint probes and package-data migration routing.

The public owners are ``refresh --all`` for index semantics and ``memory
reclassify --all`` for stored facets. This module supplies their shared,
read-only drift evidence plus an internal action adapter for daemon policy;
it is deliberately not a user-facing wrapper command.

Anchor ownership: this module does NOT write any meta anchor itself. Each
underlying command owns its own anchor-on-success write, atomically with the
work it did (`build_global_index` writes `schema_version` +
`embedder_model` inside its publication; `cmd_reclassify` writes
`classifier_version` on an `--all` run -- see
`daecore.cli.memory_commands._anchor_classifier_version`). That anchor-on-
success-only discipline (so a FAILED owner command leaves the OLD anchor and
the next run re-attempts) falls out of each command's existing transactional
contract instead of needing a second, potentially-divergent write here.
"""
from __future__ import annotations

import argparse

from daecore.cli import exit_codes
from daecore.cli.common import _load_config
from daecore.cli.drift_planner import (
    CORPUS_RESTAMP_ADVISORY,
    RECONCILE_RULES,
    ReconcileRule,
    corpus_restamp_advised,
    plan_reconciliations,
)


def _index_fingerprints(config) -> tuple[dict[str, str | None], str | None, bool]:
    """Read the index-side anchors with pure reads that never open the store.

    Returns ``(fingerprints, index_classifier_version, has_index)`` where
    ``fingerprints`` holds ``schema_version`` + ``embedder_fingerprint`` +
    the complete embedding execution identity. The index's
    classifier anchor is returned SEPARATELY (not folded in) because the final
    classifier fingerprint also depends on the store side -- see
    :func:`_resolve_classifier_fingerprint`. On a memory-only workspace (no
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


def _store_classifier_version(config) -> str | None:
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
        # boot detection, Doctor, and the update handoff probe.
        return read_store_meta(
            MemoryStore(config, create=False, recovery_ro=True)
        ).get('classifier_version')
    except (StoreNotProvisionedError, StoreFsUnsafeError):
        return None


def _resolve_classifier_fingerprint(
    index_classifier_version: str | None,
    store_classifier_version: str | None,
    has_index: bool,
) -> str | None:
    """Combine the index + store classifier anchors per the split-brain rule.

    - Index present: `reclassify --all` writes the anchor on BOTH sides, so a
      split-brain between them (one reconciled, the other not -- e.g. a
      reclassify crashed between the two writes) must never read as "current":
      a mismatch resolves to a guaranteed-mismatching ``None`` so the rule
      re-fires and both sides converge.
    - No index (memory-only workspace): `_anchor_classifier_version` writes
      ONLY the store anchor -- there is no corpus to stamp -- so requiring
      index==store would be permanently unsatisfiable and re-fire
      `reclassify --all` (growing its backup set) on EVERY update. Trust the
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


def _classifier_bundle_staged() -> bool:
    """True when a classifier is resolvable and loadable on this install.

    Delegates to ``classifier.available()``, the sole managed-bundle serving
    authority.

    Offline-safe: ``available()`` never downloads — this runs from doctor and
    Doctor and update handoff probes, where provisioning would be a side effect of a
    read-only question. An unavailable classifier module reads as not staged.
    """
    try:
        from daecore.inference.classifier import available
        return bool(available())
    except Exception:  # noqa: BLE001 — an unreadable bundle is simply "not staged"
        return False


def corpus_restamp_state(config) -> tuple[str, str | None]:
    """Corpus classifier-stamp state for `config`.

    Returns one of:
      ``('advised', advisory_text)`` — the corpus predates the classifier and
      `memory reclassify --all` would re-stamp it;
      ``('stamped', version)`` — the index carries a classifier anchor and the
      bundle is staged (the healthy stamped state);
      ``('not-applicable', None)`` — no index, or no staged bundle, so the
      deterministic stamps are the correct state for this install.
    """
    _fingerprints, index_classifier_version, has_index = _index_fingerprints(config)
    staged = _classifier_bundle_staged()
    if corpus_restamp_advised(
        has_index=has_index,
        index_classifier_version=index_classifier_version,
        bundle_staged=staged,
    ):
        return ('advised', CORPUS_RESTAMP_ADVISORY)
    if has_index and staged and index_classifier_version:
        return ('stamped', str(index_classifier_version))
    return ('not-applicable', None)


def corpus_restamp_advisory(config) -> str | None:
    """The corpus re-stamp suggestion for `config`, or None when it does not apply.

    Resolves the two facts :func:`corpus_restamp_advised` compares (the index's
    classifier anchor, whether the bundle is staged) and returns the operator
    message. Advisory: no caller acts on it.
    """
    state, advisory = corpus_restamp_state(config)
    return advisory if state == 'advised' else None


def _stored_fingerprints_for(config) -> dict[str, str | None]:
    """Read every rule's anchor from the index + memory-store meta of `config`.

    Composes the pure index reads (:func:`_index_fingerprints`) with the
    store-gated classifier read (:func:`_store_classifier_version`); the two
    are split so a detection pass that must not open the store (the CLI
    dispatch preamble) can take the index axes alone. Taking an already-resolved
    `config` lets a caller that knows exactly which config it means -- the daemon
    convergence pass converging the GLOBAL config it serves -- read fingerprints
    from that index/store instead of re-resolving from a workspace-launch
    environment, so eligibility, fingerprints, and rule execution all stay on
    one index/store.
    """
    fingerprints, index_classifier_version, has_index = _index_fingerprints(config)
    store_classifier_version = _store_classifier_version(config)
    fingerprints['classifier_version'] = _resolve_classifier_fingerprint(
        index_classifier_version, store_classifier_version, has_index,
    )
    return fingerprints


def _stored_fingerprints(args) -> dict[str, str | None]:
    """`_stored_fingerprints_for` against the config `args` resolves to."""
    return _stored_fingerprints_for(_load_config(args))


def _package_fingerprints(
    rules: tuple[ReconcileRule, ...], config=None,
) -> dict[str, str | None]:
    """Package-expected anchors for each rule.

    `config`, when given (the daemon convergence pass), is threaded to each
    rule's `package_fp` so the config-dependent ones (embedder) resolve from the
    SAME config the stored side read -- not the ambient workspace-launch env.
    Otherwise a workspace-launched daemon compares a global stored anchor
    against a workspace package anchor and loops a false embedder-rebuild.
    """
    return {rule.meta_key: rule.package_fp(config) for rule in rules}


def _eligible_rules(
    config, rules: tuple[ReconcileRule, ...] = RECONCILE_RULES,
) -> tuple[ReconcileRule, ...]:
    """Filter the registry to rules whose subject exists on disk.

    Absence is not drift: a home with no index gives the schema/embedder
    rules nothing to converge, and a home with no store gives the classifier
    rule nothing to reclassify. Planning those rules anyway reports drift on
    a system that was never installed — and their commands would provision
    state as a side effect of what the caller meant as a read-only probe.
    The None-anchor fail-safe in `plan_reconciliations` (a missing anchor
    always mismatches) still applies whenever the subject DOES exist, so a
    crashed half-reconcile keeps re-firing. Both probes are pure path checks.
    """
    from daecore.paths import store_on_disk
    from daecore.storage.index_generations import index_exists

    present = {
        'index': index_exists(config.index_path),
        'store': store_on_disk(config),
    }
    return tuple(rule for rule in rules if present.get(rule.subject, True))


def _args_for(args, **overrides) -> argparse.Namespace:
    """Build the minimal namespace needed by an internal migration action."""
    del args  # configuration resolves through the authority file only
    ns = argparse.Namespace()
    for key, value in overrides.items():
        setattr(ns, key, value)
    return ns


def _run_rule(rule: ReconcileRule, args, config=None, *, flow=None) -> int:
    """Run one planned migration action in-process.
    ``cmd_refresh`` and ``cmd_reclassify`` render subordinate detail through
    ``flow`` so a daemon-owned caller can compose the lifecycle without adding
    another public command header.

    `config`, when given (the daemon convergence pass), is the already-resolved
    config each underlying command reconciles against -- so a workspace-launch
    environment can never redirect the rebuild to a different index/store than
    the pass planned. The operator verb passes None and each command resolves
    its own config from ``args`` as before.
    """
    from daecore.cli.retrieval_commands import cmd_refresh

    if rule.command == ['refresh', '--all']:
        return cmd_refresh(
            _args_for(args, rebuild_global=True, reembed_only=False),
            config_override=config,
            connected=True,
            flow=flow,
        )
    if rule.command == ['memory', 'reclassify', '--all']:
        raise ValueError(
            'classifier restamp is an explicit offline operation; run '
            '`daecore memory reclassify --all`'
        )
    raise ValueError(f'unknown migration rule: {rule.name}')  # pragma: no cover - registry is closed


_DRIFT_JSON_SCHEMA = 1


def cmd_drift_plan(args) -> int:
    """Emit the new runtime's read-only migration plan for update handoff.

    This is a host-internal JSON bridge, hidden from every help inventory. It
    exists because the process performing a side-by-side update still has the
    old package imported and must ask the newly installed runtime which of its
    own semantic fingerprints differ.
    """
    try:
        config = _load_config(args)
        rules = _eligible_rules(config)
        plan = plan_reconciliations(
            _stored_fingerprints_for(config),
            _package_fingerprints(rules, config),
            rules=rules,
        )
    except Exception as exc:  # noqa: BLE001 - internal machine boundary
        from daecore.cli import machine

        machine.emit_error(str(exc), schema_version=_DRIFT_JSON_SCHEMA)
        return exit_codes.FAILED
    return _emit_drift_json(plan)


def _emit_drift_json(plan) -> int:
    """Machine-contract surface: the plan as a versioned JSON object.

    Reports drift without ever executing. The internal caller can key on the
    exit code or the ``drift`` field. Payload evolves additive-only.
    """
    from daecore.cli import machine

    machine.emit_success({
        'drift': bool(plan),
        'planned': [
            {'name': rule.name, 'cost': rule.cost, 'command': list(rule.command)}
            for rule in plan
        ],
    }, schema_version=_DRIFT_JSON_SCHEMA)
    return exit_codes.DRIFT if plan else exit_codes.OK


__all__ = ['cmd_drift_plan']
