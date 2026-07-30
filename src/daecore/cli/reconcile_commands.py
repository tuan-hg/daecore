"""`daecore reconcile` -- run the reconciliations a fingerprint diff requires.

Both `daecore update` paths (in-process POSIX, the detached
Windows updater) invoke this verb post-install: there is exactly ONE
planner (`cli.update_reconcile.plan_reconciliations`) and one executor (this
module), so a future fingerprint is added to the registry, never duplicated
into `update`'s control flow.

Anchor ownership: this module does NOT write any meta anchor itself. Each
underlying command owns its own anchor-on-success write, atomically with the
work it did (`build_global_index` writes `schema_version` +
`embedder_model` inside its publication; `cmd_reclassify` writes
`classifier_version` on an `--all` run -- see
`daecore.cli.memory_commands._anchor_classifier_version`). That anchor-on-
success-only discipline (so a FAILED reconcile leaves the OLD anchor and
the next run re-attempts) falls out of each command's existing transactional
contract instead of needing a second, potentially-divergent write here.
"""
from __future__ import annotations

import argparse
import os
import sys

from daecore import term
from daecore.cli import exit_codes
from daecore.cli.common import _load_config
from daecore.cli.update_reconcile import (
    CORPUS_RESTAMP_ADVISORY,
    RECONCILE_RULES,
    ReconcileRule,
    corpus_restamp_advised,
    plan_reconciliations,
)


def _index_fingerprints(config) -> tuple[dict[str, str | None], str | None, bool]:
    """Read the index-side anchors with pure reads that never open the store.

    Returns ``(fingerprints, index_classifier_version, has_index)`` where
    ``fingerprints`` holds ``schema_version`` + ``embedder_model``. The index's
    classifier anchor is returned SEPARATELY (not folded in) because the final
    classifier fingerprint also depends on the store side -- see
    :func:`_resolve_classifier_fingerprint`. On a memory-only workspace (no
    corpus index) the fingerprints are ``None`` and ``has_index`` is False.

    This is the axis set a detection pass that must not touch the encrypted
    store (the CLI dispatch preamble) takes alone.
    """
    from daecore import storage
    from daecore.config.schema import _effective_embedder_max_seq
    from daecore.storage.index_generations import index_exists

    fingerprints: dict[str, str | None] = {
        'schema_version': None,
        'embedder_model': None,
    }
    if not index_exists(config.index_path):
        return fingerprints, None, False
    conn = storage.open_db(config.index_path)
    try:
        fingerprints['schema_version'] = storage.get_meta(conn, 'schema_version')
        # Composite (model|maxseq) to MIRROR `_embedder_package_fp`: fold the
        # stored embedder's dense clamp in so the reconcile fingerprint is
        # geometry-aware. The index persists only the bare model id, so the
        # clamp is re-derived from the CURRENT registry spec of that model --
        # which means the reconcile registry catches a model SWAP (id
        # differs), while a model-id-stable clamp change is caught by
        # `Config.index_signature()` (config_hash / `_index_is_stale`), not
        # here. Deriving both sides through the same helper keeps a
        # steady-state index matching, so no spurious reconcile is planned.
        stored_embedder = storage.get_meta(conn, 'embedder_model')
        fingerprints['embedder_model'] = (
            f'{stored_embedder}|maxseq={_effective_embedder_max_seq(stored_embedder)}'
            if stored_embedder is not None else None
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
    from daecore.memory import MemoryStore
    from daecore.memory.facet_restamp import read_store_meta
    from daecore.memory.store import StoreNotProvisionedError
    from daecore.paths import store_on_disk
    from daecore.storage.fs_safety import StoreFsUnsafeError

    if not store_on_disk(config):
        return None
    try:
        # recovery_ro=True is the STRONGER read-only open (read-only URI,
        # query_only=ON, no WAL, never mints key material). `create=False` alone
        # still opens active/writable and can promote legacy key material, which
        # would violate this probe's read-only contract -- it runs from doctor,
        # boot detection, and `reconcile --check`.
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

    Delegates to ``comprehension_classifier.available()``, which honors the
    ``DAECORE_COMPREHENSION_CLASSIFIER_DIR`` override FIRST and falls back to
    the staged bundle — the same precedence the write path stamps with. A
    staged-dir-only probe was blind to bring-your-own-bundle installs (the
    exact configuration the env var documents as the classifier opt-in), so
    the restamp advisory and the `corpus-classifier-stamps` doctor check
    could never fire on the one install shape where they matter.

    Offline-safe: ``available()`` never downloads — this runs from doctor and
    `reconcile --check`, where provisioning would be a side effect of a
    read-only question. An unavailable classifier module reads as not staged.
    """
    try:
        from daecore.inference.comprehension_classifier import available
        return bool(available())
    except Exception:  # noqa: BLE001 — an unreadable bundle is simply "not staged"
        return False


def corpus_restamp_advisory(config) -> str | None:
    """The corpus re-stamp suggestion for `config`, or None when it does not apply.

    Resolves the two facts :func:`corpus_restamp_advised` compares (the index's
    classifier anchor, whether the bundle is staged) and returns the operator
    message. Advisory: no caller acts on it.
    """
    _fingerprints, index_classifier_version, has_index = _index_fingerprints(config)
    if corpus_restamp_advised(
        has_index=has_index,
        index_classifier_version=index_classifier_version,
        bundle_staged=_classifier_bundle_staged(),
    ):
        return CORPUS_RESTAMP_ADVISORY
    return None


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
    """Build the minimal namespace needed by an in-process reconcile action."""
    ns = argparse.Namespace(config=getattr(args, 'config', None))
    for key, value in overrides.items():
        setattr(ns, key, value)
    return ns


def _run_rule(rule: ReconcileRule, args, config=None, *, flow=None) -> int:
    """Run one planned rule's reconcile action in-process. Each of
    `cmd_refresh` / `cmd_reclassify` renders subordinate detail through
    ``flow``. The owning reconcile lifecycle retains the only command header,
    dependency-order phase kinds, and terminal verdict.

    `config`, when given (the daemon convergence pass), is the already-resolved
    config each underlying command reconciles against -- so a workspace-launch
    environment can never redirect the rebuild to a different index/store than
    the pass planned. The operator verb passes None and each command resolves
    its own config from `args` as before.
    """
    from daecore.cli.retrieval_commands import cmd_refresh

    if rule.name in {'schema', 'embedder'}:
        return cmd_refresh(
            _args_for(args, rebuild_global=True, reembed_only=False),
            config_override=config,
            connected=True,
            flow=flow,
        )
    if rule.name == 'classifier':
        raise ValueError(
            'classifier restamp is an explicit offline operation; run '
            '`daecore memory reclassify --all`'
        )
    raise ValueError(f'unknown reconcile rule: {rule.name}')  # pragma: no cover - registry is closed


_RECONCILE_JSON_SCHEMA = 1


def _emit_reconcile_json(plan) -> int:
    """Machine-contract surface: the plan as a versioned JSON object.

    Reports drift without ever executing (``--json`` implies ``--check``);
    exit mirrors the styled ``--check`` code so a consumer can key on either
    the code or the ``drift`` field. Payload evolves additive-only.
    """
    from daecore.cli import machine

    machine.emit_success({
        'drift': bool(plan),
        'planned': [
            {'name': rule.name, 'cost': rule.cost, 'command': list(rule.command)}
            for rule in plan
        ],
    }, schema_version=_RECONCILE_JSON_SCHEMA)
    return exit_codes.DRIFT if plan else exit_codes.OK


def cmd_reconcile(args) -> int:
    """Derive, from the stored-vs-package fingerprint diff, which
    reconciliations are required and run them -- fingerprint-derived, with no
    per-release branch. Every planned rule renders a visible TUI step with
    its cost tag; ``--check`` prints the plan and exits without running
    anything; ``--json`` emits the plan as a versioned JSON object (implies
    ``--check``). A no-diff run plans and runs nothing.
    """
    as_json = getattr(args, 'json', False)
    try:
        config = _load_config(args)
        rules = _eligible_rules(config)
        stored = _stored_fingerprints_for(config)
        package = _package_fingerprints(rules, config)
        plan = plan_reconciliations(stored, package, rules=rules)
    except Exception as exc:  # noqa: BLE001 — a --json probe must fail as JSON,
        # not as a traceback, so a machine consumer always parses an envelope.
        if as_json:
            from daecore.cli import machine
            machine.emit_error(str(exc), schema_version=_RECONCILE_JSON_SCHEMA)
            return exit_codes.FAILED
        raise

    if as_json:
        return _emit_reconcile_json(plan)

    if not plan:
        _emit_corpus_restamp_advisory(config)
        term.summary('nothing to reconcile', ok=True, stream=sys.stdout)
        return exit_codes.OK

    if getattr(args, 'check', False):
        term.header('daecore reconcile', f'{len(plan)} planned', stream=sys.stdout)
        for rule in plan:
            term.step(
                'warn', rule.name,
                detail=f"cost={rule.cost}  ->  daecore {' '.join(rule.command)}",
                stream=sys.stdout,
            )
        _emit_corpus_restamp_advisory(config)
        term.summary(
            f'{len(plan)} reconcile(s) planned -- --check, nothing run',
            ok=True, stream=sys.stdout,
        )
        # Exit-code contract: --check reports detected-but-unfixed drift as
        # exit 3 (DRIFT) -- distinct from 0 (nothing planned) and 1 (failure)
        # -- so callers (`update`'s post-install probe, CI) can key on it
        # without parsing output.
        return exit_codes.DRIFT

    # Serialize execution against the daemon's auto-reconcile and any other
    # reconcile (including `update`'s post-install subprocess, which shells
    # out to this same verb) via the shared `reconcile.lock`. A second entrant
    # defers rather than double-running -- two concurrent refreshes would each
    # build a generational index and one would be wasted. Planning above is
    # lock-free; only the executing path contends.
    connected_child = os.environ.get('DAECORE_CLI_PARENT_FLOW') == '1'
    lifecycle = (
        term.child_flow(stream=sys.stdout)
        if connected_child
        else term.lifecycle('daecore reconcile', stream=sys.stdout)
    )
    with lifecycle as flow:
        flow.stage(
            'resolved',
            'Resolve fingerprint drift',
            detail=f'{len(plan)} reconciliation(s)',
        )
        for rule in plan:
            term.step(
                'info', rule.name,
                detail=f"cost={rule.cost}  ->  daecore {' '.join(rule.command)}",
                stream=sys.stdout,
            )
        _emit_corpus_restamp_advisory(config)

        from daecore.daemon.convergence import reconcile_lock_path
        from daecore.daemon.filelock import acquire_held_lock
        flow.stage('preflight', 'Acquire reconcile lock', detail='single writer')
        lock = acquire_held_lock(reconcile_lock_path())
        if lock is None:
            _emit_reconcile_deferred([rule.name for rule in plan])
            flow.finish(
                'partial',
                detail='another reconcile is running; fingerprint drift remains',
            )
            return exit_codes.DRIFT

        # A clean operator reconcile also clears any daemon-recorded backoff /
        # retry-cap for the rules it fixes: doctor's reconcile-drift FAIL tells the
        # operator to run `daecore reconcile` because "it clears the backoff and
        # retries", and the daemon convergence executor is otherwise the ONLY writer
        # of this file. Reading + writing it here, under the shared reconcile.lock
        # this path already holds, keeps that a single-writer-at-a-time discipline.
        from daecore.daemon.drift_state import (
            clear_rule_failure,
            read_rule_failures,
            write_rule_failures,
        )

        overall_rc = 0
        manual_pending = False
        failures = read_rule_failures()
        try:
            for rule in plan:
                if rule.name == 'classifier':
                    manual_pending = True
                    term.step(
                        'warn',
                        'classifier',
                        detail=(
                            'offline maintenance required; run '
                            '`daecore memory reclassify --all` explicitly'
                        ),
                        stream=sys.stdout,
                    )
                    continue
                flow.stage(
                    'apply',
                    f'Run {rule.name} reconciliation',
                    detail=f'cost={rule.cost}',
                )
                try:
                    # The delegated commands own their detailed output and may
                    # start their own live renderer. Clear this rail's active row
                    # for the whole call so nested output cannot interleave it.
                    with term.suspend_live_output(stream=sys.stdout):
                        rc = _run_rule(
                            rule,
                            args,
                            flow=term.child_flow(stream=sys.stdout),
                        )
                except Exception as exc:  # noqa: BLE001 - isolate rule failures
                    term.step('fail', rule.name, detail=str(exc), stream=sys.stdout)
                    overall_rc = 1
                    continue
                if rc != 0:
                    term.step('fail', rule.name, detail=f'exit {rc}', stream=sys.stdout)
                    overall_rc = 1
                else:
                    term.step('ok', rule.name, stream=sys.stdout)
                    if rule.name in failures:
                        failures = clear_rule_failure(failures, rule.name)
                        write_rule_failures(failures)
        finally:
            lock.release()

        flow.stage(
            'verify',
            'Verify reconciliation receipts',
            detail=(
                'all anchors converged'
                if overall_rc == 0 and not manual_pending
                else 'classifier restamp remains an explicit operator action'
                if overall_rc == 0
                else 'one or more anchors remain stale'
            ),
        )
        flow.finish(
            'complete'
            if overall_rc == 0 and not manual_pending
            else 'partial'
            if overall_rc == 0
            else 'failed',
            detail=(
                'all fingerprints match expected state'
                if overall_rc == 0 and not manual_pending
                else 'classifier restamp requires offline maintenance'
                if overall_rc == 0
                else 'one or more fingerprints still drift'
            ),
        )
        return (
            exit_codes.DRIFT
            if overall_rc == 0 and manual_pending
            else overall_rc
        )


def _emit_corpus_restamp_advisory(config) -> None:
    """Print the corpus re-stamp suggestion when it applies, else stay silent.

    Rendered as a step, never as a planned rule: it changes no exit code and
    runs nothing. Fail-soft — an advisory that cannot be resolved must not
    fail a reconcile that otherwise succeeded.
    """
    try:
        advisory = corpus_restamp_advisory(config)
    except Exception:  # noqa: BLE001 — a suggestion never fails the command
        return
    if advisory:
        term.step(
            'warn', 'corpus classifier stamps', detail=advisory, stream=sys.stdout,
        )


def _emit_reconcile_deferred(rules: list[str]) -> None:
    """Record that an operator/update reconcile skipped on a held lock -- best-effort."""
    try:
        from daecore.observability.event_log import append_daemon_event
        append_daemon_event('reconcile.deferred', 'info', reason='lock-held', rules=rules)
    except Exception:  # noqa: BLE001 -- a log hiccup never fails the command
        pass


__all__ = ['cmd_reconcile']
