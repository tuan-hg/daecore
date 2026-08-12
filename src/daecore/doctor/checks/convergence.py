"""Seed, reconcile, and uninstall convergence doctor checks.

These compare the active runtime against the pipx seed, stored fingerprints,
and the uninstall journal — the lifecycle states
where new code has landed but the runtime, index, or store has not yet
converged on it.
"""
from __future__ import annotations

import os
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding


def _check_pending_migrations(config) -> DoctorFinding:
    """WARN on pending data migrations; FAIL when eligible background retries gave up.

    Computes schema/embedder/classifier anchors against what the installed
    package expects, so
    an update that landed new code but has not reconciled the index/store
    surfaces here with a converge action. Escalates to FAIL when the daemon's
    auto-convergence has failed a *cheap* drifted rule
    ``RULE_FAILURE_ATTEMPTS_CAP`` times and stopped retrying it (recorded in
    ``reconcile-failures.json``): drift that background convergence can no
    longer clear needs its owning migration command. Every rule registered
    today is ``expensive``, so background auto-execution never fires and the
    FAIL branch is reserved for a future cheap rule — expensive drift always
    renders the WARN with its exact owner command. Operator-only expensive
    rules never claim a background failure merely because a stale historical
    failure row exists. SKIP on a fresh home — no eligible rule
    means nothing is installed to converge; the readers are get-only and never
    provision a store.
    """
    from daecore.cli.drift_commands import (
        _eligible_rules,
        _index_fingerprints,
        _package_fingerprints,
        _resolve_classifier_fingerprint,
        _store_classifier_version,
    )
    from daecore.cli.drift_planner import plan_reconciliations
    from daecore.daemon.drift_state import RULE_FAILURE_ATTEMPTS_CAP, read_rule_failures

    eligible = _eligible_rules(config)
    if not eligible:
        return DoctorFinding(
            'pending-migrations', 'SKIP', 'nothing installed to migrate',
        )
    index_axes, index_classifier, has_index = _index_fingerprints(config)
    stored = dict(index_axes)
    stored['classifier_version'] = _resolve_classifier_fingerprint(
        index_classifier, _store_classifier_version(config), has_index,
    )
    drifted = plan_reconciliations(
        stored, _package_fingerprints(eligible, config), rules=eligible,
    )
    if not drifted:
        return DoctorFinding(
            'pending-migrations', 'OK', 'stored fingerprints match the installed package',
        )
    names = ', '.join(rule.name for rule in drifted)
    commands = ', then '.join(
        f'`daecore {" ".join(rule.command)}`' for rule in drifted
    )
    failures = read_rule_failures()
    capped = [
        rule.name for rule in drifted
        if (
            rule.cost == 'cheap'
            and failures.get(rule.name, {}).get('attempts', 0)
            >= RULE_FAILURE_ATTEMPTS_CAP
        )
    ]
    if capped:
        capped_commands = ', then '.join(
            f'`daecore {" ".join(rule.command)}`'
            for rule in drifted
            if rule.name in capped
        )
        return DoctorFinding(
            'pending-migrations', 'FAIL',
            f'earlier background attempts failed for {", ".join(capped)} '
            f'{RULE_FAILURE_ATTEMPTS_CAP} times — run {capped_commands}',
            payload={
                'rules': [rule.name for rule in drifted],
                'commands': ['daecore ' + ' '.join(rule.command) for rule in drifted],
                'retry_capped': capped,
            },
        )
    return DoctorFinding(
        'pending-migrations', 'WARN',
        f'data migration required for {names} — run {commands}',
        payload={
            'rules': [rule.name for rule in drifted],
            'commands': ['daecore ' + ' '.join(rule.command) for rule in drifted],
            'retry_capped': [],
        },
    )


def _check_corpus_classifier_stamps(config) -> DoctorFinding:
    """WARN when the corpus predates the classifier and could be re-stamped.

    A corpus indexed before the classifier bundle was staged keeps the
    deterministic facet stamps it was built with. Advisory only — this names
    `memory reclassify --all`, which re-stamps corpus facets and generated
    memory without re-embedding. Doctor never runs that explicit offline
    operation and the advisory does not change the exit code.

    OK when the index already carries a classifier anchor (the healthy
    stamped state — previously folded into SKIP, so a `--all` run on a fully
    stamped corpus never showed this check passing). SKIP only when the
    question does not apply at all: no index to stamp, or no staged bundle to
    stamp with (deterministic stamps are the correct state for that install).
    Pure reads — no network, and no staging triggered by asking.
    """
    from daecore.cli.drift_commands import corpus_restamp_state

    state, text = corpus_restamp_state(config)
    if state == 'advised':
        return DoctorFinding('corpus-classifier-stamps', 'WARN', text)
    if state == 'stamped':
        return DoctorFinding(
            'corpus-classifier-stamps', 'OK',
            f'corpus facets stamped by classifier {text}',
        )
    return DoctorFinding(
        'corpus-classifier-stamps', 'SKIP',
        'no corpus re-stamp applies (no index or no staged classifier)',
    )


def _check_seed_drift() -> DoctorFinding:
    """Verify the pipx handoff protocol, then detect an externally newer seed.

    The entry stub redirects every invocation to ``runtime/current`` and
    exports its own venv path; an external ``pipx upgrade``/reinstall changes
    the seed but not the pointer, so without this check the newly installed
    code never runs AND nothing reports it. ``daecore update`` converges
    (installs side-by-side and flips as usual). The seed's full package version
    may be older by design: it is only a stable launcher, and update atomically
    refreshes its stdlib entry module. SKIP
    when the process was not launched through the pipx entry — direct venv
    runs, ``python -m daecore``, tests — where no seed identity exists. Pure
    filesystem probe: the seed's version is read from its dist-info directory
    name, never by importing from the foreign venv, and no network is touched.
    """
    from daecore.daemon import update

    seed_path = (os.environ.get(update.SEED_ENV_VAR) or '').strip()
    if not seed_path:
        return DoctorFinding(
            'seed-drift', 'SKIP',
            'not launched through the pipx entry; seed unknown',
        )
    seed = Path(seed_path)
    if update._seed_dist_version(seed) is None:
        return DoctorFinding(
            'seed-drift', 'SKIP',
            f'could not read the seed version at {seed_path}',
        )
    entry = update._entry_module_path(seed, require_existing=True)
    protocol = update._entry_protocol(entry) if entry is not None else None
    expected = update._expected_launcher_protocol()
    if protocol != expected:
        return DoctorFinding(
            'seed-drift', 'WARN',
            f'the stable pipx launcher uses protocol '
            f'{protocol if protocol is not None else "unreadable"}; runtime '
            f'protocol {expected} is required — run `daecore update` to '
            'refresh and verify the launcher handoff',
        )
    drift = update.detect_seed_drift()
    if drift is not None:
        return DoctorFinding(
            'seed-drift', 'WARN',
            f'the pipx-installed daecore {drift.seed_version} is newer than '
            f'the active runtime {drift.active_version} — an external install '
            'changed the seed; run `daecore update` to converge',
        )
    return DoctorFinding(
        'seed-drift', 'OK',
        f'stable launcher protocol {protocol} hands off to the active runtime; '
        'the seed is not a second Daecore runtime',
    )


def _check_uninstall_recovery() -> DoctorFinding:
    """Inspect the external uninstall journal even when the home is absent."""
    from daecore.daemon.uninstall_transaction import (
        TransactionIntegrityError,
        read_uninstall_transaction,
    )

    try:
        record = read_uninstall_transaction()
    except TransactionIntegrityError as exc:
        return DoctorFinding(
            'uninstall-recovery',
            'FAIL',
            f'uninstall recovery journal is invalid: {exc}; rerun the exact '
            '`daecore uninstall` or `daecore install` operation to recover; '
            'do not delete the journal as a stale lock',
        )
    if record is None:
        return DoctorFinding(
            'uninstall-recovery',
            'OK',
            'no uninstall transaction requires recovery',
        )
    if record.phase == 'complete':
        if record.disposition in {'uninstalled', 'purged'}:
            return DoctorFinding(
                'uninstall-recovery',
                'SKIP',
                f'Daecore is {record.disposition}; `daecore install` clears the '
                'startup fence only after rebuilding the home',
            )
        return DoctorFinding(
            'uninstall-recovery',
            'OK',
            f'uninstall transaction completed ({record.disposition})',
        )
    if record.phase == 'prepared':
        return DoctorFinding(
            'uninstall-recovery',
            'WARN',
            'an uninstall was prepared but not committed; the next guarded '
            'Daecore command will roll staging back automatically',
        )
    detail = f'; last error: {record.last_error}' if record.last_error else ''
    return DoctorFinding(
        'uninstall-recovery',
        'FAIL',
        f'a committed uninstall requires automatic roll-forward '
        f'(phase={record.phase}, scope={record.intent.get("scope")}){detail}; '
        'rerun `daecore uninstall` or `daecore install`; do not delete the '
        'journal as a stale lock',
    )
