"""Update, seed, reconcile, and uninstall convergence doctor checks.

These compare the installed package against published releases, the pipx
seed, stored fingerprints, and the uninstall journal — the lifecycle states
where new code has landed but the runtime, index, or store has not yet
converged on it.
"""
from __future__ import annotations

import os
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding

# doctor runs foreground/interactively, so its PyPI poll uses a tighter timeout
# than the daemon-bootstrap default (auto_update.POLL_TIMEOUT_SEC): a slow or
# black-holed network must never stall a health run for the full bootstrap budget.
# (urlopen's timeout does not bound DNS resolution, so a DNS black-hole is a
# residual worst case — the check is fail-soft to SKIP regardless.)
_DOCTOR_UPDATE_POLL_TIMEOUT_SEC = 3.0


def _check_update_available(config) -> DoctorFinding:
    """INFO when a newer daecore release is published on PyPI.

    Gated on the same opt-in the daemon's background updater uses
    (``auto_update.auto_update_enabled``): a plain ``daecore doctor`` run must
    stay local by default, so with update polling disabled — the out-of-the-box
    state — this returns SKIP before touching the network at all. Enabling
    polling (``daecore update --auto on``, ``[update] auto = true`` in
    daecore.toml, or the ``DAECORE_AUTO_UPDATE`` operator override) restores
    the poll below.

    Pure version comparison — NEVER the currency/template-drift probe that
    ``update --check`` runs: that probe's host-template-drift arm reports
    "update available" forever once any host config drifts, independent of the
    published version. This check compares only the installed version against
    the PyPI latest, so it is quiet unless a genuinely newer package exists.

    One compatibility policy, shared with the updater: a newer COMPATIBLE
    release (same major, and same minor under 0.x) is "available" with the
    plain ``daecore update`` next-action (which installs it); a newer release
    that crosses a breaking boundary (cross-major, or cross-minor under 0.x) is
    reported with the explicit ``--source daecore==X`` next-action, because the
    bare verb refuses to cross that boundary on its own — never silently claimed
    "current", never a next-action that would not work. The network poll is fail-soft with a
    short timeout: offline, an unreachable index, or an unparseable version
    all resolve to SKIP. The status is only ever INFO / SKIP / OK, so this
    check can never move the doctor exit code either way.
    """
    from daecore.daemon import auto_update

    if not auto_update.auto_update_enabled(config=config):
        return DoctorFinding(
            'update-available', 'SKIP',
            'update polling disabled (enable with `daecore update --auto on`)',
        )

    installed = auto_update._current_package_version()
    try:
        poll = auto_update.poll_pypi_latest(timeout_sec=_DOCTOR_UPDATE_POLL_TIMEOUT_SEC)
    except Exception as exc:  # noqa: BLE001 — a network poll is best-effort
        return DoctorFinding(
            'update-available', 'SKIP',
            f'could not reach PyPI ({type(exc).__name__})',
        )
    if poll.error or not poll.latest_version:
        return DoctorFinding(
            'update-available', 'SKIP',
            f'could not resolve the latest version ({poll.error or "no version returned"})',
        )
    latest = poll.latest_version
    try:
        newer = (
            auto_update.parse_version_tuple(latest)
            > auto_update.parse_version_tuple(installed)
        )
        same_major = auto_update.is_same_major(latest, installed)
    except Exception:  # noqa: BLE001 — an unparseable version is not a failure
        return DoctorFinding(
            'update-available', 'SKIP',
            f'could not compare versions (installed {installed}, latest {latest})',
        )
    if newer and same_major:
        return DoctorFinding(
            'update-available', 'INFO',
            f'a newer daecore {latest} is published on PyPI (installed {installed}); '
            'run `daecore update`. This compares version numbers only — `daecore '
            'update` may report you are already current if your installed code '
            'already matches this release (a source-promoted runtime can leave '
            'the version string behind).',
        )
    if newer:
        return DoctorFinding(
            'update-available', 'INFO',
            f'daecore {latest} crosses a breaking version boundary '
            f'(installed {installed}; under 0.x a minor bump is breaking); '
            'review the changelog, then update explicitly with '
            f'`daecore update --source daecore=={latest}`',
        )
    return DoctorFinding(
        'update-available', 'OK', f'daecore {installed} is current',
    )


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

    SKIP whenever the suggestion does not apply: an already-stamped index, no
    index to stamp, or no staged bundle to stamp with (deterministic stamps
    are the correct state for that install). Pure reads — no network, and no
    staging triggered by asking.
    """
    from daecore.cli.drift_commands import corpus_restamp_advisory

    advisory = corpus_restamp_advisory(config)
    if advisory is None:
        return DoctorFinding(
            'corpus-classifier-stamps', 'SKIP',
            'no corpus re-stamp applies (no index, no staged classifier, or '
            'the index is already stamped)',
        )
    return DoctorFinding('corpus-classifier-stamps', 'WARN', advisory)


def _check_seed_drift() -> DoctorFinding:
    """WARN when the pipx seed that redirected this invocation carries a
    NEWER base version than the active runtime.

    The entry stub redirects every invocation to ``runtime/current`` and
    exports its own venv path; an external ``pipx upgrade``/reinstall changes
    the seed but not the pointer, so without this check the newly installed
    code never runs AND nothing reports it. ``daecore update`` converges
    (installs side-by-side and flips as usual). A seed that is the same
    release or OLDER is the designed steady state — the managed updater
    advances the runtime, never the seed — so it reads OK, not drift. SKIP
    when the process was not launched through the pipx entry — direct venv
    runs, ``python -m daecore``, tests — where no seed identity exists. Pure
    filesystem probe: the seed's version is read from its dist-info directory
    name, never by importing from the foreign venv, and no network is touched.
    """
    from daecore.daemon import auto_update

    seed_path = (os.environ.get(auto_update.SEED_ENV_VAR) or '').strip()
    if not seed_path:
        return DoctorFinding(
            'seed-drift', 'SKIP',
            'not launched through the pipx entry; seed unknown',
        )
    drift = auto_update.detect_seed_drift()
    if drift is not None:
        return DoctorFinding(
            'seed-drift', 'WARN',
            f'the pipx-installed daecore {drift.seed_version} is newer than '
            f'the active runtime {drift.active_version} — an external install '
            'changed the seed; run `daecore update` to converge',
        )
    if auto_update._seed_dist_version(Path(seed_path)) is None:
        return DoctorFinding(
            'seed-drift', 'SKIP',
            f'could not read the seed version at {seed_path}',
        )
    return DoctorFinding(
        'seed-drift', 'OK', 'the active runtime is current with the pipx seed',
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
