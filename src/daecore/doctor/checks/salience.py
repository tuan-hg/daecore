"""Salience-delivery and reconciler-readback doctor checks."""

from __future__ import annotations

import json
import os
from pathlib import Path

from daecore.doctor.checks._common import DoctorFinding
from daecore.paths import home


def _check_salience_fire_unverified(config) -> DoctorFinding:
    """Persistent signal when the Salience pedigree floor is loosened.

    ``[salience] fire_unverified=true`` is the sole, operator opt-in loosening of
    the fail-closed pre-attentive floor (the indirect-injection barrier). It is
    fail-open by design, so surface it persistently until the floor is restored.
    """
    salience = getattr(config, 'salience', None)
    if getattr(salience, 'fire_unverified', False):
        return DoctorFinding(
            'salience-fire-unverified', 'WARN',
            'salience.fire_unverified=true — pre-attentive pedigree floor loosened; '
            'un-curated memory can fire (operator opt-in, fail-open). Set '
            '[salience] fire_unverified=false to restore the fail-closed floor.',
        )
    return DoctorFinding('salience-fire-unverified', 'OK', 'pedigree floor fail-closed')


def _configured_claude_hosts(project_root: Path) -> list[Path]:
    """Return the Claude-Code host roots that have a ``.claude`` dir present.

    The salience relay (``prompt-salience-relay.js``) installs under both
    the user-scope host (``~/.claude``) and the project-scope host
    (``<project_root>/.claude``). A host is "configured" when its ``.claude``
    directory exists; an absent ``.claude`` means there is no host to wire the
    relay into, so the relay's absence there is not an inactive-applicable
    feature. The project root is the doctor-resolved workspace root (the same
    ``project_root`` every workspace-scoped check receives), not the live
    process working directory — so the verdict does not flip with the operator's
    cwd between runs.
    """
    out: list[Path] = []
    for root in (Path.home(), project_root):
        claude_dir = root / '.claude'
        if claude_dir.is_dir():
            out.append(claude_dir)
    return out


def _salience_relay_installed(claude_dir: Path) -> bool:
    """True if the UserPromptSubmit salience relay is wired into one host.

    The relay needs BOTH halves to fire: the hook script on disk
    (``hooks/prompt/prompt-salience-relay.js``) AND its registration in
    ``settings.json`` under ``/hooks/UserPromptSubmit``. Ownership metadata is
    setup-governance evidence, not executable wiring: a missing sentinel is
    template drift, while a sentinel whose command points elsewhere is not a
    working relay. Require the actual command to target the script on disk.
    """
    hook_file = claude_dir / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
    if not hook_file.is_file():
        return False
    settings = claude_dir / 'settings.json'
    if not settings.exists():
        return False
    try:
        payload = json.loads(settings.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    hooks = payload.get('hooks')
    prompt_entries = hooks.get('UserPromptSubmit') if isinstance(hooks, dict) else None
    if not isinstance(prompt_entries, list):
        return False

    targets = {
        _normalise_hook_command(str(hook_file.resolve())),
        _normalise_hook_command(
            '${CLAUDE_PROJECT_DIR}/.claude/hooks/prompt/prompt-salience-relay.js'
        ),
    }
    if claude_dir == Path.home() / '.claude':
        relative = '.claude/hooks/prompt/prompt-salience-relay.js'
        targets.update({
            _normalise_hook_command(f'~/{relative}'),
            _normalise_hook_command(f'$HOME/{relative}'),
            _normalise_hook_command(f'${{HOME}}/{relative}'),
            _normalise_hook_command(f'%USERPROFILE%/{relative}'),
        })
    for entry in prompt_entries:
        entry_hooks = entry.get('hooks') if isinstance(entry, dict) else None
        if not isinstance(entry_hooks, list):
            continue
        for registered in entry_hooks:
            if not isinstance(registered, dict) or registered.get('type') != 'command':
                continue
            command_parts: list[str] = []
            command = registered.get('command')
            if isinstance(command, str):
                command_parts.append(command)
            args = registered.get('args')
            if isinstance(args, list):
                command_parts.extend(arg for arg in args if isinstance(arg, str))
            if any(
                _command_part_targets(part, targets)
                for part in command_parts
            ):
                return True
    return False


def _normalise_hook_command(value: str) -> str:
    return os.path.normcase(value).replace('\\', '/')


def _command_part_targets(part: str, targets: set[str]) -> bool:
    """Match a command path while accepting shell argument punctuation."""
    text = _normalise_hook_command(part)

    def _is_path_character(value: str) -> bool:
        return value.isalnum() or value in '._-~$%{}:/\\'

    for target in targets:
        start = text.find(target)
        while start >= 0:
            end = start + len(target)
            before_ok = start == 0 or not _is_path_character(text[start - 1])
            after_ok = end == len(text) or not _is_path_character(text[end])
            if before_ok and after_ok:
                return True
            start = text.find(target, start + 1)
    return False


def _check_salience_relay(config, project_root: Path) -> DoctorFinding:
    """Surface a configured-but-unwired UserPromptSubmit salience relay.

    The salience firing engine reaches an AI host only through the
    ``prompt-salience-relay.js`` UserPromptSubmit relay. When salience is
    enabled (the default) and a Claude-Code host is configured but the relay
    is not wired into it, firing is silently dead: memories never surface at
    prompt time even though the engine is live. That silent inactivity is the
    loudness inversion this check exists to kill.

    ``install`` wires the relay into exactly one host scope (project XOR user),
    never both, so on a typical machine where both ``~/.claude`` and
    ``<project_root>/.claude`` exist, a correct single-scope install leaves the other host
    present-but-unwired. ACTIVATION therefore fires only when EVERY configured
    host is unwired — firing is dead only if no host carries the relay. A relay
    wired into at least one host reaches this session (OK); disabled salience or
    no configured host is SKIP (not applicable).
    """
    salience = getattr(config, 'salience', None)
    if not getattr(salience, 'enabled', True):
        return DoctorFinding(
            'salience-relay', 'SKIP',
            'salience.enabled=false — firing disabled by operator; relay n/a',
        )
    hosts = _configured_claude_hosts(project_root)
    if not hosts:
        return DoctorFinding(
            'salience-relay', 'SKIP',
            'no Claude-Code host configured (.claude/) — no relay target',
        )
    wired = [str(h) for h in hosts if _salience_relay_installed(h)]
    if not wired:
        # No host carries the relay: firing is genuinely dead. (A single wired
        # host is enough — install targets one scope, not both.)
        return DoctorFinding(
            'salience-relay', 'ACTIVATION',
            'salience firing is enabled but the UserPromptSubmit relay '
            '(prompt-salience-relay.js) is not wired into any configured host '
            f'({", ".join(str(h) for h in hosts)}) — fired memories never reach '
            'the host. Run `daecore setup --host claude --refresh-templates` '
            'interactively and review the host-settings change.',
        )
    # A single wired host IS the designed install (one scope, never both), so
    # the healthy row must not read as a partial rollout ("1 of 2 hosts").
    scopes = sorted({
        'user' if Path(h).parent == Path.home() else 'project'
        for h in wired
    })
    return DoctorFinding(
        'salience-relay', 'OK',
        f'UserPromptSubmit salience relay wired at {" + ".join(scopes)} scope '
        '(single-scope install is the designed state)',
    )


# Reconcilers whose native observation capability has not shipped yet: their
# NOT_OBSERVING is expected (positive typed inapplicability), so doctor renders
# SKIP rather than a loud activation. Every other expected reconciler is
# applicable-or-unknown, where a missing observation is loud. Encryption and
# EventSchema are NOT in this set: the daemon wires their live evidence
# suppliers at reconciler-loop startup, so a NOT_OBSERVING from either means
# the wiring regressed — exactly the blindness that must surface loud.
_NOT_YET_APPLICABLE_RECONCILERS: frozenset[str] = frozenset({
    'AnchorFreshnessReconciler',
    'DoctorSignalReconciler',
})


def _reconciler_applicable(reconciler_id: str, config) -> bool:
    """Whether a reconciler's monitored capability is applicable on this install.

    Deliberately minimal — a fuller activation-manifest / monitoring-mode split
    is intentionally deferred. Anchor freshness awaits its native capability,
    and DoctorSignal has no trustworthy supplier yet; their expected
    NOT_OBSERVING renders SKIP. Every other expected reconciler is applicable,
    and an UNKNOWN reconciler defaults to applicable so a missing observation
    stays loud rather than silently skipped.
    """
    return reconciler_id not in _NOT_YET_APPLICABLE_RECONCILERS


def _check_reconciler_readback(config) -> DoctorFinding:
    """Read reconciler output and surface loud/drift states back through doctor.

    Closes the reconciler loop: the daemon reconciler loop writes
    ``<home>/.archon/reconciler_state.json`` every iteration, but nothing in
    doctor read it — so a reconciler that fired was invisible. This check reads
    that snapshot (via the single-sourced relative path). Any state in
    ``_DOCTOR_VISIBLE_STATES`` (``BREACH_SIGNAL`` and ``REPAIR_BLOCKED_EXTERNAL``)
    maps to ACTIVATION (loud, exit-1): an integrity break must stop the operator,
    and a self-repair blocked on an external dependency needs operator action —
    neither may read green. Driving the bucketing off ``_DOCTOR_VISIBLE_STATES``
    (rather than a hardcoded BREACH-only branch) means a future doctor-visible
    state cannot silently regress to OK. ``DRIFT_DETECTED`` maps to WARN
    (advisory, not exit-1, so transient drift never fails install or a standalone
    doctor run). ``NOT_OBSERVING`` is evaluated through a separate applicability
    predicate: an applicable-or-unknown monitor with no observation maps to
    ACTIVATION (an expected monitor is silently blind — never IN_SYNC), while
    positive typed inapplicability (the capability is unavailable) maps to SKIP.
    All-IN_SYNC is OK. A missing snapshot is SKIP (the daemon never ran a
    reconciler iteration here); an unreadable snapshot is WARN, never a crash.

    RETIRED ids — snapshot rows whose id this build's registry no longer
    contains (a pre-upgrade snapshot after a reconciler was removed) — are
    excluded from the drift/not-observing buckets and the counts: they are
    stale bookkeeping the next daemon iteration rewrites away, and `daecore
    reports inspect reconcilers` cannot explain a component the registry does
    not hold. Their LOUD states still surface, though: a persisted breach
    claim does not stop mattering because its reporter was retired.
    """
    from daecore.archon.reconcilers import EXPECTED_RECONCILER_IDS
    from daecore.archon.reconcilers._base import _DOCTOR_VISIBLE_STATES
    from daecore.cli.inspect_commands import RECONCILER_SNAPSHOT_RELATIVE

    doctor_visible_values = {s.value for s in _DOCTOR_VISIBLE_STATES}

    home_dir = None
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        home_dir = Path(memory_root).parent
    else:
        try:
            home_dir = home()
        except Exception:  # noqa: BLE001
            home_dir = None
    if home_dir is None:
        return DoctorFinding(
            'reconciler-readback', 'SKIP',
            'could not resolve Daecore home — reconciler snapshot unread',
        )
    snapshot_path = Path(home_dir) / RECONCILER_SNAPSHOT_RELATIVE
    if not snapshot_path.exists():
        return DoctorFinding(
            'reconciler-readback', 'SKIP',
            'no reconciler_state.json — daemon has not run a reconciler iteration',
        )
    try:
        snapshot = json.loads(snapshot_path.read_text(encoding='utf-8'))
        reconcilers = snapshot.get('reconcilers', {}) if isinstance(snapshot, dict) else {}
    except (OSError, json.JSONDecodeError, AttributeError) as exc:
        return DoctorFinding(
            'reconciler-readback', 'WARN',
            f'reconciler_state.json present but unreadable '
            f'({exc.__class__.__name__}: {exc}); re-run after the daemon rewrites it',
        )
    # Loud states are driven off _DOCTOR_VISIBLE_STATES so a future
    # doctor-visible reconciler state (added to that set) surfaces as ACTIVATION
    # automatically rather than silently falling through to the OK return.
    loud: list[str] = []
    drifted: list[str] = []
    not_observing: list[str] = []
    recognized_count = 0
    for rid, entry in reconcilers.items():
        state = entry.get('state') if isinstance(entry, dict) else None
        if state in doctor_visible_values:
            # Loud regardless of retirement: see the docstring.
            loud.append(str(rid))
            continue
        if str(rid) not in EXPECTED_RECONCILER_IDS:
            # A retired id's stale row must not become an ACTIVATION naming
            # a component that no longer exists (and cannot be inspected).
            continue
        recognized_count += 1
        if state == 'DRIFT_DETECTED':
            drifted.append(str(rid))
        elif state == 'NOT_OBSERVING':
            not_observing.append(str(rid))
    # Split NOT_OBSERVING by applicability, evaluated SEPARATELY from state: an
    # expected monitor with no observation is loud, but positive typed evidence
    # that the capability is not applicable renders it SKIP instead.
    applicable_no_obs = sorted(r for r in not_observing if _reconciler_applicable(r, config))
    inapplicable_no_obs = sorted(r for r in not_observing if r not in applicable_no_obs)
    if loud or applicable_no_obs:
        # Loud: a reconciler detected a tamper-evidence / integrity break
        # (BREACH_SIGNAL), is blocked awaiting operator action on an external
        # dependency (REPAIR_BLOCKED_EXTERNAL), or is an applicable expected
        # monitor with no trustworthy observation (NOT_OBSERVING).
        parts: list[str] = []
        if loud:
            parts.append(
                f'needs operator action: {", ".join(sorted(loud))} '
                '(BREACH_SIGNAL / REPAIR_BLOCKED_EXTERNAL)'
            )
        if applicable_no_obs:
            parts.append(
                f'not observing: {", ".join(applicable_no_obs)} '
                '(an expected monitor has no trustworthy observation — never IN_SYNC)'
            )
        hint = 'run `daecore reports inspect reconcilers` for evidence'
        if loud:
            hint += ' (and `daecore archon acknowledge` on a confirmed breach)'
        return DoctorFinding(
            'reconciler-readback', 'ACTIVATION',
            'reconciler ' + '; '.join(parts) + f'. {hint}.',
        )
    if drifted:
        # DRIFT is advisory (WARN, not exit-1): often transient, and failing
        # install/standalone doctor on every transient drift would be noise.
        return DoctorFinding(
            'reconciler-readback', 'WARN',
            f'reconciler DRIFT_DETECTED: {", ".join(sorted(drifted))} — '
            'a reconciler reports drift; run `daecore reports inspect reconcilers` to review.',
        )
    if inapplicable_no_obs and len(inapplicable_no_obs) == recognized_count:
        # Every recognized reconciler is a not-yet-applicable capability: the
        # whole reconciler surface does not apply on this install.
        return DoctorFinding(
            'reconciler-readback', 'SKIP',
            f'{", ".join(inapplicable_no_obs)} not observing — the monitored '
            'capability is not applicable on this install yet',
        )
    healthy = recognized_count - len(inapplicable_no_obs)
    ok_msg = f'{recognized_count} reconciler(s) IN_SYNC'
    if inapplicable_no_obs:
        ok_msg = (
            f'{healthy} reconciler(s) IN_SYNC; {len(inapplicable_no_obs)} not '
            'observing (capability not applicable yet)'
        )
    return DoctorFinding('reconciler-readback', 'OK', ok_msg)
