"""Salience-delivery and reconciler-readback doctor checks."""

from __future__ import annotations

import json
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


def _configured_claude_hosts() -> list[Path]:
    """Return the Claude-Code host roots that have a ``.claude`` dir present.

    The salience relay (``prompt-salience-relay.js``) installs under both
    the user-scope host (``~/.claude``) and the project-scope host
    (``<cwd>/.claude``). A host is "configured" when its ``.claude`` directory
    exists; an absent ``.claude`` means there is no host to wire the relay
    into, so the relay's absence there is not an inactive-applicable feature.
    """
    out: list[Path] = []
    for root in (Path.home(), Path.cwd()):
        claude_dir = root / '.claude'
        if claude_dir.is_dir():
            out.append(claude_dir)
    return out


def _salience_relay_installed(claude_dir: Path) -> bool:
    """True if the UserPromptSubmit salience relay is wired into one host.

    The relay needs BOTH halves to fire: the hook script on disk
    (``hooks/prompt/prompt-salience-relay.js``) AND its registration in
    ``settings.json`` under ``/hooks/UserPromptSubmit`` (carrying the Daecore
    sentinel). A script present but unregistered never runs; a registration
    pointing at a missing script errors at prompt time. Require both.
    """
    hook_file = claude_dir / 'hooks' / 'prompt' / 'prompt-salience-relay.js'
    if not hook_file.exists():
        return False
    settings = claude_dir / 'settings.json'
    if not settings.exists():
        return False
    try:
        text = settings.read_text(encoding='utf-8')
    except OSError:
        return False
    # Sentinel-substring match: the relay registration carries the Daecore
    # ownership sentinel (claude.hooks.user-prompt-salience@1). Matching the
    # sentinel rather than parsing the hook array keeps this read tolerant of
    # the operator's surrounding hook entries.
    return 'user-prompt-salience' in text and 'UserPromptSubmit' in text


def _check_salience_relay(config) -> DoctorFinding:
    """Surface a configured-but-unwired UserPromptSubmit salience relay.

    The salience firing engine reaches an AI host only through the
    ``prompt-salience-relay.js`` UserPromptSubmit relay. When salience is
    enabled (the default) and a Claude-Code host is configured but the relay
    is not wired into it, firing is silently dead: memories never surface at
    prompt time even though the engine is live. That silent inactivity is the
    loudness inversion this check exists to kill.

    ``install`` wires the relay into exactly one host scope (project XOR user),
    never both, so on a typical machine where both ``~/.claude`` and
    ``<cwd>/.claude`` exist, a correct single-scope install leaves the other host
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
    hosts = _configured_claude_hosts()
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
            'the host. Run `daecore install` to wire the relay.',
        )
    return DoctorFinding(
        'salience-relay', 'OK',
        f'UserPromptSubmit salience relay wired into {len(wired)} of '
        f'{len(hosts)} configured host(s)',
    )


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
    doctor run). All-IN_SYNC is OK. A missing snapshot is SKIP (the daemon never
    ran a reconciler iteration here); an unreadable snapshot is WARN, never a crash.
    """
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
    for rid, entry in reconcilers.items():
        state = entry.get('state') if isinstance(entry, dict) else None
        if state in doctor_visible_values:
            loud.append(str(rid))
        elif state == 'DRIFT_DETECTED':
            drifted.append(str(rid))
    if loud:
        # Loud: a reconciler detected a tamper-evidence / integrity break
        # (BREACH_SIGNAL) or is blocked awaiting operator action on an external
        # dependency (REPAIR_BLOCKED_EXTERNAL). Surface at the top of the worklist.
        return DoctorFinding(
            'reconciler-readback', 'ACTIVATION',
            f'reconciler needs operator action: {", ".join(sorted(loud))} — '
            'BREACH_SIGNAL or REPAIR_BLOCKED_EXTERNAL detected; investigate, then '
            'run `daecore report inspect reconcilers` for evidence (and `daecore archon '
            'acknowledge` on a confirmed breach).',
        )
    if drifted:
        # DRIFT is advisory (WARN, not exit-1): often transient, and failing
        # install/standalone doctor on every transient drift would be noise.
        return DoctorFinding(
            'reconciler-readback', 'WARN',
            f'reconciler DRIFT_DETECTED: {", ".join(sorted(drifted))} — '
            'a reconciler reports drift; run `daecore report inspect reconcilers` to review.',
        )
    return DoctorFinding(
        'reconciler-readback', 'OK',
        f'{len(reconcilers)} reconciler(s) IN_SYNC',
    )
