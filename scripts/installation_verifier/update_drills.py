"""Interrupt an update at each durable boundary and prove what recovery does."""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from installation_verifier import (
    daemon_readiness,
    host_wiring,
    memory_readback,
    payload_identity,
    runner,
    sandbox,
    update_pipeline,
)
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_PASSED,
)

_LOWER_HEX_32 = re.compile(r"[0-9a-f]{32}")


UPDATE_CRASH_BOUNDARIES = (
    'update-checkpoint-sealed', 'update-projection-converged',
    'update-runtime-selected', 'update-data-verified',
    'maintenance-selected-before-reopen', 'maintenance-reopened',
    'update-proof-started', 'update-proof-journaled', 'update-proof-recalling', 'update-proof-finished',
)


# Boundaries before the update's durable decision, where a failed candidate
# check still restores the predecessor.
ROLLBACK_BOUNDARIES = UPDATE_CRASH_BOUNDARIES[:4]


# Run by the candidate, whose readers recovery will use on this same journal.
_CRASH_READBACK = (
    "import json; "
    "from daecore.daemon.maintenance.status import read_maintenance_status; "
    "from daecore.daemon.update.journal import read_request, read_state; "
    "request,directory=read_request(); state=read_state(directory); "
    "observed=json.loads((directory/'child-exit.json').read_text()); "
    "print(json.dumps({'id':request['id'], 'child_exit':observed['returncode'], 'maintenance_active':read_maintenance_status().active, 'decided':state.get('decided',False), 'request_sha256':observed['request_sha256']}))"
)


def interrupt_update(drive, boundary: str, *, source: Path | None = None, pin_dependencies: bool = True):
    """Kill the candidate at one durable boundary: ``(outcome, evidence, proven)``.

    Without ``source`` the update is a plain one, to the newest release. A journal
    recovery would refuse is never a proven interruption, so the readback validates
    it with the candidate's own readers.
    """
    command = ('update', '--source', str(source)) if source is not None else ('update',)
    crashed = drive.run(*command, timeout=3600, crash_at=boundary, accept=(1,), pin_dependencies=pin_dependencies)
    candidate = pending_candidate_python(drive)
    probe = drive.probe_python(_CRASH_READBACK, python=candidate) if candidate is not None else None
    try:
        crash_state = json.loads(probe.stdout) if probe is not None and probe.ok else {}
    except ValueError:
        crash_state = {}
    proven = bool(
        crashed.returncode == 1
        and crash_state.get('child_exit') == 97
        and crash_state.get('maintenance_active') is (boundary != 'maintenance-reopened')
    )
    return crashed, crash_state, proven


def record_interruption(drive, boundary: str, *, source: Path | None = None, pin_dependencies: bool = True) -> bool:
    """Interrupt an update at ``boundary`` and record whether that crash is proven."""
    crashed, crash_state, proven = interrupt_update(drive, boundary, source=source, pin_dependencies=pin_dependencies)
    drive.record(
        'candidate_update_interrupted', status=STATUS_PASSED if proven else STATUS_FAILED,
        detail='the exact candidate process died at the selected durable boundary',
        data={'boundary': boundary, **crashed.receipt_evidence(), **crash_state},
    )
    return proven


def _update_journal(drive, journal_id: object, name: str) -> dict | None:
    """One record (``state`` or ``result``) an update transaction wrote for a request."""
    if not isinstance(journal_id, str) or not _LOWER_HEX_32.fullmatch(journal_id):
        return None
    path = drive.box.home / 'recovery' / 'updates' / journal_id / f'{name}.json'
    try:
        value = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def real_search_ran(drive, name: str) -> bool:
    """Check the last update's own record that its new version answered a real search."""
    updates = drive.box.home / 'recovery' / 'updates'
    folders = (folder for folder in updates.iterdir() if folder.is_dir())
    newest = max(folders, key=lambda folder: folder.stat().st_mtime, default=None)
    state = _update_journal(drive, None if newest is None else newest.name, 'state') or {}
    return runner.check(
        drive, name, state.get('proof') == {'searched': True},
        passed='the new version served a real recall before the update switched to it',
        failed='the update switched without a real recall',
        data={'proof': state.get('proof')},
    )


def maintenance_manifest(drive) -> Path | None:
    """The maintenance record an interrupted update left, wherever this sandbox keeps it."""
    return next(iter(drive.box.profile.rglob('maintenance-operation.json')), None)


def pending_candidate_python(drive) -> Path | None:
    """The interpreter of the candidate an interrupted update left pending, as its request names it."""
    try:
        active = json.loads((drive.box.home / 'runtime-update.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    request = _update_journal(drive, active.get('id') if isinstance(active, dict) else None, 'request') or {}
    candidate = request.get('candidate')
    if not isinstance(candidate, str):
        return None
    return Path(candidate) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def _runtime_python_with_payload(drive, manifest: Path) -> Path | None:
    """The managed runtime whose installed bytes are the manifest's payload."""
    expected = payload_identity.manifest_payload_identity(manifest)
    for root in sorted((drive.box.home / 'runtime').glob('daecore-*')):
        python = root / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
        if python.is_file() and payload_identity.installed_payload_identity(python) == expected:
            return python
    return None


# The locks an update and its peers take besides the daemon's own: each one
# acquired in the running interpreter's layout, ``None`` when another holds it.
# The supported predecessor and candidate use the same published lock paths.
_LOCK_IMPORTS = (
    'from daecore import paths\n'
    'from daecore.held_lock import acquire_held_lock\n'
    'from daecore.lifecycle_gate import (\n'
    '    LifecycleMode, acquire_host_config_lease, acquire_lifecycle_lease)\n'
    'from daecore.path_lock import serialized_path\n'
    'from daecore.relay import update_lock_path\n'
)


# The telemetry path lock is a context manager: a holder enters it and keeps it
# until released, and a contender that times out reports it held.
_SHARED_LOCKS = (
    'class PathLock:\n'
    '    def __init__(self, path):\n'
    '        self._scope = serialized_path(path, timeout_seconds=1.0)\n'
    '        self._scope.__enter__()\n'
    '    def release(self):\n'
    '        self._scope.__exit__(None, None, None)\n'
    'def path_lock(path):\n'
    '    try:\n'
    '        return PathLock(path)\n'
    '    except TimeoutError:\n'
    '        return None\n'
    'def take():\n'
    "    operation = 'verifier.lock-exclusion'\n"
    '    return {\n'
    "        'update': acquire_held_lock(update_lock_path(paths.home())),\n"
    "        'lifecycle': acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation=operation).lease,\n"
    "        'host_config': acquire_host_config_lease(operation=operation).lease,\n"
    "        'telemetry': path_lock(paths.home() / 'queries.jsonl'),\n"
    '    }\n'
)


# Runs in the predecessor's interpreter: holds them until told to stop.
_LOCK_HOLDER = (
    'import json, sys\n' + _LOCK_IMPORTS + _SHARED_LOCKS
    + 'held = take()\n'
    "print(json.dumps({name: lock is not None for name, lock in held.items()}), flush=True)\n"
    'sys.stdin.read()\n'
    'for lock in held.values():\n'
    '    if lock is not None:\n'
    '        lock.release()\n'
)


def _lock_exclusion_readback(drive, *, candidate: Path, predecessor: Path):
    """What the candidate's code sees while the predecessor owns the locks."""
    script = (
        'import json, subprocess, sys\n'
        'from daecore import paths\n'
        'from daecore._exclusive_lock import LockHeldError\n'
        'from daecore.daemon import runtime\n'
        'from daecore.daemon_lock import acquire_exclusive\n' + _LOCK_IMPORTS + _SHARED_LOCKS
        + 'state = runtime.health().state.value\n'
        'try:\n'
        "    with acquire_exclusive(paths.home() / 'daemon.lock'):\n"
        '        daemon_lock_taken = True\n'
        'except LockHeldError:\n'
        '    daemon_lock_taken = False\n'
        f'holder = subprocess.Popen([{str(predecessor)!r}, "-c", {_LOCK_HOLDER!r}],\n'
        '                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)\n'
        'held = json.loads(holder.stdout.readline())\n'
        'mine = take()\n'
        'for lock in mine.values():\n'
        '    if lock is not None:\n'
        '        lock.release()\n'
        'holder.stdin.close()\n'
        'holder.wait(timeout=60)\n'
        "print(json.dumps({'runtime_state': state, 'daemon_lock_taken': daemon_lock_taken,\n"
        "                  'predecessor_holds': held,\n"
        "                  'candidate_took': {name: lock is not None for name, lock in mine.items()}}))\n"
    )
    outcome = drive.probe_python(script, python=candidate, timeout=180)
    try:
        evidence = json.loads(outcome.stdout.strip().splitlines()[-1]) if outcome.ok else {}
    except (IndexError, ValueError):
        evidence = {}
    locks = ('update', 'lifecycle', 'host_config', 'telemetry')
    held, took = evidence.get('predecessor_holds') or {}, evidence.get('candidate_took') or {}
    excluded = bool(
        evidence.get('runtime_state') == 'up'
        and evidence.get('daemon_lock_taken') is False
        and all(held.get(name) is True for name in locks)
        and all(took.get(name) is False for name in locks)
    )
    return outcome, excluded, evidence


# How long the relay may wait for a daemon while the interrupted update recovers.
_RECOVERY_SPAWN_TIMEOUT_SEC = 1500


# Both probes run in the predecessor's interpreter and poll each second up to
# the recovery allowance. This one reads the journal's result first, then the
# update lock through the check that interpreter's relay refuses on.
_RECOVERY_ENDED = (
    'import json, time\n'
    'from pathlib import Path\n'
    'from daecore import paths\n'
    'from daecore.relay import update_in_progress\n'
    'deadline = time.monotonic() + {seconds}\n'
    'while True:\n'
    '    seen = Path({journal!r}, "result.json").is_file()\n'
    '    busy = update_in_progress(paths.home())\n'
    '    if not busy or time.monotonic() >= deadline:\n'
    '        break\n'
    '    time.sleep(1.0)\n'
    "print(json.dumps({{'reached': seen, 'ended': seen and not busy}}))\n"
)


# This one waits until no process runs from the sandbox, names a path in it, or
# still carries the sandbox runtime in __PYVENV_LAUNCHER__ (CPython clears it at
# start, its helpers keep it), leaving out itself and the launcher that started it.
# Two scans a second apart must find nothing, each having inspected every PID
# still present at its end. An uninspected newcomer invalidates the scan;
# unrelated processes exiting during it do not prevent sandbox quiescence.
_SANDBOX_QUIET = (
    'import json, os, time\n'
    'import psutil\n'
    'root = os.path.normcase({root!r})\n'
    'mine = {{os.getpid(), os.getppid()}}\n'
    'def inside(text):\n'
    '    text = os.path.normcase(text or "")\n'
    '    return text == root or text.startswith(root + os.sep)\n'
    'fields = ["pid", "name", "exe", "cmdline", "environ"]\n'
    'def running():\n'
    '    inspected = set()\n'
    '    found = set()\n'
    '    def visit(info):\n'
    '        inspected.add(info["pid"])\n'
    '        launcher = (info["environ"] or {{}}).get("__PYVENV_LAUNCHER__")\n'
    '        if info["pid"] not in mine and any(map(inside, [info["exe"], launcher, *(info["cmdline"] or [])])):\n'
    '            found.add(info["name"] or "?")\n'
    '    for process in psutil.process_iter(fields):\n'
    '        visit(process.info)\n'
    # Processes started elsewhere during the pass are inspected individually,
    # so ordinary activity on a busy machine cannot leave every pass incomplete.
    '    for _ in range(5):\n'
    '        missed = set(psutil.pids()) - inspected\n'
    '        if not missed:\n'
    '            return sorted(found), True\n'
    '        for pid in missed:\n'
    '            try:\n'
    '                visit(psutil.Process(pid).as_dict(fields))\n'
    '            except psutil.NoSuchProcess:\n'
    '                inspected.add(pid)\n'
    '    return sorted(found), False\n'
    'deadline = time.monotonic() + {seconds}\n'
    'quiet_scans = 0\n'
    'while True:\n'
    '    found, steady = running()\n'
    '    quiet_scans = quiet_scans + 1 if steady and not found else 0\n'
    '    if quiet_scans >= 2 or time.monotonic() >= deadline:\n'
    '        break\n'
    '    time.sleep(1.0)\n'
    "print(json.dumps({{'quiet': quiet_scans >= 2, 'processes': found}}))\n"
)


def _predecessor_probe(drive, predecessor: Path, script: str) -> dict:
    outcome = drive.probe_python(script, python=predecessor, timeout=_RECOVERY_SPAWN_TIMEOUT_SEC + 60)
    return (runner.json_object(outcome) if outcome.ok else None) or {}


def await_quiet(drive, predecessor: Path, *, seconds: int = _RECOVERY_SPAWN_TIMEOUT_SEC) -> dict:
    """Wait until every process in the sandbox has exited: ``{'quiet', 'processes'}``.

    A relay answers the host within its handshake allowance and leaves the
    server it started running, so a host request can return before that
    server has recovered, or even taken the update lock. Once nothing runs
    from the sandbox, no recovery is left to change the journal. Quiet must
    hold across two scans that each inspected every process still present at
    the end, so an unseen child invalidates a scan even if its parent exited. Work
    dispatched outside the sandbox, and a base-interpreter spawn whose
    arguments never name the sandbox once its helpers have exited, are beyond
    this sight. ``processes`` names what was still running when the allowance
    ran out.
    """
    observed = _predecessor_probe(
        drive, predecessor, _SANDBOX_QUIET.format(root=str(drive.box.root), seconds=seconds),
    )
    processes = observed.get('processes')
    return {
        'quiet': observed.get('quiet') is True,
        'processes': processes if isinstance(processes, list) else None,
    }


def _await_recovery(drive, predecessor: Path, journal_id: object) -> dict[str, bool]:
    """Wait until a recovery has journaled its result and then ended: ``{'reached', 'ended'}``.

    ``ended`` holds only when the result was read before the update lock was
    seen free, so the recovery holding the lock when it wrote it has released
    it; its candidate child runs in that holder's custody unless the holder
    died. With no result and no live updater the wait stops at once, leaving
    any remedy to the drill. A server that has not yet taken the lock is
    missed then, and the remedy contends with it and fails the drill: a
    spurious failure, never a false pass.
    """
    if not isinstance(journal_id, str) or not _LOWER_HEX_32.fullmatch(journal_id):
        return {'reached': False, 'ended': False}
    observed = _predecessor_probe(drive, predecessor, _RECOVERY_ENDED.format(
        journal=str(drive.box.home / 'recovery' / 'updates' / journal_id), seconds=_RECOVERY_SPAWN_TIMEOUT_SEC,
    ))
    return {'reached': observed.get('reached') is True, 'ended': observed.get('ended') is True}


def _host_request(drive, host: tuple[tuple[str, ...], dict[str, str]]):
    """One MCP request through the command the host is configured with."""
    server, server_env = host
    return drive.probe_mcp(
        first_call='health', timeout=_RECOVERY_SPAWN_TIMEOUT_SEC,
        spawn_timeout=_RECOVERY_SPAWN_TIMEOUT_SEC, server=server, server_env=server_env,
    )


def _relay_named_restart_remedy(outcome: runner.Outcome) -> bool:
    """Whether the relay, unable to start a server, printed ``daecore restart`` as the remedy."""
    return 'daecore restart' in outcome.stderr


def _host_request_evidence(outcome: runner.Outcome, payload: dict | None) -> dict:
    """One host request's content-free evidence; of stderr, only whether it named the remedy."""
    return {
        **outcome.receipt_evidence(operation='mcp_probe'),
        **(payload or {}),
        'relay_named_restart_remedy': _relay_named_restart_remedy(outcome),
    }


@dataclass(frozen=True)
class _ChangedConfiguration:
    """What a host request and any remedy did while the configuration differed."""

    outcome: Any
    payload: Any
    served: bool
    quiet: dict
    restart: Any
    decision: Any
    result: Any

    @property
    def held_closed(self) -> bool:
        """Recovery can finish neither direction while the change stands."""
        return bool(
            self.decision == 'rollback' and self.quiet['quiet'] and self.result is None
            and not self.served
            and (self.restart is None or self.restart.returncode == 1)
        )


@dataclass(frozen=True)
class _ExactConfiguration:
    """What recovery did once the exact configuration bytes were back."""

    outcome: Any
    payload: Any
    restart: Any
    served_outcome: Any
    served_payload: Any
    served: bool
    ended: bool
    result: dict

    def restored_because_of(self, recovery: dict) -> bool:
        """Whether recovery ended by restoring, for this request and the injected cause."""
        return bool(
            self.ended and recovery['status'] == 'failed-restored'
            and recovery['bound_to_request'] and recovery['names_configuration_change']
            and (self.restart is None or self.restart.ok)
        )


@dataclass(frozen=True)
class _RestoredPredecessor:
    """The predecessor as read back after a drill."""

    selected: Path | None
    payload: Any
    state_probe: Any
    state: Any
    problems: list
    fingerprint_outcome: Any
    fingerprint: Any
    identity: Any
    daemon_is_predecessor: bool
    relay_current: bool
    relay_evidence: dict

    def is_exactly(self, predecessor: Path, expected_payload) -> bool:
        """Whether this runtime, payload, state, daemon and relay are the predecessor's."""
        return bool(
            self.selected == predecessor and expected_payload is not None
            and self.payload == expected_payload and not self.problems
            and self.daemon_is_predecessor and self.relay_current
        )


def _while_configuration_changed(drive, host, predecessor: Path, journal_id, boundary: str) -> _ChangedConfiguration:
    """Change the configuration, send one host request, and always put the exact bytes back."""
    config = drive.box.home / 'daecore.toml'
    original = config.read_bytes()
    config.write_bytes(original + f'\n# changed after the update was interrupted at {boundary}\n'.encode())
    try:
        outcome, payload = _host_request(drive, host)
        served = daemon_readiness.mcp_probe_passed(outcome, payload)
        # The change stands until whatever the request started has exited;
        # a request already served has failed the drill without waiting.
        quiet = (
            {'quiet': False, 'processes': None} if served
            else await_quiet(drive, predecessor)
        )
        restart = None
        # Where the relay could not recover, follow the remedy it printed;
        # a relay that failed some other way gets no restart to hide it.
        if (
            quiet['quiet']
            and (_update_journal(drive, journal_id, 'state') or {}).get('decision') != 'rollback'
            and _update_journal(drive, journal_id, 'result') is None
            and _relay_named_restart_remedy(outcome)
        ):
            restart = drive.run('restart', timeout=_RECOVERY_SPAWN_TIMEOUT_SEC, accept=(1,))
            quiet = await_quiet(drive, predecessor)
        decision = (_update_journal(drive, journal_id, 'state') or {}).get('decision')
        result = _update_journal(drive, journal_id, 'result')
    finally:
        config.write_bytes(original)
    return _ChangedConfiguration(outcome, payload, served, quiet, restart, decision, result)


def _after_configuration_restored(drive, host, predecessor: Path, journal_id) -> _ExactConfiguration:
    """Let recovery finish, then ask the predecessor to serve."""
    outcome, payload = _host_request(drive, host)
    wait = _await_recovery(drive, predecessor, journal_id)
    restart = None
    if not wait['reached'] and _relay_named_restart_remedy(outcome):
        restart = drive.run('restart', timeout=_RECOVERY_SPAWN_TIMEOUT_SEC)
    if not wait['ended']:
        # A remedy's recovery, or a server that took the lock after the
        # first look, ends before the predecessor is asked to serve.
        _await_recovery(drive, predecessor, journal_id)
    served_outcome, served_payload = _host_request(drive, host)
    served = daemon_readiness.mcp_probe_passed(served_outcome, served_payload)
    # The restore is judged by a look taken after the last request, which
    # may itself have started the server that recovers.
    ended = _await_recovery(drive, predecessor, journal_id)['ended']
    result = _update_journal(drive, journal_id, 'result') or {}
    return _ExactConfiguration(outcome, payload, restart, served_outcome, served_payload, served, ended, result)


def _recovery_facts(result: dict, crash_state: dict) -> dict:
    """The result must answer this request, for the injected cause: the
    candidate's own check failing on the changed configuration."""
    detail = result.get('detail')
    return {
        'status': result.get('status'),
        'daemon_restarted': result.get('daemon_restarted'),
        'bound_to_request': bool(
            result.get('id') == crash_state.get('id')
            and result.get('request_sha256') == crash_state.get('request_sha256')
        ),
        'names_configuration_change': isinstance(detail, str)
        and 'configuration changed during update; candidate cannot be certified' in detail,
        'detail_sha256': hashlib.sha256(detail.encode()).hexdigest() if isinstance(detail, str) else None,
    }


def _read_restored_predecessor(drive, predecessor: Path, before_state: dict) -> _RestoredPredecessor:
    # The rollback must re-select the predecessor's own runtime; a
    # deleted pointer would leave the pipx seed serving the same payload.
    selected = drive.active_runtime_python()
    payload = payload_identity.installed_payload_identity(selected) if selected is not None else None
    state_probe, state = update_pipeline.update_pipeline_readback(
        drive, python=predecessor, verify_vectors=False,
    )
    problems = update_pipeline.pipeline_problems(before_state, state, candidate=False)
    fingerprint_outcome, fingerprint = payload_identity.runtime_fingerprint_readback(drive, predecessor)
    identity = sandbox.wait_for_owned_daemon(drive.box)
    daemon_is_predecessor = bool(
        fingerprint and identity and identity.get('runtime_fingerprint') == fingerprint
    )
    relay_current, relay_evidence = daemon_readiness.stable_relay_readback(drive, predecessor)
    return _RestoredPredecessor(selected, payload, state_probe, state, problems, fingerprint_outcome, fingerprint,
                                identity, daemon_is_predecessor, relay_current, relay_evidence)


def _rollback_evidence(boundary, interrupted, changed, recovered, restored, recovery, predecessor,
                       expected_payload, after) -> dict:
    decided_rollback = changed.decision == 'rollback'
    return {
        'boundary': boundary,
        'interrupted': interrupted,
        'decision_with_changed_configuration': {
            'host_request': _host_request_evidence(changed.outcome, changed.payload),
            'restart': changed.restart.receipt_evidence() if changed.restart else None,
            'decided_through': (
                ('restart' if changed.restart else 'host_relay') if decided_rollback else None
            ),
            'decision': changed.decision,
            'update_status': (changed.result or {}).get('status'),
            'sandbox_quiet': changed.quiet['quiet'],
            'still_running': changed.quiet['processes'],
            'held_closed': changed.held_closed,
        },
        'recovery_with_exact_configuration': {
            'host_request': _host_request_evidence(recovered.outcome, recovered.payload),
            'restart': recovered.restart.receipt_evidence() if recovered.restart else None,
            'recovery_ended': recovered.ended,
            'recovered_through': (
                ('restart' if recovered.restart else 'host_relay') if restored else None
            ),
        },
        'host_request_after_recovery': _host_request_evidence(recovered.served_outcome, recovered.served_payload),
        # Product error text can quote stored values: only its digest.
        'update_result': recovery,
        'predecessor_runtime': predecessor.parent.parent.name,
        'selected_runtime': after.selected.parent.parent.name if after.selected is not None else None,
        'expected_payload_sha256': expected_payload,
        'active_payload_sha256': after.payload,
        'state': update_pipeline.pipeline_evidence(after.state),
        'problems': after.problems,
        'daemon_identity': after.identity,
        'predecessor_runtime_fingerprint': after.fingerprint,
        'relay': after.relay_evidence,
    }


def _rollback_drill(drive, boundary: str, *, source: Path, predecessor: Path, before_state: dict,
                    expected_payload) -> bool:
    """One forced rollback at one boundary, as :func:`exercise_forced_rollbacks` describes."""
    name = f'candidate_rollback_restores_predecessor:{boundary}'
    crashed, crash_state, proven = interrupt_update(drive, boundary, source=source)
    interrupted = {**crashed.receipt_evidence(), **crash_state}
    # Before the decision the transaction is still undecided.
    if not (proven and crash_state.get('decided') is False):
        drive.retain_for_diagnosis(crashed)
        drive.record(
            name, status=STATUS_FAILED,
            detail='the candidate did not die undecided at the selected boundary',
            data=interrupted,
        )
        return False
    host = host_wiring.host_mcp_command(drive)
    if host is None:
        drive.record(
            name, status=STATUS_FAILED,
            detail="the host's configured MCP command could not be read",
            data=interrupted,
        )
        return False
    journal_id = crash_state.get('id')
    changed = _while_configuration_changed(drive, host, predecessor, journal_id, boundary)
    recovered = _after_configuration_restored(drive, host, predecessor, journal_id)
    recovery = _recovery_facts(recovered.result, crash_state)
    restored = changed.held_closed and recovered.restored_because_of(recovery)
    after = _read_restored_predecessor(drive, predecessor, before_state)
    passed = recovered.served and restored and after.is_exactly(predecessor, expected_payload)
    recovery_steps = [
        outcome for outcome in (
            changed.outcome, changed.restart, recovered.outcome, recovered.restart, recovered.served_outcome,
        ) if outcome is not None
    ]
    if not passed:
        for outcome in (*recovery_steps, after.state_probe, after.fingerprint_outcome):
            drive.retain_for_diagnosis(outcome)
    return runner.check(
        drive, name, passed,
        passed='the candidate restored and verified the predecessor, which serves unchanged state',
        failed='the predecessor was not restored with unchanged state and service',
        data=_rollback_evidence(boundary, interrupted, changed, recovered, restored, recovery, predecessor,
                                expected_payload, after),
        duration_ms=crashed.duration_ms + sum(outcome.duration_ms for outcome in recovery_steps),
    )


def _locks_exclude_each_other(drive, candidate_manifest: Path, predecessor: Path) -> bool:
    candidate = _runtime_python_with_payload(drive, candidate_manifest)
    outcome, excluded, evidence = (
        _lock_exclusion_readback(drive, candidate=candidate, predecessor=predecessor)
        if candidate is not None else (None, False, {'candidate_runtime': None})
    )
    if not excluded and outcome is not None:
        drive.retain_for_diagnosis(outcome)
    return runner.check(
        drive, 'predecessor_candidate_lock_exclusion', excluded,
        passed='the candidate cannot take the daemon or update lock the predecessor holds',
        failed='the candidate and predecessor do not exclude each other',
        data=evidence,
    )


def _memory_after_rollbacks(drive, predecessor: Path) -> dict | None:
    memory, memory_ok, memory_evidence = memory_readback.memory_search_readback(drive, token='promotaris')
    state_probe, state = update_pipeline.update_pipeline_readback(
        drive, python=predecessor, verify_vectors=False,
    )
    served = bool(memory_ok and state is not None)
    if not served:
        drive.retain_for_diagnosis(memory)
        drive.retain_for_diagnosis(state_probe)
    runner.check(
        drive, 'predecessor_memory_after_rollbacks', served,
        passed='the restored predecessor returned the baseline memory through search',
        failed='the restored predecessor did not return and report its memory',
        data={**memory_evidence, 'state': update_pipeline.pipeline_evidence(state)},
        duration_ms=memory_evidence['waited_ms'],
    )
    return state if served else None


def exercise_forced_rollbacks(
    drive, *, source: Path, baseline_manifest: Path, candidate_manifest: Path,
    predecessor: Path, before_state: dict,
) -> dict | None:
    """Force a rollback at every switch boundary; the predecessor must serve unchanged.

    The candidate dies undecided at the boundary, then the operator's
    configuration changes, so the candidate's own check can no longer
    certify the update. Recovery follows the host's path: an MCP request
    runs the command the host is configured with, the stable relay, which
    starts the selected runtime's server. When that server cannot recover
    the update and the relay gives up naming ``daecore restart``, the drill
    runs that remedy; the receipt records which path decided and which
    recovered. A relay may answer the host before the server it started
    has finished, or even begun, recovering, so with the configuration
    changed the drill waits until every process in the sandbox has exited,
    and after the restore until the journal holds the result and the
    update lock is free after it. With the configuration changed, recovery must decide
    rollback, yet can neither certify the candidate nor reopen the
    predecessor, whose identity was frozen with the old configuration:
    no result may be written, no request served, and a restart, when one
    runs, must refuse. Once the exact configuration bytes are back, recovery must
    restore the predecessor, verified by the candidate's code, with a
    result bound to this request and naming the configuration change:
    ``runtime/current`` must name the predecessor's managed runtime again,
    and a host request must be served by that runtime. Recovery resumes
    the update to its end before the check fails, so the boundary moves
    where the crash happens, not where the rollback starts. Each drill
    compares the predecessor's state, read by its frozen probe, with the
    state before the first drill. Returns the predecessor's state after a
    final memory read, or ``None`` when a drill failed.
    """
    expected_payload = payload_identity.manifest_payload_identity(baseline_manifest)
    for index, boundary in enumerate(ROLLBACK_BOUNDARIES):
        if not _rollback_drill(drive, boundary, source=source, predecessor=predecessor, before_state=before_state,
                               expected_payload=expected_payload):
            return None
        if index == 0 and not _locks_exclude_each_other(drive, candidate_manifest, predecessor):
            return None
    return _memory_after_rollbacks(drive, predecessor)
