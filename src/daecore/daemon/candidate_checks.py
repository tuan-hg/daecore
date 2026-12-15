"""Whether a candidate runtime can serve this installation, checked before anything changes.

Every check here is read-only, so a refused candidate leaves the installation exactly as it was.
"""
from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from daecore import file_probe, runtime_use
from daecore.relay_support.environment import child_environment
from daecore.subprocesses import no_window_kwargs


def validate_runtime_state_compatibility(config) -> None:
    """Prove this runtime reads every saved file kept at one exact version.

    Each owner's strict reader checks the live home and changes nothing, so an
    update refuses before activation rather than switching to a runtime that
    cannot open the installation. The search index (rebuilt), discovery results
    (discarded when unreadable) and backups (restore checks them) are not
    checked here. The master key is resolved only when encrypted state exists,
    because resolving it can create key material.
    """
    from daecore.classifier.installation import installation_path, read_installation
    from daecore.corpus_pause import inspect_pause_file, watcher_state_path
    from daecore.daemon.sync_policy import read_sync_policy, sync_policy_path
    from daecore.inference.profile import load_state_strict, state_path
    from daecore.memory.canonical.erasure_ledger import (
        daecore_home_for,
        erasure_ledger_path,
        validate_existing_erasure_authority,
    )
    from daecore.memory.canonical.location import resolve_memory_store_location
    from daecore.memory.canonical.store_schema import open_store_snapshot
    from daecore.memory.consent import consent_path, consent_state
    from daecore.security.key_material import derive_memory_key, resolve_master
    from daecore.setup.record import read_record, record_path
    from daecore.storage.meta_store import META_STORE_FILENAME, validate_existing_meta_store
    from daecore.workspace.registry import load_registry, registry_path

    def check(label: str, path: Path, read: Callable[[], object]) -> None:
        try:
            read()
        except Exception as exc:  # noqa: BLE001 - each owner's refusal names its cause
            raise RuntimeError(f'this runtime cannot read the {label} at {path}: {exc}') from exc

    pauses = watcher_state_path()
    for label, path, read in (
        ('workspace registry', registry_path(), load_registry),
        ('native-memory consent', consent_path(), consent_state),
        ('sync policy', sync_policy_path(), read_sync_policy),
        ('classifier installation', installation_path(), read_installation),
        ('execution profile', state_path(), load_state_strict),
        ('corpus pause state', pauses, lambda: inspect_pause_file(pauses)),
        ('setup record', record_path(), read_record),
    ):
        check(label, path, read)

    state_home = daecore_home_for(config)
    store = resolve_memory_store_location(config).store_dir / 'store.enc'
    present = []
    for label, path in (
        ('memory store', store),
        ('integrity metadata', state_home / META_STORE_FILENAME),
        ('erasure ledger', erasure_ledger_path(state_home)),
    ):
        try:
            path.stat()
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(
                f'this runtime cannot inspect the {label} at {path}: {exc}'
            ) from exc
        present.append((label, path))
    if not present:
        return

    master_key = resolve_master(config=config, home=state_home).key

    def read_store() -> None:
        with open_store_snapshot(store, derive_memory_key(bytes(master_key))):
            pass

    readers = {
        'memory store': read_store,
        'integrity metadata': lambda: validate_existing_meta_store(state_home, master_key),
        'erasure ledger': lambda: validate_existing_erasure_authority(config, master_key=master_key),
    }
    for label, path in present:
        check(label, path, readers[label])


# The answer schema of the candidate's ``candidate-check`` entry this updater reads.
_CANDIDATE_CHECK_SCHEMA = 1


def validate_runtime_candidate(venv_dir: Path) -> None:
    """Fail unless a candidate serves this installation and has clean deps.

    The check runs in the candidate interpreter, as the ``candidate-check``
    entry of :mod:`daecore.entry`. The updater itself is still
    executing old in-memory code, so importing in-process would validate the
    wrong runtime. The candidate receives the exact live home and must read
    every saved file the installation keeps at one exact version, then build
    its server, before activation. State compatibility runs before server
    import, so a key-access or schema refusal names the real boundary and
    leaves the active runtime untouched; validating an empty bootstrap home
    would not prove that the promoted runtime can serve the installation it is
    about to own.
    """
    from daecore import relay_payload
    from daecore.package_install import require_uv
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import installed_distribution_evidence

    evidence = installed_distribution_evidence(venv_dir)
    if evidence is not None:
        relay_payload.installed(*evidence)

    sub = 'Scripts' if sys.platform == 'win32' else 'bin'
    suffix = '.exe' if sys.platform == 'win32' else ''
    python = venv_dir / sub / f'python{suffix}'
    # uv settings belong to installs: configured dependency metadata would
    # replace what the candidate actually has installed and hide a missing
    # requirement. `--no-config` skips discovered configuration files, and
    # dropping UV_* settings also drops UV_CONFIG_FILE, which uv still obeys.
    probe_env = {name: value for name, value in child_environment().items() if not name.upper().startswith('UV_')}
    probe_env.pop('PYTHONPATH', None)
    probe_env.pop('PYTHONHOME', None)
    probe_env['DAECORE_HOME'] = str(home())

    def run(label: str, command: Callable[[], list[str]], timeout: float):
        try:
            return runtime_use.runtime_run(
                command(),
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='replace',
                timeout=timeout,
                env=probe_env,
                **no_window_kwargs(),
            )
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f'{label} could not run: {exc}') from exc

    # One process runs the state and server checks, within the time the two
    # separate probes it replaces had together.
    proc = run('candidate check', lambda: [
        str(python), '-I', '-B', '-X', 'utf8', '-m', 'daecore.entry', 'candidate-check',
    ], 240)
    answer = _candidate_answer(proc)
    if answer is None:
        raise RuntimeError('candidate check failed' + _probe_detail(proc))
    if not answer['ok']:
        raise RuntimeError(f"{answer['check']} failed: {answer['error'][-2000:]}")
    # The uv command is built only now, so a missing uv is reported as the
    # dependency check, after the state and import refusals.
    proc = run('dependency check', lambda: [
        require_uv(str(python)), 'pip', 'check', '--no-config', '--python', str(python),
    ], 120)
    if proc.returncode != 0:
        raise RuntimeError('dependency check failed' + _probe_detail(proc))


def _candidate_answer(proc) -> dict[str, Any] | None:
    """The candidate's one JSON answer, or None when it broke the protocol."""
    try:
        answer = json.loads(proc.stdout)
    except (TypeError, ValueError):
        return None
    if (not isinstance(answer, dict) or answer.get('schema_version') != _CANDIDATE_CHECK_SCHEMA
            or type(answer.get('ok')) is not bool or answer['ok'] != (proc.returncode == 0)):
        return None
    if not answer['ok'] and not all(isinstance(answer.get(key), str) for key in ('check', 'error')):
        return None
    return answer


def _probe_detail(proc) -> str:
    detail = ((proc.stdout or '') + (proc.stderr or '')).strip()
    return f': {detail[-2000:]}' if detail else f' (exit {proc.returncode})'


def runtime_is_complete(venv_dir: Path) -> bool:
    """True when a runtime dir carries BOTH a daecore console script and a
    python interpreter — the signal that a prior install finished, not just
    that the venv skeleton exists.

    A dir that merely EXISTS is not enough: an install interrupted after the
    venv was created but before daecore's entry points were written leaves
    ``daecore`` absent, and flipping ``current`` onto it would serve a runtime
    with no console script. The daecore console script is written by daecore's
    own install, so its presence is the local install-completion signal.
    ``runtime.find_repair_target`` separately requires one readable installed
    Daecore distribution before it can recover an active pointer. Dependency
    completeness is NOT proven here: the activation owner's candidate
    validation (import probe plus dependency check) runs against every staged or
    reused candidate before it can activate, and daemon process control's
    own target re-validation is the net that catches a broken pointer target
    before a daemon spawns against it.
    """
    sub = 'Scripts' if sys.platform == 'win32' else 'bin'
    suffix = '.exe' if sys.platform == 'win32' else ''
    scripts = venv_dir / sub
    return file_probe.path_exists(scripts / f'daecore{suffix}') and file_probe.path_exists(scripts / f'python{suffix}')


__all__ = [
    'runtime_is_complete',
    'validate_runtime_candidate',
    'validate_runtime_state_compatibility',
]
