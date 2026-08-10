"""MCP host config alignment helpers.

When ``align_hosts(apply=True)`` rewrites at least one host config, it
also (1) writes a state marker at ``<DAECORE_HOME>/state/last-host-align.json``
so the doctor's ``daemon-health`` check can auto-clear the stale-fingerprint
WARN, and (2) probes the running daemon (if any) for restart so it picks
up the unified fingerprint without waiting for the next MCP host reconnect.

Both side effects are best-effort: marker-write failures and missing
daemons are silent. Tests inject seam functions for the restart probe to
avoid touching a real process.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class HostConfigResult:
    path: str
    found: bool
    drift: bool
    changed: bool
    detail: str


@dataclass(frozen=True)
class HostAlignReport:
    hosts: list[HostConfigResult]

    @property
    def checked(self) -> int:
        return len(self.hosts)

    @property
    def drifted(self) -> int:
        return sum(1 for host in self.hosts if host.drift)

    @property
    def changed(self) -> int:
        return sum(1 for host in self.hosts if host.changed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checked": self.checked,
            "drifted": self.drifted,
            "changed": self.changed,
            "hosts": [host.__dict__ for host in self.hosts],
        }


def align_hosts(
    config_paths: list[Path],
    *,
    canonical_command: str | None = None,
    canonical_args: list[str] | None = None,
    apply: bool = False,
    restart_daemon_fn: Callable[[], bool] | None = None,
    write_marker_fn: Callable[[int, str | None], Path | None] | None = None,
) -> HostAlignReport:
    """Check and optionally align known MCP host configs.

    Side effects when ``apply=True`` and at least one host changed:

    - Drops a state marker at ``<DAECORE_HOME>/state/last-host-align.json``
      so the ``daemon-health`` doctor check can auto-clear its stale
      runtime-fingerprint WARN on the next probe.
    - Triggers a daemon-restart probe so the launcher picks up the
      unified fingerprint immediately (no-op when no daemon is running).

    Both behaviors are best-effort. Failures degrade silently.
    """
    if not apply:
        return _align_hosts_locked(
            config_paths,
            canonical_command=canonical_command,
            canonical_args=canonical_args,
            apply=False,
            restart_daemon_fn=restart_daemon_fn,
            write_marker_fn=write_marker_fn,
        )

    from daecore.daemon.lifecycle_gate import acquire_host_config_lease
    from daecore.daemon.uninstall_transaction import (
        RecoveryStatus,
        recover_uninstall_transaction,
    )

    recovery = recover_uninstall_transaction()
    if recovery.status in {
        RecoveryStatus.FAILED,
        RecoveryStatus.PENDING,
        RecoveryStatus.UNINSTALLED,
    }:
        return HostAlignReport([HostConfigResult(
            '<uninstall-recovery>',
            True,
            True,
            False,
            recovery.reason,
        )])
    from daecore.operations.contract import Authority, Effect
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import domain_authority_scope

    with domain_authority_scope(
        internal_operation_type=(
            INTERNAL_OPERATION_TYPES['host-configuration-mutation']
        ),
        authority=Authority.HOST_INTEGRATION,
        effect=Effect.MUTATE,
    ):
        try:
            attempt = acquire_host_config_lease(operation='hosts-align')
        except OSError as exc:
            return HostAlignReport([HostConfigResult(
                '<host-config-lock>',
                True,
                True,
                False,
                f'{type(exc).__name__}: {exc}',
            )])
        if attempt.lease is None:
            return HostAlignReport([HostConfigResult(
                '<host-config-lock>',
                True,
                True,
                False,
                attempt.decision.reason,
            )])
        try:
            return _align_hosts_locked(
                config_paths,
                canonical_command=canonical_command,
                canonical_args=canonical_args,
                apply=True,
                restart_daemon_fn=restart_daemon_fn,
                write_marker_fn=write_marker_fn,
            )
        finally:
            attempt.lease.release()


def _align_hosts_locked(
    config_paths: list[Path],
    *,
    canonical_command: str | None = None,
    canonical_args: list[str] | None = None,
    apply: bool = False,
    restart_daemon_fn: Callable[[], bool] | None = None,
    write_marker_fn: Callable[[int, str | None], Path | None] | None = None,
) -> HostAlignReport:
    """Align host files after the caller acquired any required writer lease."""
    if apply:
        from daecore.operations.context import require_operation_authority
        from daecore.operations.contract import Authority, Effect

        require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)
    results: list[HostConfigResult] = []
    if canonical_command is not None:
        expected_command = canonical_command
        expected_args = list(canonical_args or [])
    else:
        expected_command, _derived_args = _canonical_mcp_invocation()
        expected_args = list(canonical_args) if canonical_args is not None else _derived_args
    for path in config_paths:
        if not path.exists():
            results.append(HostConfigResult(str(path), False, False, False, "missing"))
            continue
        if path.name == ".mcp.json":
            results.append(_align_mcp_json(path, expected_command, expected_args, apply=apply))
        elif path.name == "config.toml":
            results.append(_align_codex_toml(path, expected_command, expected_args, apply=apply))
        else:
            results.append(HostConfigResult(str(path), True, False, False, "unsupported host config"))
    report = HostAlignReport(results)

    if apply and report.changed > 0:
        marker_writer = write_marker_fn or _write_align_marker
        try:
            marker_writer(report.changed, None)
        except Exception:  # noqa: BLE001 - marker is best-effort
            pass
        restart = restart_daemon_fn if restart_daemon_fn is not None else _probe_daemon_restart
        try:
            restart()
        except Exception:  # noqa: BLE001 - restart is best-effort
            pass

    return report


def default_host_config_paths(project_root: Path) -> list[Path]:
    home = Path.home()
    candidates = [
        project_root / ".mcp.json",
        project_root / ".codex" / "config.toml",
        home / ".codex" / "config.toml",
    ]
    # Deduplicate on resolved identity: with project_root == home (running
    # from the home directory) the project and user Codex configs are the
    # same file, and counting it twice inflates checked/drifted and applies
    # twice.
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        try:
            key = str(candidate.resolve())
        except OSError:
            key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique


def _canonical_mcp_invocation() -> tuple[str, list[str]]:
    """Return the canonical MCP (command, args) pair using the same resolution as setup/render.

    Delegating to render's ``_mcp_invocation`` ensures that align always treats
    the relay form as canonical — the same form setup writes at install time.
    Hardcoding the console script here was what caused align to flag the relay
    form as drift and rewrite it back to direct on every ``daecore doctor`` run.

    Lazy import avoids a module-level dependency on setup.render, keeping the
    import graph acyclic if render ever grows an operations dependency.
    """
    try:
        from daecore.setup.render import _mcp_invocation  # noqa: PLC0415
    except ImportError:
        # Graceful fallback: resolve the console script locally so align
        # remains functional even if the render module is unavailable.
        suffixes = [".exe", ".cmd", ".bat", ""] if sys.platform == "win32" else [""]
        scripts_dir = Path(sys.executable).resolve().parent
        for suffix in suffixes:
            candidate = scripts_dir / f"daecore-mcp{suffix}"
            if candidate.is_file():
                return str(candidate).replace("\\", "/"), []
        command = shutil.which("daecore-mcp") or "daecore-mcp"
        return command.replace("\\", "/"), []
    command, args = _mcp_invocation(sys.executable)
    return command.replace("\\", "/"), args


_ALIGN_MARKER_FILENAME = "last-host-align.json"


def align_marker_path() -> Path:
    """Resolve the on-disk path for the host-align state marker."""
    from daecore.paths import home as daecore_home

    return daecore_home() / "state" / _ALIGN_MARKER_FILENAME


def _write_align_marker(changed: int, fingerprint: str | None) -> Path | None:
    """Persist ``last-host-align.json`` so daemon-health can auto-clear.

    The marker carries the host-align timestamp + fingerprint so the
    next ``daecore doctor`` run can short-circuit the stale-fingerprint
    WARN once the running daemon's reported fingerprint matches.
    """
    if fingerprint is None:
        try:
            from daecore.daemon.identity import runtime_fingerprint

            fingerprint = runtime_fingerprint()
        except Exception:  # noqa: BLE001 - fingerprint compute is best-effort
            fingerprint = None
    payload = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "epoch": _utc_epoch(),
        "fingerprint": fingerprint,
        "changed": changed,
    }
    marker = align_marker_path()
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return marker
    except OSError:
        return None


def read_align_marker() -> dict[str, Any] | None:
    """Read the host-align state marker if present and parseable."""
    marker = align_marker_path()
    if not marker.exists():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _utc_epoch() -> int:
    """Return wall-clock UTC epoch seconds (test-injectable indirectly).

    Aware UTC, not `utcnow()`: the naive form carries no offset, so
    `.timestamp()` reinterprets it as local time and skews the value by the
    machine's UTC offset — which pushed the doctor freshness window
    (`0 <= now - epoch <= 86400`) permanently out of range off UTC+0.
    """
    return int(datetime.now(UTC).timestamp())


def _probe_daemon_restart() -> bool:
    """Spawn a detached MCP launcher to pick up the unified fingerprint.

    Idempotent — no-op when no daemon is bound on the configured port.
    Best-effort: returns True on a successful detach spawn, False
    otherwise. Tests inject ``restart_daemon_fn`` to bypass.
    """
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    refusal = daemon_spawn_refusal()
    if refusal is not None:
        render_daemon_spawn_refusal(refusal)
        return False

    try:
        from daecore import envconf as _envconf

        port = int(_envconf.get("DAECORE_DAEMON_PORT"))
    except Exception:  # noqa: BLE001
        port = 7424
    host = "127.0.0.1"
    if not _tcp_alive(host, port):
        return False
    restart_command, restart_args = _canonical_mcp_invocation()
    cmd = [restart_command, *restart_args]
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": os.environ.copy(),
    }
    if os.name == "nt":
        kwargs["creationflags"] = (
            subprocess.DETACHED_PROCESS  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(cmd, **kwargs)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _tcp_alive(host: str, port: int, *, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _align_mcp_json(
    path: Path,
    canonical_command: str,
    canonical_args: list[str],
    *,
    apply: bool,
) -> HostConfigResult:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return HostConfigResult(str(path), True, False, False, f"unreadable: {exc}")
    entry = _mcp_json_entry(data)
    if entry is None:
        return HostConfigResult(str(path), True, False, False, "no daecore MCP entry")
    old_command = str(entry.get("command") or "")
    old_args = list(entry.get("args") or [])
    current_content_hash = None
    patches = None
    setup_hash_basis = None
    setup_hash_basis_key = None
    hash_is_comparable = False
    if '_daecore_setup_content_hash' in data:
        try:
            from daecore.setup.merge.json_patch import (
                SETUP_HASH_BASIS,
                SETUP_HASH_BASIS_KEY,
                mcp_json_patches,
                recorded_content_hash,
            )

            patches = mcp_json_patches()
            current_content_hash = recorded_content_hash(data, patches)
            setup_hash_basis = SETUP_HASH_BASIS
            setup_hash_basis_key = SETUP_HASH_BASIS_KEY
            hash_is_comparable = (
                data.get(SETUP_HASH_BASIS_KEY) == SETUP_HASH_BASIS
            )
        except Exception as exc:  # noqa: BLE001 - broken package must be visible
            return HostConfigResult(
                str(path),
                True,
                True,
                False,
                f'ownership contract unavailable: {type(exc).__name__}: {exc}',
            )
    content_hash_stale = (
        current_content_hash is not None
        and hash_is_comparable
        and data['_daecore_setup_content_hash'] != current_content_hash
    )
    drift = (
        old_command != canonical_command
        or old_args != canonical_args
        or content_hash_stale
    )
    if not drift:
        return HostConfigResult(str(path), True, False, False, "already aligned")
    if apply:
        entry["command"] = canonical_command
        entry["args"] = canonical_args
        if (
            patches is not None
            and setup_hash_basis_key is not None
            and hash_is_comparable
        ):
            # Recompute AFTER the transport mutation. Stamping the pre-rewrite
            # projection makes the file disagree with itself and forces a
            # second alignment pass.
            refreshed_content_hash = recorded_content_hash(data, patches)
            if refreshed_content_hash is None:
                return HostConfigResult(
                    str(path), True, True, False,
                    'owned MCP entry could not be projected for restamping',
                )
            data['_daecore_setup_content_hash'] = refreshed_content_hash
            data[setup_hash_basis_key] = setup_hash_basis
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return HostConfigResult(
        str(path),
        True,
        True,
        apply,
        (
            "content hash requires restamp"
            if content_hash_stale
            and old_command == canonical_command
            and old_args == canonical_args
            else f"{old_command} {old_args} -> {canonical_command} {canonical_args}"
        ),
    )


def _mcp_json_entry(data: dict[str, Any]) -> dict[str, Any] | None:
    servers = data.get("mcpServers")
    if isinstance(servers, dict) and isinstance(servers.get("daecore"), dict):
        return servers["daecore"]
    servers = data.get("servers")
    if isinstance(servers, dict) and isinstance(servers.get("daecore"), dict):
        return servers["daecore"]
    return None


def _align_codex_toml(
    path: Path,
    canonical_command: str,
    canonical_args: list[str],
    *,
    apply: bool,
) -> HostConfigResult:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        return HostConfigResult(str(path), True, False, False, f"unreadable: {exc}")
    if _toml_section_bounds(text.splitlines(), "[mcp_servers.daecore]") is None:
        return HostConfigResult(str(path), True, False, False, "no daecore MCP entry")
    command_line = _find_assignment_in_section(text, "[mcp_servers.daecore]", "command")
    args_line = _find_assignment_in_section(text, "[mcp_servers.daecore]", "args")
    expected_args = json.dumps(canonical_args)
    parsed_transport = _parse_codex_transport(text)
    if parsed_transport is None:
        transport_drift = (command_line != f"command = '{canonical_command}'") or (
            args_line != f"args = {expected_args}"
        )
    else:
        actual_command, actual_args = parsed_transport
        transport_drift = (
            actual_command != canonical_command or actual_args != canonical_args
        )
    content_hash_stale = _toml_content_hash_stale(text)
    drift = transport_drift or content_hash_stale
    if apply and transport_drift:
        text = _replace_assignment_in_section(
            text,
            "[mcp_servers.daecore]",
            "command",
            f"command = '{canonical_command}'",
        )
        text = _replace_assignment_in_section(
            text,
            "[mcp_servers.daecore]",
            "args",
            f"args = {expected_args}",
        )
    if apply and drift:
        text = _restamp_toml_content_hash(text)
        path.write_text(text, encoding="utf-8")
    return HostConfigResult(
        str(path),
        True,
        drift,
        apply and drift,
        (
            "aligned"
            if not drift
            else "content hash requires restamp"
            if content_hash_stale and not transport_drift
            else f"{command_line}; {args_line}"
        ),
    )


def _parse_codex_transport(text: str) -> tuple[str, list[str]] | None:
    """Read the Daecore transport semantically so TOML quote style is irrelevant."""
    try:
        document = tomllib.loads(text)
        entry = document["mcp_servers"]["daecore"]
        command = entry.get("command")
        args = entry.get("args")
    except (KeyError, TypeError, tomllib.TOMLDecodeError):
        return None
    if not isinstance(command, str) or not isinstance(args, list):
        return None
    if not all(isinstance(arg, str) for arg in args):
        return None
    return command, args


def _toml_owned_content_hash(text: str) -> str | None:
    try:
        from daecore.sentinel.hashing import compute_content_hash
        from daecore.setup import template_root
        from daecore.setup.merge.toml_block import _scan_sentinel_blocks
    except Exception:  # noqa: BLE001
        return None
    current_blocks = {
        block.sentinel: block for block in _scan_sentinel_blocks(text)
    }
    if not current_blocks:
        return None
    try:
        template = (template_root() / "codex" / "config.toml.patch").read_text(
            encoding="utf-8",
        )
    except OSError:
        return None
    template_blocks = _scan_sentinel_blocks(template)
    owned_text = "".join(
        current_blocks[block.sentinel].text
        for block in template_blocks
        if block.sentinel in current_blocks
    )
    return compute_content_hash(owned_text) if owned_text else None


_TOML_CONTENT_HASH_RE = re.compile(
    r"^(?P<prefix>\s*#\s*daecore-setup-template:.*\bcontent_hash:)"
    r"(?P<hash>[0-9a-f]+)(?P<suffix>\s*)$",
)


def _toml_content_hash_stale(text: str) -> bool:
    owned_hash = _toml_owned_content_hash(text)
    if owned_hash is None:
        return False
    for line in text.splitlines():
        match = _TOML_CONTENT_HASH_RE.match(line)
        if match is not None:
            return match.group("hash") != owned_hash
    return False


def _restamp_toml_content_hash(text: str) -> str:
    owned_hash = _toml_owned_content_hash(text)
    if owned_hash is None:
        return text
    lines = text.splitlines(keepends=True)
    for index, raw in enumerate(lines):
        ending = "\n" if raw.endswith("\n") else ""
        line = raw[:-1] if ending else raw
        match = _TOML_CONTENT_HASH_RE.match(line)
        if match is None:
            continue
        lines[index] = (
            f'{match.group("prefix")}{owned_hash}{match.group("suffix")}{ending}'
        )
        break
    return "".join(lines)


def _find_assignment(text: str, key: str) -> str | None:
    for line in text.splitlines():
        if line.strip().startswith(f"{key} ="):
            return line.strip()
    return None


def _find_assignment_in_section(text: str, header: str, key: str) -> str | None:
    lines = text.splitlines()
    bounds = _toml_section_bounds(lines, header)
    if bounds is None:
        return None
    start, end = bounds
    for line in lines[start + 1 : end]:
        if line.strip().startswith(f"{key} ="):
            return line.strip()
    return None


def _replace_assignment(text: str, key: str, replacement: str) -> str:
    lines = []
    replaced = False
    for line in text.splitlines():
        if not replaced and line.strip().startswith(f"{key} ="):
            prefix = line[: len(line) - len(line.lstrip())]
            lines.append(prefix + replacement)
            replaced = True
        else:
            lines.append(line)
    if not replaced:
        lines.append(replacement)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _replace_assignment_in_section(text: str, header: str, key: str, replacement: str) -> str:
    lines = text.splitlines()
    bounds = _toml_section_bounds(lines, header)
    if bounds is None:
        return text
    start, end = bounds
    replaced = False
    for index in range(start + 1, end):
        if lines[index].strip().startswith(f"{key} ="):
            prefix = lines[index][: len(lines[index]) - len(lines[index].lstrip())]
            lines[index] = prefix + replacement
            replaced = True
            break
    if not replaced:
        lines.insert(end, replacement)
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def _toml_section_bounds(lines: list[str], header: str) -> tuple[int, int] | None:
    start = None
    for index, line in enumerate(lines):
        if line.strip() == header:
            start = index
            break
    if start is None:
        return None
    end = len(lines)
    for index in range(start + 1, len(lines)):
        stripped = lines[index].strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            end = index
            break
    return start, end


__all__ = [
    "HostAlignReport",
    "HostConfigResult",
    "align_hosts",
    "align_marker_path",
    "default_host_config_paths",
    "read_align_marker",
]
