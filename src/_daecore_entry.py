"""Shared entry stub for the ``daecore`` and ``daecore-mcp`` commands.

The pipx-installed ``daecore`` console script targets this module instead
of the real CLI package directly. ``daecore update`` installs new versions
side by side under ``~/.daecore/runtime/daecore-<version>/`` and flips a
pointer at ``~/.daecore/runtime/current`` to whichever one is active -- a
real symlink on platforms that support it, and on Windows (where creating a
symlink needs a privilege most installs do not have) a small text file
whose body is the target path. The original pipx install location never
changes, so without a redirect step every invocation would keep running
whatever version pipx first installed, no matter how many updates ran
since.

This module stays free of any import from the ``daecore`` package at
module scope, and the functions below do not touch it either until the
very last step: the stub must decide which installed version handles the
command using this venv's standard library alone, so its behavior can
never depend on the package bytes it exists to route around. The real CLI
is imported lazily, on the one path where redirection is ruled out.
``python -m daecore`` shares this exact authority — ``daecore.__main__``
delegates to :func:`main` — so both public spellings select the same
runtime. ``daecore-mcp`` uses the same selector before importing its launcher.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Updated independently inside the pipx seed by ``daecore update``.  The seed
# is a stable handoff point, not a second Daecore runtime; this integer lets the
# managed runtime verify that the handoff logic understands its current
# protocol without importing the full package from the seed.
LAUNCHER_PROTOCOL_VERSION = 3

# Set on the child process by this module's own re-exec, so that process
# knows it already IS the redirected target and must not redirect again.
_REEXEC_ENV_VAR = "DAECORE_REEXEC"

# Also set on the child: the venv this stub is running from (the pipx seed).
# The redirected runtime compares the seed's installed version against its
# own to detect an external `pipx upgrade`/reinstall that the pointer
# redirect would otherwise hide forever (see
# ``daecore.daemon.runtime.detect_seed_drift``). Exporting one env var
# keeps the stub decision-free — the comparison and any reporting happen in
# the real CLI, never here.
_SEED_ENV_VAR = "DAECORE_SEED_VENV"


def _managed_seed_venv(venv: Path) -> Path | None:
    """Return ``venv`` only when pipx records Daecore as one of its apps.

    ``python -m daecore`` uses this same entry module, but its interpreter is
    not the stable pipx seed. Publishing an ordinary development venv as a
    seed makes the redirected runtime inspect a launcher that cannot exist
    there and turns a successful source update into a false failure.
    """
    try:
        payload = json.loads(
            (venv / "pipx_metadata.json").read_text(encoding="utf-8")
        )
        apps = payload["main_package"]["apps"]
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError):
        return None
    if not isinstance(apps, list):
        return None
    normalized = {str(app).lower() for app in apps}
    return venv if normalized.intersection({"daecore", "daecore.exe"}) else None


def _daecore_home() -> Path:
    """Return the Daecore home directory, resolved identically to
    ``daecore.paths.home()`` but without importing the ``daecore`` package.

    A ``DAECORE_HOME`` value wins only when it is non-empty after stripping
    whitespace, and is then expanded (``~``) and resolved to an absolute
    path; a whitespace-only value falls through to ``~/.daecore``. This must
    match ``daecore.paths.home()`` byte for byte: the daemon and MCP launcher
    locate ``runtime/current`` through that helper, so any divergence here
    would send the stub looking in a different directory and silently fall
    back to the stale pipx runtime -- the exact failure this stub prevents.
    """
    override = os.environ.get("DAECORE_HOME", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".daecore"


def _resolve_pointer(pointer: Path) -> Path | None:
    """Read a runtime pointer file with the same semantics as
    ``daecore.daemon.runtime._read_pointer``, in pure stdlib.

    A symlink is read via ``os.readlink``; anything else falls back to the
    Windows text-marker form and is read as a plain file whose stripped
    body is the target path. ``is_symlink`` is checked before ``exists`` so
    that a broken symlink -- one whose target has been removed -- still
    yields the dead target path instead of looking like no pointer at all;
    deciding what a missing target means is left to the caller. Any
    ``OSError`` along the way (concurrent deletion, a permission problem)
    is treated the same as no pointer.
    """
    try:
        is_link = pointer.is_symlink()
    except OSError:
        return None
    if is_link:
        try:
            return Path(os.readlink(pointer))
        except OSError:
            return None
    if not pointer.exists():
        return None
    try:
        return Path(pointer.read_text().strip())
    except OSError:
        return None


def _runtime_exe(target: Path, command: str = "daecore") -> Path:
    """Return the path a runtime directory's own ``daecore`` executable
    would live at, given the directory's OS-specific venv layout."""
    return target / (f"Scripts/{command}.exe" if os.name == "nt" else f"bin/{command}")


def _reexec_target(home: Path, command: str = "daecore") -> Path | None:
    """Decide which runtime, if any, this invocation should redirect to.

    Returns the runtime directory to redirect into, or ``None`` when this
    process should simply run the CLI itself -- covering three cases: no
    usable pointer exists, the pointer's target has no executable of its
    own, or the pointer already resolves to the very venv this stub is
    running from. That last case matters because a runtime's own console
    script also goes through this same stub; without the self-check, a
    runtime invoked directly would spawn a copy of itself instead of
    running the command.
    """
    target = _resolve_pointer(home / "runtime" / "current")
    if target is None:
        return None
    if not _runtime_exe(target, command).exists():
        return None
    own_venv = Path(sys.executable).resolve().parent.parent
    if own_venv == target.resolve():
        return None
    return target


def _run_real_cli() -> int | None:
    """Fall through to the real CLI once redirection is no longer in play.

    This is the only place this module ever imports the ``daecore``
    package, and it happens lazily, right here, rather than at module
    scope. ``daecore.cli.main`` already calls ``sys.exit`` on every path
    through it, so this simply lets that propagate; wrapping it in
    ``sys.exit`` again is a harmless no-op unless that contract ever
    changes to a plain return value.
    """
    from daecore.cli import main as _cli_main
    sys.exit(_cli_main())


def _run_real_mcp() -> None:
    """Import the MCP launcher only after selecting its runtime."""
    from daecore.scripts.mcp_launcher import main as mcp_main

    mcp_main()


def main() -> None:
    """Entry point for both public console scripts, selected by executable name.

    A process that finds ``DAECORE_REEXEC=1`` already set knows it is the
    child spawned by a previous run of this very function, so it skips
    straight to the real CLI -- without that check, a pointer aimed back at
    itself (or simply a mistake in the pointer file) could bounce forever.
    Otherwise the runtime pointer is resolved and, when it names a usable
    and different runtime, this process hands off to it: on Windows via a
    child process rather than replacing the process image, because
    replacing it here would break Ctrl-C delivery, make the exit code
    unreliable, and orphan the console pipes the parent terminal holds;
    on other platforms ``os.execve`` replaces the process directly, which
    carries none of those problems there.
    """
    command = "daecore-mcp" if Path(sys.argv[0]).stem.lower() == "daecore-mcp" else "daecore"
    run = _run_real_mcp if command == "daecore-mcp" else _run_real_cli
    if os.environ.get(_REEXEC_ENV_VAR) == "1":
        return run()

    target = _reexec_target(_daecore_home(), command)
    if target is None:
        return run()

    target_exe = _runtime_exe(target, command)
    own_venv = Path(sys.executable).resolve().parent.parent
    env = {**os.environ, _REEXEC_ENV_VAR: "1"}
    env.pop(_SEED_ENV_VAR, None)
    if (seed := _managed_seed_venv(own_venv)) is not None:
        env[_SEED_ENV_VAR] = str(seed)
    argv_tail = sys.argv[1:]

    if os.name == "nt":
        import subprocess
        try:
            proc = subprocess.run([str(target_exe), *argv_tail], env=env)
        except KeyboardInterrupt:
            sys.exit(130)
        sys.exit(proc.returncode)
    else:
        os.execve(str(target_exe), [str(target_exe), *argv_tail], env)
