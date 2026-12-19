"""The version notice: one dim line before an interactive command when a newer Daecore exists.

Two cases share the line. When the Daecore command is newer than the version it runs (after
``pipx upgrade daecore`` or ``uv tool upgrade daecore``), every interactive command shows it
until ``daecore update`` catches up; that reads two installed versions and writes nothing.
A newer release on PyPI, or a newer commit in the folder a source install came from, shows at
most once a day, which the daily claim records. This module owns the line's words; it never
blocks a command, so anything it cannot read shows nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term

#: Set on a command's arguments once its notice has shown, so it shows once.
_SHOWN = '_daecore_version_notice_shown'


def line(newer: str, current: str, command: str, *, stream) -> str:
    """The notice as every command shows it: ``Newest version available: v0.3.1, ...``."""
    return f'Newest version available: {newer}, current version {current} {term.arrow(stream)} run {command}'


def _print(text: str) -> None:
    """One dim line on stderr, which an interactive command's own output never shares."""
    from daecore.term.safety import safe_text

    term.block(term.style(safe_text(text), 'dim', stream=sys.stderr), stream=sys.stderr, styled=True)


def _shown(version: str) -> str:
    from daecore.cli.commands.update.receipt import display_version

    return term.version(display_version(version) or version)


def _pending(*, claim: bool) -> tuple[str, str, str] | None:
    """The notice due now, as the newer and current versions and the command that updates.

    A newer Daecore command comes first and needs no claim; without ``claim`` it is the only one.
    """
    from daecore.daemon.runtime import detect_seed_drift

    ahead = detect_seed_drift()
    if ahead is not None:
        return _shown(ahead.seed_version), _shown(ahead.active_version), 'daecore update'
    if not claim:
        return None
    from daecore.daemon.release_notices import claim_human_release_notice

    notice = claim_human_release_notice()
    if notice is None:
        return None
    newer = f'commit {notice.newer[:12]}' if notice.commit else _shown(notice.newer)
    return newer, _shown(notice.current), notice.command


def show(args) -> None:
    """Print the notice before an interactive command, once."""
    if getattr(args, _SHOWN, False):
        return
    try:
        due = _pending(claim=True)
    except Exception:  # noqa: BLE001 - passive awareness never blocks a command
        return
    if due is not None:
        _print(line(*due, stream=sys.stderr))
        setattr(args, _SHOWN, True)


def offer_update(args, argv: list[str]) -> int | None:
    """Before setup: when the Daecore command is newer than this runtime, offer to update first.

    The line shows even without a terminal. Interactive setup also asks; on yes the update
    runs, then setup again on the new version, and their exit code is setup's. ``--yes`` and
    unattended runs only show the line, because ``--yes`` approves but never chooses.
    ``None`` lets this setup carry on, as it does when the update installed nothing newer.
    """
    try:
        due = _pending(claim=False)
    except Exception:  # noqa: BLE001 - passive awareness never blocks a command
        return None
    if due is None:
        return None
    newer = due[0]
    _print(line(*due, stream=sys.stderr))
    setattr(args, _SHOWN, True)
    try:
        interactive = not getattr(args, 'yes', False) and bool(sys.stdin.isatty())
    except Exception:  # noqa: BLE001 - a stream without isatty is not a terminal
        interactive = False
    if not interactive or not term.confirm(f'Update to {newer} before setting up?', default=True):
        return None
    launcher = _launcher_command()
    if launcher is None:
        return None
    before = _selected_runtime()
    updated = _run([launcher, 'update'])
    if updated:
        from daecore import exit_codes
        from daecore.daemon.uninstall_transaction import (
            RecoveryStatus,
            inspect_uninstall_transaction,
        )

        if updated != exit_codes.PARTIAL or inspect_uninstall_transaction().status is not RecoveryStatus.UNINSTALLED:
            return updated
        # The release is installed and explicitly requires the full setup already in progress.
    if before is not None and _selected_runtime() == before:
        # Nothing newer was installed: the update takes the newest stable release, which a
        # pre-release Daecore command can be ahead of. Carry on here, so setup asks only once.
        return None
    return _run([launcher, *argv])


def _selected_runtime() -> Path | None:
    """The runtime the next Daecore command runs, or ``None`` when it cannot be read."""
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import select_runtime

    try:
        return select_runtime(home()).target
    except Exception:  # noqa: BLE001 - unreadable: setup starts again on whatever the update left
        return None


def _launcher_command() -> str | None:
    """The Daecore command this runtime was started from, which can stage a newer release."""
    from daecore.daemon.runtime import recorded_seed_venv
    from daecore.package_install import runtime_executable

    seed = recorded_seed_venv()
    command = runtime_executable(seed, 'daecore') if seed is not None else None
    return str(command) if command is not None and command.is_file() else None


def _run(command: list[str]) -> int:
    """Run the Daecore command on this terminal and return its exit code. Ctrl-C reaches it
    too, and this waits while it cancels, as the launcher waits for what it starts."""
    from _daecore_entry import wait_for_child
    from daecore.relay_support.environment import child_environment

    return wait_for_child(command, env=child_environment())
