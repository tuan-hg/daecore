"""Whether the stable relay copy and the tool seed's launcher still agree with a runtime.

One read-only report (:func:`artifact_currency`) serves update, activation, setup and Doctor alike. It
names the files its verdict depends on, so a periodic observer can reuse the verdict until one changes.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from daecore.daemon.runtime import _native_relay
from daecore.daemon.runtime._custody import RuntimeCustodyError, site_package_dirs
from daecore.daemon.runtime._relay import relay_source
from daecore.daemon.runtime._seed_launcher import (
    entry_module_path,
    entry_protocol,
    inspect_seed_launcher,
    seed_launcher_executable,
)
from daecore.paths import relay_script_path


def _artifact_inputs(root: Path, relative: str) -> tuple[Path, ...]:
    """Files and discovery directories whose changes can select new bytes.

    Watching just the selected file misses a newly completed Python layout
    or an earlier candidate appearing. Directory signatures cover new layout
    names; candidate paths cover files created inside existing directories.
    """
    inputs = [root, root / 'lib', root / 'lib64']
    for site in site_package_dirs(root):
        inputs.extend((site.parent, site, site / relative))
    return tuple(dict.fromkeys(inputs))


@dataclass(frozen=True)
class ArtifactState:
    """Whether one artifact outside the runtime agrees with the selected one.

    ``applicable`` is False when the artifact has no owner in this invocation
    (no tool seed for the launcher): nothing to publish, nothing to report.
    ``assessed`` is False when the artifact has an owner but the root carries
    nothing to compare it against (no relay module, no readable entry module):
    a publication from that root would fail, and the report says so instead
    of calling the artifact stale. ``current`` is True only when the artifact
    was assessed and matches; ``detail`` says why in every case.
    """

    applicable: bool
    current: bool
    detail: str
    assessed: bool = True


@dataclass(frozen=True)
class RuntimeArtifacts:
    """Read-only currency of the relay copy and the seed launcher for one root.

    ``inputs`` are the files the verdict depends on, present or not: the ones
    that were read and the ones whose absence decided the verdict, so a
    periodic observer can repeat the (cheap) stat of each and reuse the
    verdict until one of them changes or appears.
    """

    runtime_root: Path
    relay: ArtifactState
    launcher: ArtifactState
    inputs: tuple[Path, ...] = ()

    @property
    def stale(self) -> tuple[str, ...]:
        """Names of the assessed artifacts that do not match the runtime."""
        return tuple(
            name
            for name, state in (('relay', self.relay), ('launcher', self.launcher))
            if state.applicable and state.assessed and not state.current
        )

    @property
    def unassessable(self) -> tuple[str, ...]:
        """Names of the owned artifacts the runtime root cannot vouch for."""
        return tuple(
            name
            for name, state in (('relay', self.relay), ('launcher', self.launcher))
            if state.applicable and not state.assessed
        )


def artifact_currency(root: Path) -> RuntimeArtifacts:
    """Report whether the connection program and seed launcher match ``root``.

    Read-only and authority-free, so Doctor can run it against the runtime the
    pointer selects. Neither artifact belongs to a home. The permanent command
    selects a folder beside the private Python. The seed launcher belongs to
    the invocation: it is the tool seed this process came through
    (``DAECORE_SEED_VENV``, or the interpreter's own pipx metadata), assessed
    only when there is one, and its required protocol is read by path from
    ``root``'s own entry module, never from whatever entry module this process
    imported.
    """
    relay, relay_inputs = _relay_state(root)
    launcher, launcher_inputs = _launcher_state(root)
    return RuntimeArtifacts(
        runtime_root=root,
        relay=relay,
        launcher=launcher,
        inputs=(*relay_inputs, *launcher_inputs),
    )


def _relay_state(root: Path) -> tuple[ArtifactState, tuple[Path, ...]]:
    dest = relay_script_path()
    inputs = (dest, *_artifact_inputs(root, 'daecore/relay.py'))
    try:
        source = relay_source(root)
    except RuntimeCustodyError as exc:
        # The verdict was decided by absence: every place the relay could
        # appear, and the root itself, are inputs so its arrival is noticed.
        return ArtifactState(True, False, str(exc), assessed=False), inputs
    extra = []
    try:
        slot = _native_relay.inspect(root, source, dest.parent / 'native', extra)
    except RuntimeCustodyError as exc:
        return ArtifactState(True, False, str(exc)), (*inputs, *extra)
    if slot is not None:
        return ArtifactState(True, True, 'the installed connection matches the selected app'), (*inputs[1:], *extra)

    # Only the predecessor of a cross-version rollback still runs this script.
    try:
        published = dest.read_bytes()
    except FileNotFoundError:
        return ArtifactState(True, False, f'the stable relay copy is missing at {dest}'), inputs
    except OSError as exc:
        return ArtifactState(True, False, f'the stable relay copy is unreadable: {exc}'), inputs
    try:
        expected = source.read_bytes()
    except OSError as exc:
        return ArtifactState(True, False, f'the runtime relay is unreadable: {exc}'), inputs
    if published != expected:
        return ArtifactState(
            True, False, f'the stable relay copy at {dest} differs from {source}',
        ), inputs
    return ArtifactState(True, True, f'the stable relay copy matches {source}'), (*inputs, *extra)


def _launcher_state(root: Path) -> tuple[ArtifactState, tuple[Path, ...]]:
    launcher = seed_launcher_executable(None)
    seed = launcher.parent.parent if launcher is not None else Path(sys.executable).absolute().parent.parent
    seed_metadata = (seed / 'pipx_metadata.json', seed / 'uv-receipt.toml')
    if launcher is None:
        return ArtifactState(
            False, False, 'this invocation did not come through a managed tool seed',
        ), seed_metadata
    inputs = (*seed_metadata, launcher, *_artifact_inputs(root, '_daecore_entry.py'))
    entry = entry_module_path(root, require_existing=True)
    expected = entry_protocol(entry) if entry is not None else None
    if expected is None:
        # Decided by absence: the places the runtime's entry module could
        # appear are inputs, so an install completing there is noticed.
        return ArtifactState(
            True, False, f'the runtime at {root} has no readable _daecore_entry module',
            assessed=False,
        ), inputs
    status = inspect_seed_launcher(
        expected_protocol=expected,
    )
    if status.seed_venv is not None:
        inputs += _artifact_inputs(status.seed_venv, '_daecore_entry.py')
    return ArtifactState(True, status.current, status.detail), inputs
