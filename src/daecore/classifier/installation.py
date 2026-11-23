"""Managed classifier installation state, shared by preparation and serving.

Only the update command publishes this record. Model files alone do not install
a capability: the positive state follows a successful functional probe. The
classifier is opt-in, so a missing record means not installed.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from daecore import paths
from daecore._atomic_file import atomic_write_bytes
from daecore._exclusive_lock import acquire_exclusive
from daecore.private_files import read_control_bytes

INSTALLATION_SCHEMA_VERSION = 1


class ClassifierInstallationError(RuntimeError):
    """The installation choice could not be established safely."""


@dataclass(frozen=True, slots=True)
class ClassifierInstallation:
    installed: bool = False
    generation: int = 0
    cleanup_pending: bool = False


def installation_path(home_dir: Path | None = None) -> Path:
    return (paths.home() if home_dir is None else home_dir) / 'classifier-installation.json'


def read_installation(home_dir: Path | None = None) -> ClassifierInstallation:
    """Read without provisioning; malformed or inaccessible state is an error."""
    path = installation_path(home_dir)
    try:
        raw = read_control_bytes(path, max_bytes=4096)
    except FileNotFoundError:
        return ClassifierInstallation()
    try:
        value = json.loads(raw)
        if (not isinstance(value, dict) or set(value) != {'schema', 'installed', 'generation', 'cleanup_pending'}
                or type(value['schema']) is not int or value['schema'] != INSTALLATION_SCHEMA_VERSION
                or type(value['installed']) is not bool
                or type(value['generation']) is not int or value['generation'] < 1
                or type(value['cleanup_pending']) is not bool
                or (value['installed'] and value['cleanup_pending'])):
            raise ValueError('invalid installation record')
        return ClassifierInstallation(value['installed'], value['generation'], value['cleanup_pending'])
    except (ValueError, TypeError, UnicodeError) as exc:
        raise ClassifierInstallationError('classifier installation state is invalid; run daecore doctor') from exc


def installed(home_dir: Path | None = None) -> bool:
    return (read_installation() if home_dir is None else read_installation(home_dir)).installed


def visible(home_dir: Path | None = None) -> bool:
    """Whether anything a person sees may mention the classifier.

    It is experimental, so it stays out of sight unless installed. No record, or a home
    that cannot even be listed, means it was never installed. A record that exists but
    cannot be read is not proof of absence, so the classifier stays visible and its
    own checks report the damage.
    """
    path = installation_path(home_dir)
    if not os.path.isfile(path):
        return False
    try:
        return installed(home_dir)
    except (OSError, ClassifierInstallationError):
        return True


def _write(state: ClassifierInstallation) -> ClassifierInstallation:
    if not atomic_write_bytes(installation_path(),
                              (json.dumps({'schema': INSTALLATION_SCHEMA_VERSION, **asdict(state)}, sort_keys=True) + '\n').encode()):
        raise ClassifierInstallationError('classifier installation state could not be published')
    return state


def publish_installation(installed: bool, *, cleanup_pending: bool = False,
                         expected: ClassifierInstallation | None = None) -> ClassifierInstallation:
    """Publish the result of setup/update, advancing the worker fencing generation."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    if type(installed) is not bool or type(cleanup_pending) is not bool or (installed and cleanup_pending):
        raise TypeError('installation state must contain valid boolean choices')
    with acquire_exclusive(paths.home() / '.classifier-installation.lock',
                           contention_message='classifier installation is changing'):
        previous = read_installation()
        if expected is not None and previous != expected:
            raise ClassifierInstallationError('classifier installation changed after the choice was prepared')
        if previous.cleanup_pending:
            if installed:
                raise ClassifierInstallationError('finish classifier removal before installing it again')
            return previous
        if (not installed and not previous.installed and previous.generation
                and previous.cleanup_pending == cleanup_pending):
            return previous
        generation = previous.generation + int(installed or previous.installed or previous.generation == 0)
        return _write(ClassifierInstallation(installed, generation, cleanup_pending))


def complete_cleanup(generation: int) -> None:
    """Acknowledge only the removal whose label purge and cache cleanup completed."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    with acquire_exclusive(paths.home() / '.classifier-installation.lock',
                           contention_message='classifier installation is changing'):
        state = read_installation()
        if state.installed or state.generation != generation:
            raise ClassifierInstallationError('classifier installation changed during cleanup')
        if state.cleanup_pending:
            _write(ClassifierInstallation(False, generation))


__all__ = ['ClassifierInstallation', 'ClassifierInstallationError', 'complete_cleanup', 'installation_path',
           'installed', 'publish_installation', 'read_installation', 'visible']
