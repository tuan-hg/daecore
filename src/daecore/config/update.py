"""Retire supported predecessor settings inside the normal update transaction.

Ordinary reads own only the current configuration. This conversion belongs to
the updater while the preceding runtime remains a supported rollback target.
Its immutable input and output live in the updater's sealed preimage, so a
retry never guesses which bytes it may replace.
"""
from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from daecore._atomic_file import atomic_write_bytes
from daecore.config.authority import (
    GLOBAL_CONFIG_FILENAME,
    RECOVERY_FILENAME,
    authority_config_path,
    parse_authority_document,
)
from daecore.config.schema import Config, ConfigError

_FILES = (GLOBAL_CONFIG_FILENAME, RECOVERY_FILENAME)


def _retire_settings(payload: bytes) -> bytes:
    import tomlkit

    try:
        document = tomlkit.parse(payload.decode('utf-8'))
    except (ValueError, UnicodeError) as exc:
        raise ConfigError('the update configuration is not valid UTF-8 TOML') from exc
    data = document.unwrap()
    if type(data.get('schema_version')) is not int or data['schema_version'] != 2:
        raise ConfigError('the update requires configuration schema_version = 2')

    changed = False
    if 'fusion' in data:
        fusion = data['fusion']
        if (
            not isinstance(fusion, Mapping)
            or set(fusion) - {'mode', 'alpha', 'rrf_k'}
            or not isinstance(fusion.get('mode', 'rrf'), str)
            or fusion.get('mode', 'rrf') not in {'rrf', 'tm2c2'}
            or type(fusion.get('alpha', 0.6)) not in {int, float}
            or not math.isfinite(fusion.get('alpha', 0.6))
            or not 0 <= fusion.get('alpha', 0.6) <= 1
            or type(fusion.get('rrf_k', 60)) is not int
            or fusion.get('rrf_k', 60) < 1
        ):
            raise ConfigError('the retired [fusion] settings are invalid')
        del document['fusion']
        changed = True
    if 'recall' in data:
        recall = data['recall']
        if not isinstance(recall, Mapping) or set(recall) - {'cross_workspace'}:
            raise ConfigError('the retired [recall] settings are invalid')
        scope = recall.get('cross_workspace', {})
        if (
            not isinstance(scope, Mapping) or set(scope) - {'default'}
            or not isinstance(scope.get('default', 'active'), str)
            or scope.get('default', 'active') not in {'all', 'active', 'global'}
        ):
            raise ConfigError('the retired recall workspace setting is invalid')
        del document['recall']
        changed = True
    workspaces = data.get('workspace', {})
    if not isinstance(workspaces, Mapping):
        raise ConfigError('[workspace] must contain workspace tables')
    for workspace, stanza in workspaces.items():
        if not isinstance(stanza, Mapping):
            raise ConfigError('workspace configuration must be a table')
        sources = stanza.get('sources', [])
        if not isinstance(sources, list):
            raise ConfigError('workspace sources must be an array of tables')
        for index, source in enumerate(sources):
            if not isinstance(source, Mapping):
                raise ConfigError('each workspace source must be a table')
            if 'reconstitute' in source:
                if type(source['reconstitute']) is not bool:
                    raise ConfigError('the retired source reconstitute setting must be boolean')
                del document['workspace'][workspace]['sources'][index]['reconstitute']
                changed = True
    result = tomlkit.dumps(document).encode('utf-8') if changed else payload
    parse_authority_document(result, source=authority_config_path())
    return result


def _read(path: Path) -> bytes | None:
    if path.is_symlink() or (path.exists() and not path.is_file()):
        raise ConfigError(f'configuration path is not a regular file: {path.name}')
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class PreparedConfiguration:
    config: Config
    active_sha256: str | None
    requires_conversion: bool


def prepare_configuration(*, preimage: Path | None = None) -> PreparedConfiguration:
    """Bind interpretation to exact bytes, without changing the authority.

    Recovery uses the verified sealed input: publication may have stopped
    with the active filename temporarily absent.
    """
    from daecore.config.loader import _config_from_authority, load_config

    path = authority_config_path()
    source = preimage / 'configuration' if preimage is not None else path.parent
    payload = _read(source / GLOBAL_CONFIG_FILENAME)
    if payload is None:
        if preimage is not None and _read(path) is not None:
            raise ConfigError('configuration appeared outside the update; its bytes were preserved')
        return PreparedConfiguration(load_config(), None, False)
    candidate = _retire_settings(payload)
    recovery = _read(source / RECOVERY_FILENAME)
    recovery_needs_conversion = False
    if recovery is not None:
        try:
            recovery_needs_conversion = _retire_settings(recovery) != recovery
        except ConfigError:
            # A valid active authority can replace an unusable recovery copy.
            # Different valid current settings alone do not require migration.
            recovery_needs_conversion = True
    return PreparedConfiguration(
        _config_from_authority(parse_authority_document(candidate, source=path)),
        hashlib.sha256(payload).hexdigest(),
        candidate != payload or recovery_needs_conversion,
    )


def snapshot_configuration(preimage: Path, *, expected_active_sha256: str | None) -> None:
    """Capture exact authored bytes before the updater seals its preimage."""
    directory = preimage / 'configuration'
    directory.mkdir()
    home = authority_config_path().parent
    active = _read(home / GLOBAL_CONFIG_FILENAME)
    digest = hashlib.sha256(active).hexdigest() if active is not None else None
    if digest != expected_active_sha256:
        raise ConfigError('configuration changed after update fencing; retry the update')
    for name, payload in (
        (GLOBAL_CONFIG_FILENAME, active),
        (RECOVERY_FILENAME, _read(home / RECOVERY_FILENAME)),
    ):
        if payload is not None and not atomic_write_bytes(directory / name, payload):
            raise OSError(f'could not seal update configuration: {name}')
    if active is not None:
        if not atomic_write_bytes(directory / 'next.toml', _retire_settings(active)):
            raise OSError('could not seal the converted update configuration')


def apply_configuration(preimage: Path, *, rollback: bool = False) -> None:
    """Publish sealed bytes under the shared writer locks, with replay custody."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect
    from daecore.workspace.config_transaction import configuration_writer_locks

    directory = preimage / 'configuration'
    if not directory.is_dir() or directory.is_symlink():
        raise ConfigError('the update configuration preimage is missing')
    original = _read(directory / GLOBAL_CONFIG_FILENAME)
    candidate = _read(directory / 'next.toml')
    if candidate is None and original is None:
        return
    if original is None or candidate is None:
        raise ConfigError('the update configuration preimage is incomplete')
    require_operation_authority(Authority.CONFIGURATION, Effect.MUTATE)
    home = authority_config_path().parent
    claims = preimage.parent / 'configuration-claims'
    with configuration_writer_locks():
        if claims.is_symlink():
            raise ConfigError('the update configuration custody path is invalid')
        claims.mkdir(exist_ok=True)
        # Catch an already visible edit before changing either file. A save
        # after this check is caught against the actual file we take custody of.
        for name in _FILES:
            allowed = {_read(directory / name), candidate}
            current = _read(home / name)
            claimed = _read(claims / name)
            if current not in allowed and not (current is None and claimed in allowed):
                raise ConfigError(f'{name} changed outside the update; its bytes were preserved')
        for name in _FILES:
            before = _read(directory / name)
            _publish_configuration(
                home / name, claims / name, before if rollback else candidate,
                allowed={before, candidate},
            )


def _publish_configuration(
    target: Path, claim: Path, payload: bytes | None, *, allowed: set[bytes | None],
) -> None:
    """Take custody, validate, then create without replacing another save.

    The offline fence excludes readers and admitted writers. Renaming the
    target first closes the check/replace race with an external editor; the
    displaced bytes survive a crash. Exclusive publication admits a fully
    fsynced file only if no editor has recreated the target meanwhile.
    Conflict custody stays outside the immutable preimage and is never GC'd.
    """
    from daecore._atomic_file import _fsync_parent

    current = _read(target)
    claimed = _read(claim)
    if claimed is not None and claimed not in allowed:
        raise ConfigError(f'{target.name} changed outside the update; saved bytes remain at {claim}')
    if current == payload:
        if claim.exists():
            claim.unlink()
        return
    if current is not None:
        if claimed is not None:
            claim.unlink()
        target.rename(claim)
        _fsync_parent(target)
        claimed = _read(claim)
    if claimed not in allowed:
        # Restore the authored save only into an absent name. If another save
        # already occupies it, preserve both versions and refuse.
        preserved = claim
        if claimed is not None:
            try:
                _publish_absent(claim, target)
                preserved = target
            except FileExistsError:
                pass
        raise ConfigError(f'{target.name} changed outside the update; saved bytes remain at {preserved}')
    if payload is not None:
        pending = claim.with_name(claim.name + '.next')
        if not atomic_write_bytes(pending, payload):
            raise OSError(f'could not write update configuration: {target.name}')
        try:
            _publish_absent(pending, target)
        except FileExistsError as exc:
            raise ConfigError(f'{target.name} changed during publication; its bytes were preserved') from exc
        finally:
            pending.unlink(missing_ok=True)
        _fsync_parent(target)
    # Leave custody until both publications succeed. Recovery recognizes only
    # the sealed before/after bytes; arbitrary external edits are not adopted.


def _publish_absent(source: Path, target: Path) -> None:
    if os.name == 'nt':
        # Windows rename refuses an existing destination, including on local
        # filesystems without hard links. POSIX rename would overwrite it.
        source.rename(target)
    else:
        os.link(source, target)


def cleanup_configuration(preimage: Path) -> None:
    """Remove only known publication custody after the update has reopened."""
    directory = preimage / 'configuration'
    claims = preimage.parent / 'configuration-claims'
    if not claims.exists():
        return
    if claims.is_symlink():
        raise ConfigError('the update configuration custody path is invalid')
    candidate = _read(directory / 'next.toml')
    for name in _FILES:
        allowed = {None, _read(directory / name), candidate}
        for path in (claims / name, claims / (name + '.next')):
            if _read(path) not in allowed:
                raise ConfigError(f'configuration custody changed; saved bytes remain at {path}')
    for path in claims.iterdir():
        if path.name not in {*_FILES, *(name + '.next' for name in _FILES)}:
            raise ConfigError('unexpected update configuration custody file')
        path.unlink()
    claims.rmdir()


def verify_configuration(preimage: Path) -> None:
    """Do not certify data built from a configuration changed during the build."""
    candidate = _read(preimage / 'configuration' / 'next.toml')
    home = authority_config_path().parent
    for name in _FILES:
        if _read(home / name) != candidate:
            raise ConfigError(f'{name} changed during update convergence; its bytes were preserved')
