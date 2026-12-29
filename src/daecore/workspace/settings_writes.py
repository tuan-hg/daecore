"""The writes of ``daecore.toml`` that change no workspace registration, under the same locks as those that do."""
from __future__ import annotations

from daecore.workspace import registry as workspace_registry
from daecore.workspace.config_transaction import (
    configuration_change,
    configuration_writer_locks,
    read_if_present,
    require_no_journal,
    settle_earlier_change,
)


def accept_active_authority(setup_hash: str) -> bool:
    """Keep the settings file setup just applied as the last accepted copy.

    A daemon that later starts on an invalid file then falls back to what setup
    applied rather than to an older copy. A file that has since changed to
    other setup values, or become missing or invalid, is left to the observer
    and status. False means the copy could not be written.
    """
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        semantic_group_identities,
        update_recovery_copy,
        validate_authority_document,
    )

    try:
        with configuration_writer_locks():
            active = authority_config_path()
            try:
                payload = active.read_bytes()
                doc = parse_authority_document(payload, source=active)
                registry = workspace_registry.load_registry()
                validate_authority_document(doc, registry)
                applied = semantic_group_identities(doc, registry)['setup'] == setup_hash
            except (OSError, ValueError):
                return True
            if applied:
                update_recovery_copy(payload, recovery_copy_path())
    except (OSError, TimeoutError):
        return False
    return True


def provision_authority(payload: bytes) -> None:
    """Create the settings file of a fresh installation, validated against the registry. Existing authored bytes are
    never replaced."""
    from daecore._atomic_file import atomic_write_bytes
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        update_recovery_copy,
        validate_authority_document,
    )

    with configuration_change():
        settle_earlier_change('installing')
        active = authority_config_path()
        current = read_if_present(active)
        if current is None:
            validate_authority_document(parse_authority_document(payload, source=active),
                                        workspace_registry.load_registry())
            active.parent.mkdir(parents=True, exist_ok=True)
            if not atomic_write_bytes(active, payload):
                raise OSError(f'could not create {active}')
        elif current != payload:
            raise ValueError(
                'configuration authority changed after install approval'
            )
        update_recovery_copy(payload, recovery_copy_path())


def finish_unlisted_removal(workspace_id, *, expected_registry, preimage, postimage, before_publish) -> None:
    """Drop the settings section of a workspace the registry no longer names, after its corpus withdrawal commits.

    ``before_publish`` commits that withdrawal under the configuration locks. No journal is needed: whatever a crash
    leaves is still a leftover, and removing it again finishes.
    """
    from daecore._atomic_file import atomic_write_bytes
    from daecore.config import (
        AuthorityConfigError,
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        update_recovery_copy,
        validate_authority_document,
    )

    with configuration_change():
        require_no_journal()
        path, registry = authority_config_path(), workspace_registry.load_registry()
        if registry.get(workspace_id) is not None or registry != expected_registry or path.read_bytes() != preimage:
            raise ValueError('configuration changed after removal approval; review a new plan')
        before_publish()
        if postimage == preimage:
            return
        if not atomic_write_bytes(path, postimage):
            raise OSError(f'could not write {path}')
        try:
            validate_authority_document(parse_authority_document(postimage, source=path), registry)
        except AuthorityConfigError:
            return  # Another leftover's section keeps the file from loading, so it is no copy to fall back on.
        update_recovery_copy(postimage, recovery_copy_path())


__all__ = ['accept_active_authority', 'finish_unlisted_removal', 'provision_authority']
