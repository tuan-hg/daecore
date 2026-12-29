"""The writes of ``daecore.toml`` that change no workspace registration, under the same locks as those that do."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
from dataclasses import replace
from pathlib import Path

from daecore.workspace import registry as workspace_registry
from daecore.workspace.config_transaction import (
    configuration_change,
    configuration_writer_locks,
    read_if_present,
    require_no_journal,
    settle_earlier_change,
)
from daecore.workspace.section_text import SectionNotEditable

_CHANGED_MEANWHILE = 'daecore.toml changed while this command ran; run the command again'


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


def checked_settings(payload: bytes, edited: str, registry, source, stanza) -> bytes:
    """``edited`` as bytes, once it is proven to change this one section to ``stanza`` and nothing else."""
    from daecore.config import parse_authority_document, validate_authority_document

    result = edited.encode('utf-8')
    before = parse_authority_document(payload, source=source)
    try:
        after = parse_authority_document(result, source=source)
    except ValueError as exc:
        raise SectionNotEditable('its section is written in a form Daecore cannot extend') from exc
    if (after.stanzas != {**before.stanzas, stanza.workspace_id: stanza} or after.unknown_keys != before.unknown_keys
            or _without_section(after.raw, stanza.workspace_id) != _without_section(before.raw, stanza.workspace_id)):
        raise SectionNotEditable('its section is written in a form Daecore cannot extend')
    validate_authority_document(after, registry)
    return result


def _without_section(raw: dict, workspace_id: str) -> dict:
    return {**raw, 'workspace': {key: table for key, table in raw.get('workspace', {}).items() if key != workspace_id}}


def _extended(stanza, *, ignore: Sequence[str] = (), source=None):
    """The section's meaning with these lines added."""
    return replace(stanza, ignore_patterns=(*stanza.ignore_patterns, *ignore),
                   sources=(*stanza.sources, *([source] if source else [])))


def extend_section(workspace_id: str, reviewed_sha256: str, edit: Callable[[str], str], *, ignore=(), source=None) -> Path:
    """Save one workspace's section with the lines ``edit`` adds, and return the settings file.

    ``ignore`` and ``source`` are what those lines must mean. The file must still be the one the change was worked out
    from, and nothing else in it may change.
    """
    from daecore._atomic_file import publish_bytes
    from daecore.config import (
        authority_config_path,
        parse_authority_document,
        recovery_copy_path,
        update_recovery_copy,
    )
    from daecore.file_replace import PreimageChanged
    from daecore.workspace.intake_settings import settings_sha256

    with configuration_change(recover=True):
        active = authority_config_path()
        payload = read_if_present(active)
        if payload is None or settings_sha256(payload) != reviewed_sha256:
            raise ValueError(_CHANGED_MEANWHILE)
        stanza = parse_authority_document(payload, source=active).stanzas[workspace_id]
        saved = checked_settings(payload, edit(payload.decode('utf-8')), workspace_registry.load_registry(), active,
                                 _extended(stanza, ignore=ignore, source=source))
        try:
            publish_bytes(active, saved, replaces=reviewed_sha256)
        except PreimageChanged as exc:
            raise ValueError(_CHANGED_MEANWHILE) from exc
        # The settings are saved. Daecore renews this copy itself when it next reads them.
        with suppress(OSError):
            update_recovery_copy(saved, recovery_copy_path())
    return active


def renew_heading(before, after) -> None:
    """Name a moved workspace's new folder in the comment above its section. The caller holds the writer locks.

    The comment only helps a person who reads the file, so a move never fails or waits for it.
    """
    from daecore._atomic_file import publish_bytes
    from daecore.config import authority_config_path, parse_authority_document, recovery_copy_path
    from daecore.workspace.intake_settings import settings_sha256
    from daecore.workspace.section_text import with_heading

    with suppress(OSError, ValueError, KeyError):
        active = authority_config_path()
        payload = active.read_bytes()
        registry = workspace_registry.load_registry()
        text = payload.decode('utf-8')
        renewed = with_heading(text, before, after, registry)
        if renewed == text:
            return
        stanza = parse_authority_document(payload, source=active).stanzas[after.workspace_id]
        saved = checked_settings(payload, renewed, registry, active, stanza)
        accepted = read_if_present(recovery_copy_path()) == payload
        publish_bytes(active, saved, replaces=settings_sha256(payload))
        if accepted:
            publish_bytes(recovery_copy_path(), saved)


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


__all__ = ['accept_active_authority', 'checked_settings', 'extend_section', 'finish_unlisted_removal', 'provision_authority', 'renew_heading']
