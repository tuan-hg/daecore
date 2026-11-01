"""Persisted registry schema is explicit and typed."""
import re

import pytest

from daecore.workspace.registry import (
    REGISTRY_VERSION,
    RegistryRenameRequiredError,
    load_registry,
    load_registry_cached,
    registry_path,
)

_ENTRY = (
    f'registry_version = {REGISTRY_VERSION}\n'
    '[[workspaces]]\n'
    'workspace_id = "ws"\n'
    'root_path = "/x"\n'
    'source_ref = "ws@ws"\n'
)


@pytest.mark.parametrize(
    ('field', 'body'),
    [
        ('registry_version', ''),
        ('registry_version', f'registry_version = "{REGISTRY_VERSION}"\n'),
        ('registry_version', 'registry_version = true\n'),
        ('registry_version', f'registry_version = {REGISTRY_VERSION + 1}\n'),
        ('workspaces', f'registry_version = {REGISTRY_VERSION}\nworkspaces = "bad"\n'),
        ('workspaces[0]', f'registry_version = {REGISTRY_VERSION}\nworkspaces = [1]\n'),
        ('workspace_id', _ENTRY.replace('"ws"', '7')),
        ('workspace_id', _ENTRY.replace('"ws"', '""')),
        ('root_path', _ENTRY.replace('"/x"', '7')),
        ('root_path', _ENTRY.replace('"/x"', '""')),
        ('display_name', _ENTRY + 'display_name = 7\n'),
        ('git_remote', _ENTRY + 'git_remote = 7\n'),
        ('added_at', _ENTRY + 'added_at = 7\n'),
        ('disabled', _ENTRY + 'disabled = "false"\n'),
        ('source_ref', _ENTRY.replace('source_ref = "ws@ws"\n', '')),
        ('source_ref', _ENTRY.replace('"ws@ws"', '"ws@wrong"')),
        ('sources_origin', _ENTRY + 'sources_origin = "autodetect"\n'),
        ('extra', f'registry_version = {REGISTRY_VERSION}\nextra = true\n'),
    ],
)
def test_invalid_registry_values_are_not_coerced(tmp_path, monkeypatch, field, body):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    registry_path().write_text(body, encoding='utf-8')

    with pytest.raises(ValueError, match=re.escape(field)):
        load_registry()


def test_explicit_version_without_workspaces_is_valid(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    registry_path().write_text(
        f'registry_version = {REGISTRY_VERSION}\n', encoding='utf-8',
    )

    assert load_registry().workspaces == ()


@pytest.mark.parametrize('new_payload', [None, _ENTRY, 'registry_version = 3\n'])
def test_retired_registry_name_refuses_without_reading_either_file(tmp_path, monkeypatch, new_payload):
    import builtins
    import io

    from daecore import file_read

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    old = tmp_path / 'config.toml'
    new = tmp_path / 'workspaces.toml'
    old.write_bytes(_ENTRY.encode())
    if new_payload is not None:
        new.write_bytes(new_payload.encode())
    message = f'rename {old} to workspaces.toml with the daemon stopped'

    with monkeypatch.context() as reads:
        def refuse_open(*_a, **_k):
            pytest.fail('rename check must precede any content read')

        reads.setattr(builtins, 'open', refuse_open)
        reads.setattr(io, 'open', refuse_open)
        reads.setattr(file_read, 'open_shared_read', refuse_open)
        for read in (load_registry, load_registry_cached, registry_path):
            with pytest.raises(RegistryRenameRequiredError) as caught:
                read()
            assert str(caught.value) == message
    assert old.read_bytes() == _ENTRY.encode()
    assert (new.read_bytes() if new.exists() else None) == (
        new_payload.encode() if new_payload is not None else None
    )


def test_new_registry_name_and_no_registry_have_distinct_membership(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    assert registry_path() == tmp_path / 'workspaces.toml'
    assert load_registry().workspaces == load_registry_cached().workspaces == ()
    assert not registry_path().exists()

    (tmp_path / 'workspaces.toml').write_bytes(_ENTRY.encode())

    assert registry_path().exists()
    assert load_registry().get('ws').root_path == '/x'
    assert load_registry_cached() == load_registry()


@pytest.mark.parametrize('frozen', [False, True])
def test_a_retired_file_cannot_be_hidden_by_a_registry_snapshot(tmp_path, monkeypatch, frozen):
    from types import SimpleNamespace

    from daecore import read_posture

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    (tmp_path / 'workspaces.toml').write_bytes(_ENTRY.encode())
    cached = load_registry_cached()
    assert load_registry_cached() is cached
    (tmp_path / 'config.toml').write_bytes(b'')

    with read_posture.bind(SimpleNamespace(registry=cached) if frozen else None):
        with pytest.raises(RegistryRenameRequiredError, match='with the daemon stopped'):
            load_registry_cached()


def test_request_scoping_refuses_a_retired_file_instead_of_losing_the_workspace(tmp_path, monkeypatch):
    # Recall's workspace scope and a mutation's attribution both pass through
    # these adapters; reading an unrenamed registry as "no workspace" would
    # silently narrow recall to memory and leave new memories unattributed.
    from daecore.server.scoping import load_registry_or_none
    from daecore.workspace.registry import current_process_scope

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    (tmp_path / 'workspaces.toml').write_bytes(_ENTRY.encode())
    assert load_registry_or_none() is load_registry_cached()
    (tmp_path / 'config.toml').write_bytes(b'')

    for adapter in (load_registry_or_none, current_process_scope):
        with pytest.raises(RegistryRenameRequiredError, match='with the daemon stopped'):
            adapter()
