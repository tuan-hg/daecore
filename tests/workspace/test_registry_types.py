"""Persisted registry schema is explicit and typed."""
import re

import pytest

from daecore.workspace.registry import (
    REGISTRY_VERSION,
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


def test_a_registry_file_and_no_registry_have_distinct_membership(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    assert registry_path() == tmp_path / 'workspaces.toml'
    assert load_registry().workspaces == load_registry_cached().workspaces == ()
    assert not registry_path().exists()

    (tmp_path / 'workspaces.toml').write_bytes(_ENTRY.encode())

    assert registry_path().exists()
    assert load_registry().get('ws').root_path == '/x'
    assert load_registry_cached() == load_registry()
