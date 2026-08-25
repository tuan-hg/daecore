"""Persisted registry schema is explicit and typed."""
import re

import pytest

from daecore.workspace.registry import load_registry, registry_path

_ENTRY = (
    'registry_version = 1\n'
    '[[workspaces]]\n'
    'workspace_id = "ws"\n'
    'root_path = "/x"\n'
)


@pytest.mark.parametrize(
    ('field', 'body'),
    [
        ('registry_version', ''),
        ('registry_version', 'registry_version = "1"\n'),
        ('registry_version', 'registry_version = true\n'),
        ('registry_version', 'registry_version = 2\n'),
        ('workspaces', 'registry_version = 1\nworkspaces = "bad"\n'),
        ('workspaces[0]', 'registry_version = 1\nworkspaces = [1]\n'),
        ('workspace_id', _ENTRY.replace('"ws"', '7')),
        ('workspace_id', _ENTRY.replace('"ws"', '""')),
        ('root_path', _ENTRY.replace('"/x"', '7')),
        ('root_path', _ENTRY.replace('"/x"', '""')),
        ('display_name', _ENTRY + 'display_name = 7\n'),
        ('git_remote', _ENTRY + 'git_remote = 7\n'),
        ('added_at', _ENTRY + 'added_at = 7\n'),
        ('disabled', _ENTRY + 'disabled = "false"\n'),
        ('sources_origin', _ENTRY + 'sources_origin = "autodetect"\n'),
        ('extra', 'registry_version = 1\nextra = true\n'),
    ],
)
def test_invalid_registry_values_are_not_coerced(tmp_path, monkeypatch, field, body):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    registry_path().write_text(body, encoding='utf-8')

    with pytest.raises(ValueError, match=re.escape(field)):
        load_registry()


def test_explicit_version_without_workspaces_is_valid(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    registry_path().write_text('registry_version = 1\n', encoding='utf-8')

    assert load_registry().workspaces == ()
