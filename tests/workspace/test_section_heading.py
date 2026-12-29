"""A move renews the comment that names a workspace's folder in daecore.toml, and never depends on it."""
import json

import pytest

from daecore.config import (
    authority_config_path,
    load_authority_document,
    recovery_copy_path,
)
from daecore.workspace import registry as registry_module
from daecore.workspace.identity import mint_workspace_id
from daecore.workspace.intake_settings import heading, with_workspace_section
from daecore.workspace.reattach import (
    plan_reattach,
    reattach_journal_path,
    recover_reattach,
    run_reattach,
)
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._helpers.workspace_registry import register_workspace


@pytest.fixture
def moving(tmp_path, monkeypatch):
    """Two workspaces as ``add`` writes them, and the plan that moves the first to a folder with another name."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    payload = b'schema_version = 2\n\n# my own line\n'
    for name in ('atlas', 'notes'):
        (tmp_path / name).mkdir()
        entry = WorkspaceEntry(mint_workspace_id(), name, str((tmp_path / name).resolve()))
        register_workspace(entry)
        payload = with_workspace_section(payload, entry, load_registry())
    authority_config_path().write_bytes(payload)
    recovery_copy_path().write_bytes(payload)
    (tmp_path / 'atlas').rename(tmp_path / 'maps')
    first = next(entry for entry in load_registry().workspaces if entry.display_name == 'atlas')
    return first, plan_reattach(load_registry(), first.workspace_id, tmp_path / 'maps')


def _expected(before: bytes, entry) -> bytes:
    moved, registry = load_registry().get(entry.workspace_id), load_registry()
    old, new = heading(entry, registry), heading(moved, registry)
    return before.replace(old[0].encode(), new[0].encode()).replace(old[1].encode() + b'\n', new[1].encode() + b'\n')


def test_a_move_names_the_new_folder_and_changes_no_setting(moving):
    entry, plan = moving
    before, meaning = authority_config_path().read_bytes(), load_authority_document()
    run_reattach(plan)

    after = authority_config_path().read_bytes()
    assert after == _expected(before, entry) != before and b'--workspace maps\n' in after
    assert recovery_copy_path().read_bytes() == after
    assert load_authority_document().raw == meaning.raw


def test_a_move_that_was_interrupted_renews_the_comment_when_it_finishes(moving, monkeypatch):
    entry, plan = moving
    before, save = authority_config_path().read_bytes(), registry_module.save_registry_unlocked

    def stop_after(registry):
        save(registry)
        raise RuntimeError('power loss')

    with monkeypatch.context() as patch:
        patch.setattr(registry_module, 'save_registry_unlocked', stop_after)
        with pytest.raises(RuntimeError, match='power loss'):
            run_reattach(plan)
    assert authority_config_path().read_bytes() == before and json.loads(reattach_journal_path().read_bytes())

    assert recover_reattach().status == 'pending'
    assert authority_config_path().read_bytes() == _expected(before, entry) != before


def test_a_settings_file_with_an_error_does_not_stop_a_move(moving):
    entry, plan = moving
    authority_config_path().write_bytes(b'not [ toml')
    run_reattach(plan)

    assert load_registry().get(entry.workspace_id).display_name == 'maps' and not reattach_journal_path().exists()
    assert authority_config_path().read_bytes() == b'not [ toml'


def test_settings_that_were_not_accepted_yet_keep_the_earlier_recovery_copy(moving):
    _, plan = moving
    recovery_copy_path().write_bytes(b'an earlier accepted copy')
    run_reattach(plan)
    assert recovery_copy_path().read_bytes() == b'an earlier accepted copy'
