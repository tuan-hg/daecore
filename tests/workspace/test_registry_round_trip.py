"""Saving a registry and loading it back has to produce the same value."""
import os

import pytest

from daecore.workspace.registry import (  # noqa: F401
    Registry,
    WorkspaceEntry,
    load_registry,
    load_registry_cached,
    registry_path,
)
from tests._helpers.workspace_registry import save_registry


def _entry(pid="ws-aaa", name="repo-a", root=None, **kw):
    return WorkspaceEntry(
        workspace_id=pid,
        display_name=name,
        root_path=root or os.sep.join(("C:", "projects", "repo-a")),
        **kw,
    )


@pytest.mark.parametrize('value', ['repo\n#[injected]', 'repo\rname', 'repo\x00\x01\x08\x0b\x0c\x1b\x7f', 'café 😀 "quoted" \\ path'])
def test_workspace_metadata_controls_roundtrip_as_data(tmp_path, value):
    entry = _entry(name=value, root=str(tmp_path / 'source'), git_remote=value)
    registry = Registry(workspaces=(entry,))
    save_registry(registry)
    assert load_registry() == registry


def test_invalid_serialized_registry_cannot_replace_valid_state(monkeypatch):
    import json

    original = Registry(workspaces=(_entry(),))
    save_registry(original)
    before = registry_path().read_bytes()
    dumps = json.dumps
    monkeypatch.setattr(json, 'dumps', lambda value, *args, **kwargs:
                        '"broken\nstring"' if value == 'repo-a' else dumps(value, *args, **kwargs))
    with pytest.raises(ValueError):
        save_registry(original)
    assert registry_path().read_bytes() == before


def test_multiline_evidence_selector_stays_inside_its_authority_comment(tmp_path):
    import tomllib
    from types import SimpleNamespace

    from daecore.workspace.intake import preview_workspace_intake

    entry = _entry(name='repo\n#[injected]\r\x1b', root=str(tmp_path / 'source'))
    rendered = preview_workspace_intake(
        entry, declared_config=SimpleNamespace(sources=(), discovery=None),
        registry=Registry(workspaces=(entry,)), ignore_patterns=(),
    ).payload.decode('utf-8')
    payload = tomllib.loads(rendered)
    assert set(payload['workspace']) == {entry.workspace_id}
    assert f'# Evidence: daecore sources --workspace {entry.workspace_id}' in rendered
    assert '\x1b' not in rendered and '\r' not in rendered


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    return tmp_path


def test_a_saved_registry_loads_back_as_the_same_value(tmp_path, monkeypatch):
    """The whole point of a typed registry: the round trip is an identity.

    Every install and intake guard asks whether the registry changed since a
    plan was approved by comparing an in-memory projection against a fresh
    load. When the two forms disagree about anything — the slash a Windows
    path is spelled with, the order membership is written in — that comparison
    reports a change on a registry nobody touched, and `daecore setup`
    refuses its own refresh step on a first install.
    """
    from daecore.workspace.registry import Registry, WorkspaceEntry
    from tests._helpers.workspace_registry import save_registry

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    projected = Registry(
        workspaces=(
            WorkspaceEntry(
                workspace_id='ws-zulu',
                display_name='zulu',
                root_path=r'C:\projects\zulu',
                added_at='2026-08-20T00:00:00Z',
            ),
            WorkspaceEntry(
                workspace_id='ws-alpha',
                display_name='alpha',
                root_path='/srv/alpha',
                added_at='2026-08-20T00:00:01Z',
            ),
        ),
    )

    save_registry(projected)

    assert load_registry() == projected


def test_internal_registration_rejects_an_alias_of_an_owned_root(tmp_path):
    from tests._helpers.workspace_registry import register_workspace

    root = tmp_path / 'source'
    root.mkdir()
    first = _entry(root=str(root))
    register_workspace(first)
    alias = root / '..' / root.name
    with pytest.raises(ValueError, match='belongs to both'):
        register_workspace(_entry(pid='ws-bbb', name='other', root=str(alias)))
    assert load_registry().workspaces == (first,)


def test_cached_registry_identity_includes_the_home_path(tmp_path, monkeypatch):
    first_home = tmp_path / 'first'
    second_home = tmp_path / 'other'
    timestamp_ns = 1_700_000_000_000_000_000

    monkeypatch.setenv('DAECORE_HOME', str(first_home))
    save_registry(Registry(workspaces=(_entry(pid='ws-aaa'),)))
    os.utime(registry_path(), ns=(timestamp_ns, timestamp_ns))
    assert load_registry_cached().get('ws-aaa') is not None

    monkeypatch.setenv('DAECORE_HOME', str(second_home))
    save_registry(Registry(workspaces=(_entry(pid='ws-bbb'),)))
    os.utime(registry_path(), ns=(timestamp_ns, timestamp_ns))

    loaded = load_registry_cached()
    assert loaded.get('ws-bbb') is not None
    assert loaded.get('ws-aaa') is None


def test_manual_filename_rename_preserves_membership_settings_and_build_identity(tmp_path):
    from daecore.config import (
        config_from_authority,
        load_authority,
        load_daemon_config,
        parse_authority_document,
        semantic_group_identities,
    )

    entries = tuple(
        WorkspaceEntry(workspace_id=f'ws-{name}', display_name=name,
                       root_path=(tmp_path / name).as_posix(), source_ref=f'{name}@{name}')
        for name in ('alpha', 'beta')
    )
    expected = Registry(workspaces=entries)
    payload = 'registry_version = 3\n' + ''.join(
        f'\n[[workspaces]]\nworkspace_id = "{entry.workspace_id}"\n'
        f'display_name = "{entry.display_name}"\nroot_path = "{entry.root_path}"\n'
        f'source_ref = "{entry.source_ref}"\n'
        for entry in entries
    )
    settings = b'schema_version = 2\n[workspace.ws-alpha]\n[workspace.ws-beta]\n'
    for name in ('daecore.toml', 'daecore.toml.last-valid'):
        (tmp_path / name).write_bytes(settings)
    document = parse_authority_document(settings, source=tmp_path / 'daecore.toml')
    before = config_from_authority(document, tmp_path, registry=expected)
    identities = semantic_group_identities(document)
    old = tmp_path / 'config.toml'
    old.write_bytes(payload.encode())

    old.rename(tmp_path / 'workspaces.toml')

    assert not old.exists()
    assert registry_path().read_bytes() == payload.encode()
    assert load_registry() == expected
    assert load_registry().signature() == expected.signature()
    assert load_daemon_config().registry_signature == before.registry_signature
    assert semantic_group_identities(load_authority('exact')) == identities
    for name in ('daecore.toml', 'daecore.toml.last-valid'):
        assert (tmp_path / name).read_bytes() == settings


@pytest.mark.skipif(
    os.sep != '/', reason='backslash is a filename character only on POSIX',
)
def test_a_posix_backslash_filename_survives_the_round_trip(
    tmp_path, monkeypatch,
):
    # Where a backslash is not a separator it is an ordinary filename
    # character; rewriting it (as the emitter once did) corrupts the
    # path, and TOML escaping it round-trips exactly.
    from daecore.workspace.registry import Registry, load_registry
    from tests._helpers.workspace_registry import save_registry

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    odd = _entry(root='/srv/odd\\name')
    assert odd.root_path == '/srv/odd\\name'

    save_registry(Registry(workspaces=(odd,)))

    assert load_registry().workspaces[0].root_path == '/srv/odd\\name'


def test_a_native_root_is_held_in_the_form_it_is_stored_in(tmp_path, monkeypatch):
    """Whatever this platform calls a separator is stored as a slash."""
    import os

    from daecore.workspace.registry import WorkspaceEntry

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    entry = WorkspaceEntry(
        workspace_id='ws',
        display_name='ws',
        root_path=os.sep.join(('C:', 'projects', 'ws')),
    )

    assert entry.root_path == 'C:/projects/ws'


def test_a_root_path_is_never_invented_for_an_entry_that_has_none():
    """An empty root must stay empty, not become the working directory.

    ``Path('')`` normalizes to ``'.'``, so running an empty value through path
    normalization would hand every consumer a real directory the operator never
    named -- whichever one the process happens to be sitting in.
    """
    from daecore.workspace.registry import WorkspaceEntry

    entry = WorkspaceEntry(
        workspace_id='ws-empty', display_name='empty', root_path='',
    )

    assert entry.root_path == ''


class TestSignature:
    def test_membership_signature_has_a_fixed_golden_vector(self):
        # A lower-case root: the signature folds letter case only where the file system does.
        registry = Registry(workspaces=(_entry(pid='ws-aaa', root=os.sep.join(('c:', 'projects', 'repo-a'))),))

        assert registry.signature() == '9ff27995f5a9ccca'

    def test_file_schema_version_does_not_rekey_membership(self):
        entry = _entry(pid='ws-aaa')

        assert Registry(workspaces=(entry,), registry_version=1).signature() == (
            Registry(workspaces=(entry,), registry_version=999).signature()
        )

    def test_membership_change_flips_signature(self):
        save_registry(Registry(workspaces=(_entry(pid="ws-aaa"),)))
        sig1 = load_registry().signature()
        save_registry(Registry(workspaces=(
            _entry(pid="ws-aaa"), _entry(pid="ws-bbb", root=os.sep.join(("C:", "p", "b"))),
        )))
        sig2 = load_registry().signature()
        assert sig1 != sig2

    def test_stable_for_same_membership_any_order(self):
        a, b = _entry(pid="ws-aaa"), _entry(pid="ws-bbb", root=os.sep.join(("C:", "p", "b")))
        s1 = Registry(workspaces=(a, b)).signature()
        s2 = Registry(workspaces=(b, a)).signature()
        assert s1 == s2
