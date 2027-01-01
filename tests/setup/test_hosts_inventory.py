"""The host inventory is the one declaration every setup surface reads.

`daecore.setup.hosts` names what `daecore setup` writes, what
`daecore uninstall` unwinds, and what drift tooling inspects. These tests
pin the declaration's own integrity — path shape, engine/removal agreement,
sentinel registration, template packaging, and user-scoped root resolution —
so a malformed row is caught in the inventory rather than as a mystery
failure three layers downstream.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from daecore.paths import (
    claude_config_home,
    claude_user_mcp_config_path,
    codex_config_home,
    copilot_config_home,
)
from daecore.sentinel.types import SentinelKey
from daecore.setup import template_root
from daecore.setup.hosts import (
    CONSTITUTION_SECTION,
    HOST_INTEGRATIONS,
    HOST_KEYS,
    MANAGED_INTEGRATIONS,
    host_integration,
)

_ARTIFACT_KINDS = {'markdown-section', 'json-patch', 'jsonc-patch', 'yaml-patch', 'toml-block', 'whole-file-js',
                   'skill-file'}

# Two spellings reach a sentinel into a template: the JSON patch `sentinel`
# field and the in-band `_daecore_owned` marker (JSON value, TOML comment, or
# JS comment). Both carry an `@<version>` suffix that the registry key omits.
_SENTINEL_FIELD_RE = re.compile(r'"sentinel"\s*:\s*"([^"@]+)@\d+"')
_OWNED_MARKER_RE = re.compile(r'_daecore_owned"?\s*:\s*"?([^"@\s]+)@\d+')
_PATCH_PATH_RE = re.compile(r'"path"\s*:\s*"([^"]+)"')


def _template_files() -> set[str]:
    root = template_root()
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob('*')
        if path.is_file()
    }


def _sentinels_in(text: str) -> set[str]:
    return set(_SENTINEL_FIELD_RE.findall(text)) | set(_OWNED_MARKER_RE.findall(text))


def _parsed(raw: str) -> SentinelKey:
    key = SentinelKey.parse(raw)
    assert key is not None, f'unparseable sentinel key: {raw!r}'
    return key


def test_host_keys_are_the_supported_integrations_in_order():
    assert HOST_KEYS == ('claude', 'grok', 'codex', 'copilot', 'opencode', 'antigravity', 'devin', 'hermes')
    assert tuple(entry.key for entry in HOST_INTEGRATIONS) == HOST_KEYS
    for key in HOST_KEYS:
        assert host_integration(key).key == key


def test_unknown_host_key_is_refused_by_name():
    with pytest.raises(ValueError, match='unknown host'):
        host_integration('agents_md')


def test_every_artifact_row_is_fully_declared_with_a_relative_posix_path():
    """A row with an absolute, escaping, or backslashed relpath would resolve
    outside its host root — the one thing the user-scope invariant forbids."""
    for integration in MANAGED_INTEGRATIONS:
        assert integration.title.strip()
        assert integration.summary.strip()
        assert integration.artifacts, integration.key
        for artifact in integration.artifacts:
            label = f'{integration.key}:{artifact.relpath}'
            assert artifact.relpath, label
            assert '\\' not in artifact.relpath, label
            assert not Path(artifact.relpath).is_absolute(), label
            assert not artifact.relpath.startswith('/'), label
            assert '..' not in artifact.relpath.split('/'), label
            assert artifact.kind in _ARTIFACT_KINDS, label
            assert artifact.rationale.strip(), label


def test_every_removal_spec_matches_the_engine_that_installed_it():
    """Uninstall unwinds the same row setup writes; a removal kind that does
    not match its artifact kind silently leaves the artifact installed."""
    for integration in MANAGED_INTEGRATIONS:
        for artifact in integration.artifacts:
            label = f'{integration.key}:{artifact.relpath}'
            removal = artifact.removal
            if artifact.kind == 'markdown-section':
                # A file the host created is never deleted with its section.
                assert removal.kind == ('markdown-remove-section-keep-file' if artifact.host_creates
                                        else 'markdown-remove-section'), label
                assert removal.md_section == CONSTITUTION_SECTION, label
            elif artifact.kind in {'json-patch', 'jsonc-patch', 'yaml-patch'}:
                assert removal.kind.startswith(artifact.kind.removesuffix('patch') + 'remove-by-'), label
                assert removal.sentinels, label
                assert removal.json_paths, label
                assert len(removal.sentinels) == len(removal.json_paths), label
            elif artifact.kind == 'toml-block':
                assert removal.kind == 'toml-remove-blocks', label
                assert removal.sentinels, label
            else:
                assert artifact.kind in {'whole-file-js', 'skill-file'}, label
                assert removal.kind == 'delete-file', label
                assert removal.sentinels, label


def test_every_template_referenced_by_a_row_ships_in_the_package():
    on_disk = _template_files()
    for integration in MANAGED_INTEGRATIONS:
        for artifact in integration.artifacts:
            assert artifact.template in on_disk, (
                f'{integration.key}:{artifact.relpath} names a missing template '
                f'{artifact.template!r}'
            )


def test_packaged_templates_carry_no_asset_no_row_installs():
    """An orphan template is a retired surface that still ships — the exact
    residue the host-integration rewrite had to sweep."""
    referenced = {
        artifact.template
        for integration in MANAGED_INTEGRATIONS
        for artifact in integration.artifacts
    }

    assert _template_files() == referenced


def test_every_removal_sentinel_names_a_key_a_template_installs():
    """The install templates own the sentinel keys; a removal spec naming a
    key no template installs is a removal aimed at nothing."""
    installed: set[SentinelKey] = set()
    removed: set[SentinelKey] = set()
    for integration in MANAGED_INTEGRATIONS:
        for artifact in integration.artifacts:
            template = template_root().joinpath(
                *artifact.template.split('/')
            ).read_text(encoding='utf-8')
            installed |= {_parsed(raw) for raw in _sentinels_in(template)}
            removed |= {
                _parsed(raw.split('@', 1)[0]) for raw in artifact.removal.sentinels
            }

    assert installed
    assert removed <= installed


def test_every_json_removal_path_is_one_its_template_patches():
    """Removal falls back to these paths when a host strips the ownership
    marker, so a row that drifts from its template strands the entry."""
    for integration in MANAGED_INTEGRATIONS:
        for artifact in integration.artifacts:
            if artifact.kind not in {'json-patch', 'jsonc-patch', 'yaml-patch'}:
                continue
            template = template_root().joinpath(
                *artifact.template.split('/')
            ).read_text(encoding='utf-8')
            assert set(artifact.removal.json_paths) <= set(_PATCH_PATH_RE.findall(template)), (
                f'{integration.key}:{artifact.relpath}'
            )


def test_every_installed_sentinel_is_removable_or_an_explicit_keep():
    """A template-installed sentinel outside its artifact's removal aim is
    content uninstall can never unwind. Coverage counts direct sentinel aims,
    the TOML engine's namespace expansion (one `mcp_servers.daecore` aim
    clears every child block), and the named keeps below — so a new owned
    surface without a removal path fails here, not as leftover wiring on a
    user's machine."""
    # `ensure-value` schema assertions stay on uninstall: removal cannot
    # prove the scalar is not now load-bearing for the user's own entries.
    keeps = {'cursor.hooks.schema'}
    for integration in MANAGED_INTEGRATIONS:
        for artifact in integration.artifacts:
            label = f'{integration.key}:{artifact.relpath}'
            template = template_root().joinpath(
                *artifact.template.split('/')
            ).read_text(encoding='utf-8')
            removal = artifact.removal
            aimed = {raw.split('@', 1)[0] for raw in removal.sentinels}
            prefixes = (
                tuple(f'{aim}.' for aim in aimed)
                if removal.kind == 'toml-remove-blocks' else ()
            )
            for key in _sentinels_in(template):
                covered = (
                    key in aimed
                    or key in keeps
                    or any(key.startswith(prefix) for prefix in prefixes)
                )
                assert covered, f'{label} installs unremovable sentinel {key}'


def test_host_roots_relocate_wholly_with_the_user_environment(
    tmp_path, monkeypatch,
):
    """Every managed target is user-scoped and follows its host authority."""
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('APPDATA', str(tmp_path / 'appdata-elsewhere'))
    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'codex-elsewhere'))
    monkeypatch.setenv('COPILOT_HOME', str(tmp_path / 'copilot-elsewhere'))
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'hermes-elsewhere'))
    # The connection file for programs sits beside the relay, which these select on Windows and Linux.
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path / 'local-elsewhere'))
    monkeypatch.setenv('XDG_DATA_HOME', str(tmp_path / 'data-elsewhere'))

    targets = [
        target
        for integration in MANAGED_INTEGRATIONS
        for artifact in integration.artifacts
        for target in integration.artifact_paths(artifact)
    ]

    # Every row, Copilot's own skill copy for its relocated home included.
    # Hermes's skill copy waits for a Hermes that has created its own files.
    assert len(targets) == 36
    for target in targets:
        assert target.is_relative_to(tmp_path), target


@pytest.mark.parametrize('relocated', [False, True])
def test_each_managed_file_belongs_to_exactly_one_artifact_row(tmp_path, monkeypatch, relocated):
    """Setup prunes, and uninstall removes, every Daecore-owned entry in a
    managed file, so a file two rows shared would lose one row's content to
    the other's write."""
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    for name, folder in (('CODEX_HOME', 'codex'), ('COPILOT_HOME', 'copilot'), ('CLAUDE_CONFIG_DIR', 'claude')):
        if relocated:
            monkeypatch.setenv(name, str(tmp_path / folder))
        else:
            monkeypatch.delenv(name, raising=False)

    owners: dict[Path, list[str]] = {}
    for integration in MANAGED_INTEGRATIONS:
        for artifact in integration.artifacts:
            for target in integration.artifact_paths(artifact):
                owners.setdefault(target, []).append(f'{integration.key}:{artifact.relpath}')

    assert {target: rows for target, rows in owners.items() if len(rows) > 1} == {}


def test_host_roots_follow_their_documented_env_overrides(
    tmp_path, monkeypatch,
):
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.delenv('CODEX_HOME', raising=False)
    monkeypatch.delenv('COPILOT_HOME', raising=False)
    monkeypatch.delenv('CLAUDE_CONFIG_DIR', raising=False)

    assert host_integration('claude').root() == home / '.claude'
    assert claude_user_mcp_config_path() == home / '.claude.json'
    assert host_integration('codex').root() == home / '.codex'
    assert host_integration('copilot').root() == home / '.copilot'

    monkeypatch.setenv('CODEX_HOME', str(tmp_path / 'custom-codex'))
    monkeypatch.setenv('COPILOT_HOME', str(tmp_path / 'custom-copilot'))
    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'custom-claude'))

    assert host_integration('claude').root() == claude_config_home()
    assert host_integration('claude').root() == tmp_path / 'custom-claude'
    assert claude_user_mcp_config_path() == (
        tmp_path / 'custom-claude' / '.claude.json'
    )
    assert host_integration('codex').root() == codex_config_home()
    assert host_integration('codex').root() == tmp_path / 'custom-codex'
    assert host_integration('copilot').root() == copilot_config_home()
    assert host_integration('copilot').root() == tmp_path / 'custom-copilot'


def test_copilot_mcp_mirrors_to_the_agent_host_default_when_cli_home_moves(
    tmp_path, monkeypatch,
):
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('COPILOT_HOME', str(tmp_path / 'custom-copilot'))
    integration = host_integration('copilot')
    artifact = next(
        item for item in integration.artifacts
        if item.relpath == 'mcp-config.json'
    )

    assert integration.artifact_paths(artifact) == (
        tmp_path / 'custom-copilot' / 'mcp-config.json',
        home / '.copilot' / 'mcp-config.json',
    )


@pytest.mark.parametrize('override', [None, 'custom-copilot', 'home/.copilot'])
def test_copilot_gets_its_own_skill_copy_whenever_copilot_home_is_set(tmp_path, monkeypatch, override):
    """Copilot documents that setting COPILOT_HOME stops it reading
    ~/.agents/skills, with no exception for the default home, so Copilot's
    own copy follows the override; without one it reads the shared copy."""
    home = tmp_path / 'home'
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    if override is None:
        monkeypatch.delenv('COPILOT_HOME', raising=False)
    else:
        monkeypatch.setenv('COPILOT_HOME', str(tmp_path / override))
    copilot = host_integration('copilot')

    skills = [
        target
        for artifact in copilot.artifacts if artifact.kind == 'skill-file'
        for target in copilot.artifact_paths(artifact)
    ]
    assert skills == ([] if override is None else [
        tmp_path / override / 'skills' / 'daecore-management' / relative
        for relative in ('SKILL.md', 'references/connect-any-host.md', 'references/maintain.md', 'references/diagnose.md')
    ])


@pytest.mark.parametrize(('host', 'environment'), [
    ('claude', 'CLAUDE_CONFIG_DIR'),
    ('codex', 'CODEX_HOME'),
    ('copilot', 'COPILOT_HOME'),
])
def test_relative_host_home_cannot_turn_setup_into_a_project_tree_write(
    host, environment, tmp_path, monkeypatch,
):
    monkeypatch.setenv('HOME', str(tmp_path / 'home'))
    monkeypatch.setenv('USERPROFILE', str(tmp_path / 'home'))
    monkeypatch.setenv(environment, 'relative-host-home')
    integration = host_integration(host)

    with pytest.raises(ValueError, match='must be absolute'):
        integration.artifact_paths(integration.artifacts[0])


def test_detection_probes_read_each_host_root_and_never_write(
    tmp_path, monkeypatch,
):
    """Detection only default-enables the picker, so it must be a pure read:
    a probe that created its own root would make every host self-detecting."""
    from daecore.setup.detection import detect_all

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    monkeypatch.setenv('USERPROFILE', str(home))
    monkeypatch.setenv('CODEX_HOME', str(home / '.codex'))
    monkeypatch.setenv('COPILOT_HOME', str(home / '.copilot'))

    empty = detect_all()

    assert set(empty) == set(HOST_KEYS)
    assert not any(signal.detected for signal in empty.values())
    assert {signal.note for signal in empty.values()} == {'No settings found'}
    assert list(home.iterdir()) == []

    (home / '.claude.json').write_text('{}', encoding='utf-8')
    (home / '.cursor').mkdir()
    (home / '.codex').mkdir()
    (home / '.copilot').mkdir()
    (home / '.config' / 'opencode').mkdir(parents=True)
    (home / '.config' / 'opencode' / 'opencode.json').write_text('{}')
    (home / '.gemini' / 'antigravity-cli').mkdir(parents=True)
    host_integration('devin').root().mkdir(parents=True)
    (host_integration('devin').root() / 'config.json').write_text('{}')
    host_integration('hermes').root().mkdir(parents=True)
    (host_integration('hermes').root() / 'config.yaml').write_text('{}')

    populated = detect_all()

    assert {key for key, signal in populated.items() if signal.detected} == set(HOST_KEYS)
    assert {signal.note for signal in populated.values()} == {'Settings found'}
    assert all(signal.host == key for key, signal in populated.items())


def test_settings_that_cannot_be_read_are_not_reported_as_missing(monkeypatch):
    from daecore import file_probe
    from daecore.setup.detection import detect_all

    def refused(_path):
        raise PermissionError('access is denied')

    monkeypatch.setattr(file_probe, 'path_is_dir', refused)
    signal = detect_all()['grok']
    assert (signal.detected, signal.note) == (False, 'Settings could not be read: access is denied')


def test_host_sandboxes_are_local_principals_recognised_only_for_managed_hosts():
    """A host's sandbox account is inventory data: declared once, bare of
    any authority prefix, and selected by management rather than detection,
    so a present-but-unmanaged Codex keeps reading as an unknown trustee."""
    from daecore.setup.hosts import host_sandboxes

    declared = {
        entry.key: entry.sandboxes for entry in HOST_INTEGRATIONS if entry.sandboxes
    }
    assert set(declared) == {'codex'}
    for sandbox in declared['codex']:
        assert sandbox.principal and '\\' not in sandbox.principal
        assert sandbox.label and sandbox.platform == 'nt'
    assert {sandbox.principal for sandbox in declared['codex']} == {'CodexSandboxUsers'}

    assert host_sandboxes(['codex'], platform='nt') == declared['codex']
    assert host_sandboxes(['codex', 'claude'], platform='nt') == declared['codex']
    assert host_sandboxes(['claude', 'grok', 'copilot'], platform='nt') == ()
    assert host_sandboxes(['codex'], platform='posix') == ()
    assert host_sandboxes([], platform='nt') == ()


def test_shared_skill_is_not_evidence_that_claude_is_present(tmp_path, monkeypatch):
    from daecore.setup.detection import detect_all

    monkeypatch.setenv('CLAUDE_CONFIG_DIR', str(tmp_path / 'claude'))
    skill = tmp_path / 'claude' / 'skills' / 'daecore-management'
    skill.mkdir(parents=True)
    (skill / 'SKILL.md').write_text('installed by Daecore')
    assert not detect_all()['claude'].detected
    (skill.parent / 'another-skill').mkdir()
    assert detect_all()['claude'].detected
