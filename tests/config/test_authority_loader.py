"""Loader resolution under the single configuration authority.

``load_config()`` with no explicit path reads ``<home>/daecore.toml``
— never a repository-local file. A fresh home (no registry, no
index, no store) falls back to the packaged configuration template so tests and
first-run flows work; an established installation with a missing authority
file fails closed. The global staleness fold derives from per-workspace
policy hashes, and ``index_signature`` hashes the policy carried on the
config rather than reading ``.daecoreignore`` from disk.
"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest

from daecore.config import (
    AuthorityConfigError,
    AuthorityMissingError,
    Config,
    load_authority,
    load_config,
    registry_signature,
)
from daecore.workspace.identity import mint_workspace_source_ref
from daecore.workspace.registry import REGISTRY_VERSION, load_registry
from tests._authority_fixtures import write_authority
from tests._config_factory import load_test_config


def _registry_file(home: Path, *ids_and_roots: tuple[str, str]) -> None:
    lines = [f'registry_version = {REGISTRY_VERSION}', '']
    for ws_id, root in ids_and_roots:
        lines += [
            '[[workspaces]]',
            f'workspace_id = "{ws_id}"',
            f'display_name = "{ws_id}"',
            f'root_path = "{root}"',
            'added_at = "2026-01-01T00:00:00Z"',
            f'source_ref = "{mint_workspace_source_ref(ws_id, ws_id)}"',
            '',
        ]
    (home / 'workspaces.toml').write_text('\n'.join(lines), encoding='utf-8')


def test_bare_load_reads_the_authority_file(_isolate_config_env) -> None:
    home = _isolate_config_env
    write_authority(home, top_level='[daemon]\nkeep_running = true')
    cfg = load_config()
    assert cfg.config_path == home / 'daecore.toml'
    assert cfg.sources == ()
    assert cfg.daemon.keep_running is True
    assert cfg.is_global is True


@pytest.mark.parametrize(
    'table',
    (
        '[embedder]\nlora_dir = "models/embedder"',
        '[reranker]\nlora_dir = "models/reranker"',
        '[embedder]\nmodel = "someone/else"',
        '[reranker]\nmodel = "someone/else"',
        '[embedder]\nmodel = "daecore/embeddinggemma-300m-memory-ft-v2"',
        '[reranker]\nmodel = "daecore/ettin-150m-memory-reranker-ft-v1"',
        '[fusion]\nmode = "rrf"',
        '[induce]\nenabled = true',
        '[recall.cross_workspace]\ndefault = "active"',
    ),
)
def test_model_selection_is_release_managed(_isolate_config_env, table) -> None:
    from daecore.config import DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL, load_authority_document

    home = _isolate_config_env
    write_authority(home, top_level=table)

    cfg = load_config()

    assert (cfg.embedder_model, cfg.reranker_model) == (DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL)
    assert load_authority_document().unknown_keys == (table.split(']')[0].lstrip('[').split('.')[0],)


def test_workspace_authority_cache_is_scoped_to_the_home_path(
    tmp_path, monkeypatch,
) -> None:
    from daecore.retrieval import workspace_resolution

    first_home = tmp_path / 'first'
    second_home = tmp_path / 'other'
    first_home.mkdir()
    second_home.mkdir()
    first = write_authority(first_home, global_ignore=('a/',))
    second = write_authority(second_home, global_ignore=('b/',))
    fixed_ns = 1_700_000_000_000_000_000
    os.utime(first, ns=(fixed_ns, fixed_ns))
    os.utime(second, ns=(fixed_ns, fixed_ns))
    assert first.stat().st_size == second.stat().st_size

    with workspace_resolution._AUTHORITY_MEMO_LOCK:
        workspace_resolution._AUTHORITY_MEMO.update(identity=None, doc=None)
    monkeypatch.setenv('DAECORE_HOME', str(first_home))
    assert workspace_resolution._cached_authority_document().global_ignore_patterns == (
        'a/',
    )
    monkeypatch.setenv('DAECORE_HOME', str(second_home))
    assert workspace_resolution._cached_authority_document().global_ignore_patterns == (
        'b/',
    )


def test_workspace_authority_cache_detects_same_size_timestamp_preserved_edit(
    tmp_path, monkeypatch,
) -> None:
    from daecore.retrieval import workspace_resolution

    config_home = tmp_path / 'home'
    config_home.mkdir()
    path = write_authority(config_home, global_ignore=('a/',))
    fixed_ns = 1_700_000_000_000_000_000
    os.utime(path, ns=(fixed_ns, fixed_ns))
    original_size = path.stat().st_size
    monkeypatch.setenv('DAECORE_HOME', str(config_home))
    with workspace_resolution._AUTHORITY_MEMO_LOCK:
        workspace_resolution._AUTHORITY_MEMO.update(identity=None, doc=None)

    assert workspace_resolution._cached_authority_document().global_ignore_patterns == (
        'a/',
    )
    payload = path.read_text(encoding='utf-8').replace('"a/"', '"b/"')
    path.write_text(payload, encoding='utf-8')
    os.utime(path, ns=(fixed_ns, fixed_ns))
    assert path.stat().st_size == original_size

    assert workspace_resolution._cached_authority_document().global_ignore_patterns == (
        'b/',
    )


def test_fresh_home_falls_back_to_packaged_template(_isolate_config_env) -> None:
    cfg = load_config()
    assert cfg.sources == ()
    assert cfg.config_path is None
    # The template's noise defaults ride along as the global ignore layer.
    assert 'node_modules/' in cfg.ignore_patterns


def test_install_loader_rejects_an_old_authority(_isolate_config_env) -> None:
    home = _isolate_config_env
    (home / 'daecore.toml').write_text(
        'schema_version = 1\n', encoding='utf-8',
    )

    with pytest.raises(AuthorityConfigError, match='does not read or migrate'):
        load_authority('install')


def test_install_approves_the_template_until_a_workspace_is_registered(
    _isolate_config_env,
) -> None:
    # Established state without a registered workspace: ordinary commands fail
    # closed, while install may still approve the packaged template in memory.
    home = _isolate_config_env
    (home / 'daecore.toml.last-valid').write_text(
        'schema_version = 2\n', encoding='utf-8',
    )

    with pytest.raises(AuthorityMissingError):
        load_authority('ordinary')
    assert load_authority('install').path is None


def test_install_fails_closed_once_a_workspace_is_registered(
    _isolate_config_env,
) -> None:
    home = _isolate_config_env
    _registry_file(home, ('ws-alpha', 'C:/repos/alpha'))

    with pytest.raises(AuthorityMissingError):
        load_authority('install')


def test_load_authority_refuses_an_unknown_purpose(_isolate_config_env) -> None:
    with pytest.raises(ValueError, match='unknown authority purpose'):
        load_authority('serving')


def test_established_home_with_missing_authority_fails_closed(
    _isolate_config_env,
) -> None:
    home = _isolate_config_env
    _registry_file(home, ('ws-alpha', 'C:/repos/alpha'))
    with pytest.raises(AuthorityMissingError):
        load_config()


def test_recovery_copy_marks_missing_authority_as_established(
    _isolate_config_env,
) -> None:
    home = _isolate_config_env
    (home / 'daecore.toml.last-valid').write_text(
        'schema_version = 2\n', encoding='utf-8',
    )

    with pytest.raises(AuthorityMissingError, match='last-valid'):
        load_config()


def _accept(home: Path, top_level: str) -> None:
    """Write a valid settings file and keep it as the last accepted copy."""
    write_authority(home, top_level=top_level)
    (home / 'daecore.toml.last-valid').write_bytes((home / 'daecore.toml').read_bytes())


@pytest.mark.parametrize('broken', [
    '[query_log]\nenabled = "false"',
    '[updates]\ncheck = 0',
    '[resources]\ngpu_reserve_mb = -1',
])
def test_invalid_process_settings_keep_every_accepted_choice(_isolate_config_env, broken):
    home = _isolate_config_env
    _accept(home, '[query_log]\nenabled = false\n[updates]\ncheck = false\n'
                  '[resources]\ngpu_reserve_mb = 384')
    accepted = (home / 'daecore.toml.last-valid').read_bytes()
    write_authority(home, top_level=broken)
    active = (home / 'daecore.toml').read_bytes()

    config = load_config()

    assert (config.query_log.enabled, config.updates.check, config.resources.gpu_reserve_mb) == (False, False, 384)
    assert (home / 'daecore.toml.last-valid').read_bytes() == accepted
    assert (home / 'daecore.toml').read_bytes() == active


def test_ordinary_load_sees_new_settings_without_changing_the_pinned_daemon(_isolate_config_env, monkeypatch):
    from daecore.config import load_daemon_config, pin_daemon_config, semantic_group_identities

    home = _isolate_config_env
    _accept(home, '')
    boot = load_config()
    before = semantic_group_identities(load_authority('ordinary'))
    pin_daemon_config(boot)
    write_authority(home, top_level='[query_log]\nenabled = false\n[updates]\ncheck = false\n'
                                   '[resources]\ngpu_reserve_mb = 384')
    monkeypatch.setenv('DAECORE_QUERY_LOG', '1')
    monkeypatch.setenv('DAECORE_UPDATE_CHECK', '1')
    monkeypatch.setenv('DAECORE_VRAM_RESERVE_MB', '999')

    current = load_config()
    after = semantic_group_identities(load_authority('ordinary'))

    assert (current.query_log.enabled, current.updates.check, current.resources.gpu_reserve_mb) == (False, False, 384)
    assert load_daemon_config() is boot
    assert (boot.query_log.enabled, boot.updates.check, boot.resources.gpu_reserve_mb) == (True, True, 0)
    assert current.registry_signature == boot.registry_signature
    assert current.index_signature() == boot.index_signature()
    assert after['process_stable'] != before['process_stable']
    assert {k: v for k, v in before.items() if k != 'process_stable'} == {
        k: v for k, v in after.items() if k != 'process_stable'
    }
    pin_daemon_config(current)
    assert load_daemon_config() is current


@pytest.mark.parametrize('broken', [
    'this is [not toml',
    '[daemon]\nkeep_running = "yes"',
    '[query_log]\nenabled = "false"',
    '[updates]\ncheck = 0',
    '[resources]\ngpu_reserve_mb = -1',
    '[resources]\ngpu_reserve_mb = true',
    '[resources]\ngpu_reserve_mb = 1.5',
    '[daemon]\nkeep_runing = true',
    '[setup.codex]\napproval_mode = "sometimes"',
    '[posture]\ntrusted_principals = [" "]',
])
def test_an_invalid_settings_file_keeps_the_last_accepted_settings(
    _isolate_config_env, broken,
) -> None:
    home = _isolate_config_env
    _accept(home, '[daemon]\nkeep_running = true')
    write_authority(home, top_level=broken)

    cfg = load_config()

    # A default would turn keep_running off; the last accepted copy keeps it,
    # read under the active file's name.
    assert cfg.daemon.keep_running is True
    assert cfg.config_path == home / 'daecore.toml'
    with pytest.raises(AuthorityConfigError, match='daecore.toml: '):
        load_authority('exact')


@pytest.mark.parametrize('copy', [
    None,
    'schema_version = 2\nthis is [not toml',
    'schema_version = 2\n[workspace."ws-alpha"]\n',
])
def test_without_a_usable_copy_the_active_error_is_raised(
    _isolate_config_env, copy,
) -> None:
    home = _isolate_config_env
    if copy is not None:
        (home / 'daecore.toml.last-valid').write_text(copy, encoding='utf-8')
    write_authority(home, top_level='[daemon]\nkeep_runing = true')

    with pytest.raises(AuthorityConfigError, match='did you mean daemon.keep_running') as caught:
        load_config()
    assert 'last-valid' not in str(caught.value)


def test_a_stanza_that_no_longer_matches_the_registry_keeps_the_copy(_isolate_config_env) -> None:
    home = _isolate_config_env
    _registry_file(home, ('ws-alpha', 'C:/repos/alpha'))
    write_authority(home, workspace_ids=('ws-alpha',), top_level='[daemon]\nkeep_running = true')
    (home / 'daecore.toml.last-valid').write_bytes((home / 'daecore.toml').read_bytes())
    # A hand edit renames the registered stanza.
    write_authority(home, workspace_ids=('ws-beta',), top_level='[daemon]\nkeep_running = true')

    assert set(load_authority('ordinary').stanzas) == {'ws-alpha'}
    assert load_config().daemon.keep_running is True
    with pytest.raises(AuthorityConfigError, match='ws-alpha'):
        load_authority('exact')


@pytest.mark.parametrize('active', ['', 'this is [not toml'])
def test_a_damaged_registry_is_never_blamed_on_the_settings_file(_isolate_config_env, active) -> None:
    home = _isolate_config_env
    _accept(home, '')
    write_authority(home, top_level=active)
    (home / 'workspaces.toml').write_text('registry_version = [', encoding='utf-8')

    with pytest.raises(ValueError, match='registry') as caught:
        load_config()
    assert not isinstance(caught.value, AuthorityConfigError)


def test_install_reads_the_active_file_despite_a_valid_copy(_isolate_config_env) -> None:
    home = _isolate_config_env
    _accept(home, '')
    write_authority(home, top_level='this is [not toml')

    with pytest.raises(AuthorityConfigError, match='invalid TOML'):
        load_authority('install')


def test_install_refuses_an_invalid_approval_mode_at_parse_time(_isolate_config_env) -> None:
    home = _isolate_config_env
    _accept(home, '[setup.codex]\napproval_mode = "auto"')
    write_authority(home, top_level='[setup.codex]\napproval_mode = "sometimes"')

    # Install only parses the active file. It must neither defer this check to
    # setup resolution nor replace the active file with the accepted copy.
    with pytest.raises(AuthorityConfigError) as caught:
        load_authority('install')
    assert str(caught.value) == (
        f'{home / "daecore.toml"}: setup.codex.approval_mode '
        "must be approve or auto (got 'sometimes')"
    )
    assert load_authority('ordinary').raw['setup']['codex']['approval_mode'] == 'auto'


def test_missing_stanza_for_registered_workspace_fails_loud(
    _isolate_config_env,
) -> None:
    home = _isolate_config_env
    _registry_file(home, ('ws-alpha', 'C:/repos/alpha'))
    write_authority(home)      # no stanza for ws-alpha
    with pytest.raises(AuthorityConfigError, match='ws-alpha'):
        load_config()


def test_top_level_sources_are_ignored_because_sources_live_in_a_stanza(
    _isolate_config_env,
) -> None:
    from daecore.config import load_authority_document

    home = _isolate_config_env
    (home / 'daecore.toml').write_text(
        'schema_version = 2\n[[sources]]\nname = "docs"\npath = "docs"\n',
        encoding='utf-8',
    )

    assert load_config().sources == ()
    assert load_authority_document().unknown_keys == ('sources',)


def test_named_legacy_importer_parses_workspace_input(
    _isolate_config_env, tmp_path: Path,
) -> None:
    repo = tmp_path / 'repo'
    repo.mkdir()
    toml = repo / 'daecore.toml'
    toml.write_text(
        'schema_version = 1\n[[sources]]\nname = "docs"\npath = "docs"\n',
        encoding='utf-8',
    )
    cfg = load_test_config(toml, repo_root=repo)
    assert [s.name for s in cfg.sources] == ['docs']


def test_registry_signature_folds_policy_hashes(_isolate_config_env, tmp_path) -> None:
    home = _isolate_config_env
    root = tmp_path / 'alpha'
    root.mkdir()
    _registry_file(home, ('ws-alpha', str(root).replace('\\', '/')))
    write_authority(home, workspace_ids=('ws-alpha',))
    registry = load_registry()
    base = registry_signature(registry, 'embed-x', 'rerank-x')

    # A stanza policy edit flips the fold.
    write_authority(
        home,
        workspace_ids=('ws-alpha',),
        stanza_bodies={
            'ws-alpha': '[workspace."ws-alpha".ignore]\npatterns = ["docs/tmp/"]',
        },
    )
    changed = registry_signature(registry, 'embed-x', 'rerank-x')
    assert changed != base

    # A comment-only edit does not.
    target = home / 'daecore.toml'
    target.write_text(
        '# provenance note\n' + target.read_text(encoding='utf-8'),
        encoding='utf-8',
    )
    assert registry_signature(registry, 'embed-x', 'rerank-x') == changed


def test_registry_signature_never_resolves_workspaces(
    _isolate_config_env, tmp_path, monkeypatch,
) -> None:
    home = _isolate_config_env
    root = tmp_path / 'alpha'
    root.mkdir()
    _registry_file(home, ('ws-alpha', str(root).replace('\\', '/')))
    write_authority(home, workspace_ids=('ws-alpha',))

    def _boom(*args, **kwargs):
        raise AssertionError('the staleness fold must not resolve workspaces')

    monkeypatch.setattr(
        'daecore.retrieval.workspace_resolution.resolve_workspace_config', _boom
    )
    registry = load_registry()
    assert registry_signature(registry, 'embed-x', 'rerank-x')


def test_index_signature_hashes_carried_policy_not_disk(tmp_path: Path) -> None:
    root = tmp_path / 'repo'
    root.mkdir()
    base = Config(
        repo_root=root,
        config_path=None,
        index_path=tmp_path / 'index.db',
        embedder_model='embed-x',
        reranker_model='rerank-x',
        sources=(),
    )
    with_policy = dataclasses.replace(base, ignore_patterns=('docs/tmp/',))
    assert base.index_signature() != with_policy.index_signature()

    # A repo-local .daecoreignore no longer participates in config identity.
    before = with_policy.index_signature()
    (root / '.daecoreignore').write_text('anything/\n', encoding='utf-8')
    assert with_policy.index_signature() == before
