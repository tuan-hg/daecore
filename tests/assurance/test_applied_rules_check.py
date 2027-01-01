"""Changed file rules: the service or a sync applies them, and Doctor follows each workspace's own record."""
from __future__ import annotations

from argparse import Namespace
from dataclasses import replace

import pytest

from daecore.cli.commands.sync import cmd_sync
from daecore.config import corpus_revision_is_applied, load_config
from daecore.memory import native_import
from daecore.paths import home
from daecore.retrieval import embedders
from daecore.retrieval.assurance_provider.index_check import RetrievalProvider
from daecore.retrieval.assurance_provider.inspection import inspect_retrieval_generation
from daecore.security.key_material import bootstrap_master
from daecore.server.lifecycle import ServingContext
from daecore.storage.index import file_ledger, metadata
from tests._helpers.workspace_registry import damage_beyond_repair
from tests.indexing.test_sweep import _DISCOVERY, _NOTE, _Embedder, _Workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _doctor(config=None):
    """Both looks Doctor's owner takes at the index: the monitor's quick one and the full one."""
    from daecore.assurance_runtime.builtin import build_builtin_catalog

    config = config or load_config()
    check = RetrievalProvider(config, bootstrap_master(config=config).key, workspace_count=1)
    health = build_builtin_catalog().health_contracts['index.retrieval.health']
    return {(result.verdict.value, result.reason_code)
            for result in (check.observe(health), check.observe_campaign(health, None))}


@pytest.mark.parametrize(('change', 'applied_by'), [('release', 'service'), ('settings', 'service'), ('settings', 'sync')])
def test_changed_rules_need_no_rebuild(tmp_path, monkeypatch, change, applied_by):
    work = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/private/b.md': _NOTE + b'b'}, stanza=_DISCOVERY)
    verified = {('pass', 'retrieval_generation_verified')}
    assert _doctor() == verified
    if change == 'release':
        # The index an earlier release leaves behind when the new one ships another default ignore list.
        with work.connect() as conn:
            row = file_ledger.read_workspace(conn, 'ws-a')
            file_ledger.write_workspace(conn, replace(row, policy_sha256='0' * 64))
            metadata.set_meta(conn, 'config_hash', '0' * 16)
            conn.commit()
    else:
        work.declare('[workspace."ws-a".ignore]\npatterns = ["private/"]\n' + _DISCOVERY)
    assert not corpus_revision_is_applied(load_config())
    assert _doctor() == {('warn', 'workspace_rules_pending')}

    if applied_by == 'service':
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
        with ServingContext(load_config(repo_root=work.root)) as serving:
            serving.watchers.apply_all_workspace_policies()
    else:
        # Doctor's advice for this finding.
        monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kwargs: [])
        monkeypatch.setattr(embedders, 'make_embedder', lambda *_args, **_kwargs: _Embedder())
        assert cmd_sync(Namespace(sync_mode='manual')) == 0

    assert work.row('docs/a.md').verdict == 'indexed'
    assert (work.row('docs/private/b.md') is None) == (change == 'settings')
    assert corpus_revision_is_applied(load_config())
    assert _doctor() == verified


@pytest.mark.parametrize('damage', ['settings', 'workspace-list', 'no-rules'])
def test_rules_that_cannot_be_read_leave_the_index_its_own_verdict(tmp_path, damage):
    """The service keeps the settings it started with, so its check meets files damaged since."""
    _Workspace(tmp_path, {'docs/a.md': _NOTE}, stanza=_DISCOVERY)
    config = load_config()
    if damage == 'workspace-list':
        damage_beyond_repair()
    else:
        for name in ('daecore.toml', 'daecore.toml.last-valid'):
            (home() / name).write_text('schema_version = 2\n' + ('[ignore' if damage == 'settings' else ''), encoding='utf-8')
    with pytest.raises((OSError, ValueError)):
        load_config()
    assert _doctor(config) == {('pass', 'retrieval_generation_verified')}


def test_the_monitors_look_leaves_the_costly_checks_to_doctor(tmp_path):
    _Workspace(tmp_path, {'docs/a.md': _NOTE}, stanza=_DISCOVERY)
    config = load_config()
    quick = inspect_retrieval_generation(config, bootstrap_master(config=config).key)
    assert quick.present and quick.consistency_faults == 0
    assert (quick.fts_faults, quick.payload_faults, quick.functional_probes, quick.chunk_count, quick.source_count) == (None,) * 5
