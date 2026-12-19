"""Every route names the same owner for every file: the eligibility rules, a full build, an edit event and sync."""
from __future__ import annotations

import os
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.retrieval import embedders, rebuild
from daecore.storage.index import connections
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._authority_fixtures import sync_authority_with_registry
from tests._helpers.workspace_registry import register_workspace

pytestmark = pytest.mark.usefixtures(
    'index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release',
)

_NOTE = '# {title}\n\nThis note records a decision and the reason for it, written for a person to read.\n'

# Path -> what the rules should make of it.
_FILES = {
    'docs/guide.md': _NOTE.format(title='guide'),                    # discovered
    'docs/secret.md': _NOTE.format(title='secret'),                  # a stanza pattern names it: left out
    'CHANGELOG.md': '- A change and its reason.\n' * 5_000,          # discovered, whatever its size
    'notes/empty.md': '',                                            # discovered suffix, empty: left out
    'declared/a.md': _NOTE.format(title='a'),                        # `first` and `second` select it
    'declared/b.txt': 'Plain text a declaration takes.\n',           # declared, not a discovery suffix
    'build/keep.md': _NOTE.format(title='keep'),                     # declared inside an ignored folder
    'build/generated.md': _NOTE.format(title='generated'),           # ignored folder: left out
    'pyproject.toml': '[project]\nname = "fixture"\n',               # declared single file
    'real/x.md': _NOTE.format(title='x'),                            # `first` through a link, `named` by name
}
# A linked folder inside `declared` leads to `real`: another spelling of `real/x.md`.
_LINKED = 'declared/linked/x.md'

_STANZA = '''[workspace."ws-a".ignore]
patterns = ["build/", "docs/secret.md"]

[workspace."ws-a".discovery]
enabled = true

[[workspace."ws-a".sources]]
name = "first"
path = "declared"
files = ["*"]

[[workspace."ws-a".sources]]
name = "second"
path = "declared"
files = ["a.md"]

[[workspace."ws-a".sources]]
name = "kept"
path = "build"
files = ["keep.md"]

[[workspace."ws-a".sources]]
name = "project"
path = "pyproject.toml"

[[workspace."ws-a".sources]]
name = "named"
path = "real/x.md"'''


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(768, dtype=np.float32) for _ in texts]

    def close(self):
        """No native model allocation to release."""


def _directory_link(path, target) -> None:
    if os.name == 'nt':
        import _winapi

        _winapi.CreateJunction(str(target), str(path))
    else:
        path.symlink_to(target, target_is_directory=True)


def test_every_route_names_the_same_owner_for_every_file(tmp_path, monkeypatch):
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.eligibility.path_verdict import decide_path
    from daecore.ignore_policy import WorkspaceIgnore

    root = tmp_path / 'repo'
    for rel, body in _FILES.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(body, encoding='utf-8')
    _directory_link(root / 'declared' / 'linked', root / 'real')
    entry = WorkspaceEntry(workspace_id='ws-a', display_name='repo', root_path=str(root),
                           added_at='2026-11-24T00:00:00Z')
    register_workspace(entry)
    sync_authority_with_registry({'ws-a': _STANZA})
    config = load_config(repo_root=root)
    with mock.patch.dict(os.environ), mock.patch.object(embedders, 'make_embedder',
                                                         mock.Mock(return_value=_FakeEmbedder())):
        os.environ.pop('DAECORE_CLASSIFIER_DIR', None)
        rebuild.build_global_index(config, load_registry())

    from contextlib import closing

    from daecore.eligibility.survey_walk import survey_workspace
    from daecore.storage.index import file_ledger

    policy = resolve_workspace_policy(load_authority_document(), entry.workspace_id)
    ignore = WorkspaceIgnore(root, policy.ignore_patterns)
    survey = survey_workspace(root, declarations=policy.sources, discovers=True, ignore_rules=ignore)
    assert survey.complete
    with closing(connections.open_db_readonly(config.index_path)) as conn:
        rows = file_ledger.read_files(conn, entry.workspace_id)
        passages = {p[0]: (p[1], p[2]) for p in conn.execute(
            'SELECT DISTINCT source_path,origin,source FROM chunks WHERE memory_id IS NULL')}
    assert rows.keys() == survey.files.keys()
    answers = {}
    for rel in (*_FILES, _LINKED):
        verdict = decide_path(root, root / rel, declarations=policy.sources, discovers=True, ignore_rules=ignore)
        answers[rel] = verdict.lane, verdict.owner, verdict.also
        if verdict.lane is None:
            assert rel not in rows and rel not in passages
            continue
        key = verdict.rel_path
        row = rows[key]
        assert (row.lane, row.source_name) == (verdict.lane, verdict.owner)
        assert passages[key] == (verdict.lane, verdict.owner or 'discovered')
        assert tuple(survey.selectors.get(key, ())) == ((verdict.owner, *verdict.also) if verdict.owner else ())
    assert answers == {
        'docs/guide.md': ('discovered', None, ()), 'docs/secret.md': (None, None, ()),
        'CHANGELOG.md': ('discovered', None, ()), 'notes/empty.md': (None, None, ()),
        'declared/a.md': ('declared', 'first', ('second',)), 'declared/b.txt': ('declared', 'first', ()),
        'build/keep.md': ('declared', 'kept', ()), 'build/generated.md': (None, None, ()),
        'pyproject.toml': ('declared', 'project', ()), 'real/x.md': ('declared', 'first', ('named',)),
        _LINKED: ('declared', 'first', ('named',)),
    }
