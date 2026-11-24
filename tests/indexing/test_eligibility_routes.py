"""Every route names the same owner for every file: the eligibility rules, a full build, an edit event and sync."""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore.config import load_config
from daecore.retrieval import embedders, freshness
from daecore.retrieval.build import global_build
from daecore.storage.index import connections
from daecore.workspace.registry import WorkspaceEntry, load_registry, register_workspace
from tests._authority_fixtures import sync_authority_with_registry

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
cascade = true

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


def _stored_owners(index_path) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """Each stored path with the sources its passages name, and the sources its parser records name."""
    conn = connections.open_db(index_path)
    try:
        passages: dict[str, set[str]] = {}
        parsers: dict[str, set[str]] = {}
        for source, path in conn.execute('SELECT source, source_path FROM chunks WHERE memory_id IS NULL'):
            passages.setdefault(path, set()).add(source)
        for source, path in conn.execute(
                "SELECT source_name, source_path FROM ingestion_report_entries WHERE entry_kind = 'parser'"):
            parsers.setdefault(path, set()).add(source)
        return passages, parsers
    finally:
        conn.close()


def test_every_route_names_the_same_owner_for_every_file(tmp_path, monkeypatch):
    from daecore.config import load_authority_document, resolve_workspace_policy
    from daecore.eligibility import decide_path
    from daecore.ignore_policy import WorkspaceIgnore
    from daecore.retrieval import workspace_resolution
    from daecore.retrieval.build.inventory import capture_current_inventory
    from daecore.retrieval.delta import matching_source
    from daecore.server.watch_routing import corpus_event_route
    from tests.admission._support import _inject_stub_prototypes, _MarkerEmbedder

    # The admission gate's model stage and its reference documents answer at once.
    _inject_stub_prototypes(monkeypatch)
    teacher = _MarkerEmbedder({'JUNKMARK': [0., 1.]}, [1., 0.])
    monkeypatch.setattr(embedders, 'make_admission_embedder', lambda **_kwargs: SimpleNamespace(
        embed=lambda texts, **_options: teacher(texts), close=lambda: None))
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
        global_build.build_global_index(config, load_registry())

    passages, parsers = _stored_owners(config.index_path)
    served = workspace_resolution.resolve_workspace_config(
        entry, embedder_model=config.embedder_model, manifest_index_path=config.index_path,
        persistent_admission_cache=False,
    )
    # The publication check captures the same members, under the same sources, as the build's parser records.
    captured: dict[str, set[str]] = {}
    for item in capture_current_inventory([served]).items:
        captured.setdefault(item.normalized_path, set()).add(item.source_name)
    assert captured == parsers
    policy = resolve_workspace_policy(load_authority_document(), 'ws-a')
    answers = {}
    for rel in (*_FILES, _LINKED):
        path = root / rel
        verdict = decide_path(root, path, declarations=policy.sources, discovers=True,
                              ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))
        match = matching_source(served, path)
        answers[rel] = (verdict.lane, verdict.owner, verdict.also)
        if verdict.lane is None:
            assert match is None and rel not in passages and rel not in parsers, rel
            continue
        owner = match[0]
        assert corpus_event_route(served, path) == verdict.lane, rel
        # With the same parser options, a build stores a file's passages once, under the first source that selects it.
        assert passages[verdict.rel_path] == {owner.name}, rel
        if verdict.lane == 'declared':
            assert owner.name == verdict.owner, rel
            # Each declaration that selects a file still keeps its own parser record.
            assert parsers[verdict.rel_path] == {verdict.owner, *verdict.also}, rel
        else:
            assert owner.origin == 'discovered' and parsers[verdict.rel_path] == {owner.name}, rel
    assert corpus_event_route(served, root / 'docs' / 'secret.md') is None
    assert answers == {
        'docs/guide.md': ('discovered', None, ()), 'docs/secret.md': (None, None, ()),
        'CHANGELOG.md': ('discovered', None, ()), 'notes/empty.md': (None, None, ()),
        'declared/a.md': ('declared', 'first', ('second',)), 'declared/b.txt': ('declared', 'first', ()),
        'build/keep.md': ('declared', 'kept', ()), 'build/generated.md': (None, None, ()),
        'pyproject.toml': ('declared', 'project', ()), 'real/x.md': ('declared', 'first', ('named',)),
        _LINKED: ('declared', 'first', ('named',)),
    }
    # Sync finds nothing to catch up right after the build.
    assert freshness.workspace_matches_index(served)
