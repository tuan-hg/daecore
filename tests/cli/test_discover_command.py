"""`daecore discover [path]` CLI -- read-only admission-cascade preview.

Covers the CLI wiring (path resolution, --json vs human rendering, the
not-a-directory error path) and one end-to-end pass through the real
`classify_workspace` cascade. A real-embedder Stage-2 pass is only
exercised with a deterministic FAKE embedder (mirrors
`test_absorb_command.py`'s `_FakeEmbedder` convention) -- loading the real
production embedder in a test process is exactly the cost this command
exists to make visible to an operator, not something a unit test should pay.
Rendering of all three report buckets (admitted / rejected / flagged) is
tested against a hand-built `AdmissionReport` with `classify_workspace`
stubbed out entirely, per the same "stub where the real embedder/classifier
would load" convention the doctor check tests use.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

from daecore.admission import AdmissionReport, FileVerdict
from daecore.auto_init.walker import ExcludedPath
from daecore.cli import discover_commands
from daecore.cli.discover_commands import cmd_discover
from daecore.retrieval import indexer

_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(_DIM, dtype=np.float32) for _ in texts]


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    return tmp_path


def _discover(root: Path, **kw) -> int:
    args = SimpleNamespace(path=str(root), json=False, config=None, **kw)
    with mock.patch.dict(os.environ), mock.patch.object(
        indexer, 'make_embedder', return_value=_FakeEmbedder(),
    ) as fake_make_embedder:
        os.environ.pop('DAECORE_COMPREHENSION_CLASSIFIER_DIR', None)
        rc = cmd_discover(args)
    return rc, fake_make_embedder


def test_discover_not_a_directory(tmp_path, capsys):
    missing = tmp_path / 'nope'
    rc = cmd_discover(SimpleNamespace(path=str(missing), json=False, config=None))
    assert rc == 1
    err = capsys.readouterr().err
    assert '\u2717 workspace path is not a directory' in err
    assert 'fix: daecore discover <path>' in err
    assert 'ERROR:' not in err


def test_discover_admits_knowledge_root_doc_without_embedding(tmp_path, capsys):
    root = tmp_path / 'repo-a'
    docs = root / 'docs'
    docs.mkdir(parents=True)
    (docs / 'guide.md').write_text(
        '# Guide\n\nA real knowledge document with enough body content for the '
        'section parser to treat it as at least one genuine chunk of prose.\n',
        encoding='utf-8',
    )

    rc, fake_make_embedder = _discover(root)

    assert rc == 0
    out = capsys.readouterr().out
    assert 'ADMITTED' in out
    assert 'guide.md' in out
    # Every doc sits under docs/ (a knowledge root) -> Stage-1 admits it ->
    # Stage-2 never runs -> the embedder is never loaded (no model cost paid
    # for a workspace whose docs are all confidently in-place).
    fake_make_embedder.assert_not_called()


def test_discover_exercises_real_embed_path_for_ambiguous_file(tmp_path):
    root = tmp_path / 'repo-ambiguous'
    root.mkdir(parents=True)
    # Root-level, no knowledge-root path segment -> Stage-1 UNSURE (prose,
    # no knowledge-root signal) -> reaches Stage-2 -> the embedder loads.
    (root / 'NOTES.md').write_text(
        'Some scratch notes about the project that a human wrote, long enough '
        'to read as prose rather than a short abstain-on-too-few-lines file. '
        'This paragraph exists purely to give the sniff heuristic enough '
        'non-empty content to make a real determination either way.\n',
        encoding='utf-8',
    )

    rc, fake_make_embedder = _discover(root)

    assert rc == 0
    fake_make_embedder.assert_called_once()
    # embedder_fingerprint is intentionally left None (see the module
    # docstring): the cache must stay ephemeral, never the persistent
    # `<home>/admission/prototype_cache/` a real indexer pass would warm.
    assert not (Path(os.environ['DAECORE_HOME']) / 'admission' / 'prototype_cache').exists()


def _sample_report(root: Path) -> AdmissionReport:
    return AdmissionReport(
        root=root,
        admitted=(
            FileVerdict(
                'docs/guide.md', 'admit', 'stage1', 'prose under a knowledge root',
            ),
        ),
        rejected=(
            FileVerdict(
                'dump.jsonl', 'reject', 'stage1', 'data dump: json-per-line density 95% >= 80%',
            ),
        ),
        unsure=(
            FileVerdict(
                'NOTES.md', 'admit', 'stage2',
                'uncertain: prototype margin -0.050 in (excl_lo -0.12, admit_hi 0.00) '
                '-> fail-open admit+flag',
                confidence=-0.05,
            ),
        ),
        walker_excluded=(
            ExcludedPath('CHANGELOG.md', 'oversize CHANGELOG-name file'),
        ),
    )


def test_discover_human_report_renders_all_three_buckets(tmp_path, capsys):
    root = tmp_path / 'repo-b'
    root.mkdir()
    with mock.patch.object(
        discover_commands, 'classify_workspace', return_value=_sample_report(root),
    ):
        rc = cmd_discover(SimpleNamespace(path=str(root), json=False, config=None))

    assert rc == 0
    out = capsys.readouterr().out
    assert 'ADMITTED' in out and 'guide.md' in out
    assert 'REJECTED' in out and 'dump.jsonl' in out
    assert 'FLAGGED' in out and 'NOTES.md' in out


def test_discover_json_output_shape(tmp_path, capsys):
    root = tmp_path / 'repo-c'
    root.mkdir()
    with mock.patch.object(
        discover_commands, 'classify_workspace', return_value=_sample_report(root),
    ):
        rc = cmd_discover(SimpleNamespace(path=str(root), json=True, config=None))

    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload['root'] == str(root)
    assert payload['summary'] == {
        'admitted': 1, 'rejected': 1, 'flagged': 1, 'walker_excluded': 1,
    }
    assert payload['admitted'][0]['rel_path'] == 'docs/guide.md'
    assert payload['rejected'][0]['rel_path'] == 'dump.jsonl'
    assert payload['flagged'][0]['rel_path'] == 'NOTES.md'
    assert payload['flagged'][0]['confidence'] == -0.05
    assert payload['walker_excluded'][0]['rel_path'] == 'CHANGELOG.md'


def test_discover_admission_cascade_failure_is_reported(tmp_path, capsys):
    root = tmp_path / 'repo-d'
    root.mkdir()
    with mock.patch.object(
        discover_commands, 'classify_workspace', side_effect=RuntimeError('walk boom'),
    ):
        rc = cmd_discover(SimpleNamespace(path=str(root), json=False, config=None))

    assert rc == 1
    err = capsys.readouterr().err
    assert '\u2717 running admission cascade' in err
    assert 'walk boom' in err
    assert 'fix: daecore discover <path>' in err
    assert 'ERROR:' not in err
