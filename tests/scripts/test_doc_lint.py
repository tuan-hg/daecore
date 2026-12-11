from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC_LINT_PATH = ROOT / 'scripts' / 'doc_lint.py'


def _load_doc_lint():
    spec = importlib.util.spec_from_file_location('doc_lint', DOC_LINT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_doc_lint_ignores_archives_and_private_evidence(tmp_path) -> None:
    doc_lint = _load_doc_lint()
    (tmp_path / 'README.md').write_text(
        '\n'.join([
            'historical decision D12',
            'bad-token—class',
            '{{step}}',
            'bge-base-legacy-lora',
        ]),
        encoding='utf-8',
    )
    archive = tmp_path / 'docs' / 'archive'
    archive.mkdir(parents=True)
    (archive / 'old.md').write_text('D99 and bge-base-legacy-lora are archival', encoding='utf-8')
    (tmp_path / 'eval' / 'private').mkdir(parents=True)
    (tmp_path / 'eval' / 'private' / 'README.md').write_text('bad-token—class', encoding='utf-8')
    findings = doc_lint.lint_tree(tmp_path)

    assert {finding.code for finding in findings} == {
        'historical-decision-ref',
        'css-em-dash',
        'template-placeholder',
        'stale-embedder-name',
    }
    assert all('archive/old.md' not in finding.path for finding in findings)
    assert all('eval/private/' not in finding.path for finding in findings)


def test_current_source_tree_has_no_doc_lint_findings() -> None:
    doc_lint = _load_doc_lint()

    assert doc_lint.lint_tree(ROOT) == []


def test_search_guide_matches_the_result_selection_policy() -> None:
    from daecore.retrieval.channel_fusion import RERANK_MAX
    from daecore.retrieval.prefix_selection import (
        FALLBACK_RESULTS,
        MAX_SELECTED,
        MIN_RESULT_USEFULNESS,
        UNCONFIRMED_RESULTS,
    )
    from daecore.retrieval.reranking import PARTIAL_RERANK_CANDIDATES
    from daecore.server.reads.execution import CLI_RESULT_LIMIT

    text = ' '.join((ROOT / 'docs/architecture/search.md').read_text(encoding='utf-8').split())
    for statement in (
        f'Reranking scores at most {RERANK_MAX} candidates, or {PARTIAL_RERANK_CANDIDATES} '
        f'on a device too slow for all {RERANK_MAX} within the time limit.',
        f'at least {MIN_RESULT_USEFULNESS:.0%} estimated relevance',
        f'returning at most {MAX_SELECTED} ranked items.',
        f'fills a short selection to {FALLBACK_RESULTS} if that many candidates exist',
        f'Unconfirmed selection returns up to {UNCONFIRMED_RESULTS} eligible candidates, retaining a valid '
        "reranker's order when one exists and using fusion order otherwise.",
        'When the query embedder did not run, so keyword matching alone found them, it returns up to '
        f'{FALLBACK_RESULTS}.',
        f'CLI search caps the selected list at {CLI_RESULT_LIMIT}.',
    ):
        assert statement in text, statement


def test_doc_lint_never_walks_private_or_build_trees(tmp_path, monkeypatch) -> None:
    doc_lint = _load_doc_lint()
    (tmp_path / 'core').mkdir()
    (tmp_path / 'core' / 'README.md').write_text('current native package', encoding='utf-8')
    excluded = [tmp_path / 'eval' / 'private', tmp_path / 'core' / 'target',
                tmp_path / 'docs' / 'master-design']
    for path in excluded:
        path.mkdir(parents=True)
    scan = doc_lint.os.scandir

    def guarded(path):
        assert not any(Path(path).is_relative_to(root) for root in excluded)
        return scan(path)

    monkeypatch.setattr(doc_lint.os, 'scandir', guarded)
    assert doc_lint._candidate_files(tmp_path) == [tmp_path / 'core' / 'README.md']
