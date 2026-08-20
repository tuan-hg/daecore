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
