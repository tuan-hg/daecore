"""The shipped package attributes every model it downloads, with its license.

Publication step A1 requires the package to name the license of each model
artifact it fetches at runtime; the root NOTICE is that attribution and the
project's license-files list ships it with every distribution.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _notice() -> str:
    return (ROOT / 'NOTICE').read_text(encoding='utf-8')


def test_every_runtime_model_repository_is_attributed_with_a_license():
    from daecore.config.schema import DEFAULT_EMBED_MODEL, DEFAULT_RERANKER_MODEL
    from daecore.inference.classifier import CLASSIFIER_BUNDLE
    from daecore.inference.lora_reranker import RERANK_BUNDLE_SPECS
    from daecore.inference.model.registry import EMBED_MODEL_SPECS

    notice = _notice()
    reranker = RERANK_BUNDLE_SPECS[DEFAULT_RERANKER_MODEL]
    repositories = {
        CLASSIFIER_BUNDLE.hf_repo,
        EMBED_MODEL_SPECS[DEFAULT_EMBED_MODEL].hf_repo,
        reranker.hf_repo,
        *(spec.hf_repo for spec in reranker.serving_realizations),
    }
    for repository in repositories:
        line = next((line for line in notice.splitlines() if repository in line), None)
        assert line is not None, f'NOTICE does not attribute {repository}'
        assert re.search(r'\((Apache License 2\.0|MIT License)\)', line), f'NOTICE names no license for {repository}'


def test_the_classifier_notice_names_its_upstream_lineage():
    notice = _notice()
    assert 'knowledgator/gliclass-base-v3.0' in notice
    assert 'microsoft/deberta-v3-base' in notice


def test_the_notice_ships_with_the_distribution():
    pyproject = (ROOT / 'pyproject.toml').read_text(encoding='utf-8')
    assert re.search(r'license-files\s*=\s*\[[^\]]*"NOTICE"', pyproject)
