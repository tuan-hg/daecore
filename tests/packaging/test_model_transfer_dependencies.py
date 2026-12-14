"""Dependency window for the model-staging transfer path."""
from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def test_tokenizers_window_supports_the_evaluation_and_release_bindings() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    runtime = map(Requirement, data['dependency-groups']['runtime'])
    versions = next(dep.specifier for dep in runtime if dep.name == 'tokenizers')
    assert '0.22.1' not in versions
    assert '0.22.2' in versions  # Transformers 4.57.6 in the evaluation environment.
    assert '0.23.3' in versions
    assert '1.0.0' not in versions


def test_huggingface_hub_window_carries_xet_and_the_evaluation_toolchain() -> None:
    """Model staging downloads through hf_hub_download. The hub range must
    admit the 1.x line and the 0.32+ releases that integrate hf-xet on
    supported platforms, while STAYING open below 1.0 because the evaluation
    retriever and classifier trainers pin transformers 4.57.6, which requires
    hub<1.0. hf-xet itself must stay transitive — pinning it
    directly would freeze an implementation detail of the hub client.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    dependencies = [
        Requirement(raw)
        for raw in data['dependency-groups']['runtime']
    ]
    hub = next(dep for dep in dependencies if dep.name == 'huggingface-hub')
    assert hub.specifier.contains('1.0.0'), 'base installs must admit hub 1.x'
    assert not hub.specifier.contains('2.0.0')
    assert not any(dep.name == 'hf-xet' for dep in dependencies)
    # transformers 4.57.x requires hub>=0.34,<1.0; the base window must keep
    # a version inside that range so the source tree installs beside it.
    assert hub.specifier.contains('0.36.2'), (
        'the base hub window must admit the hub the evaluation toolchain needs '
        '(transformers 4.57.x needs hub<1.0)'
    )
