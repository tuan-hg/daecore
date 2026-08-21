"""Dependency window for the model-staging transfer path."""
from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def test_huggingface_hub_window_carries_xet_and_the_training_extra() -> None:
    """Model staging downloads through hf_hub_download. The hub range must
    admit the 1.x line and the 0.32+ releases that integrate hf-xet on
    supported platforms, while STAYING open below 1.0 because the training
    extra pins transformers 4.57.x,
    which requires hub<1.0: a >=1.0 floor would make `daecore[training]`
    unresolvable. hf-xet itself must stay transitive — pinning it directly
    would freeze an implementation detail of the hub client.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    dependencies = [
        Requirement(raw)
        for raw in data['project']['dependencies']
    ]
    hub = next(dep for dep in dependencies if dep.name == 'huggingface-hub')
    assert hub.specifier.contains('1.0.0'), 'base installs must admit hub 1.x'
    assert not hub.specifier.contains('2.0.0')
    assert not any(dep.name == 'hf-xet' for dep in dependencies)

    training = [
        Requirement(raw)
        for raw in data['project']['optional-dependencies']['training']
    ]
    transformers = next(dep for dep in training if dep.name == 'transformers')
    # transformers 4.57.x requires hub>=0.34,<1.0; the base window must keep
    # a version inside that range so the combined resolution exists.
    assert transformers.specifier.contains('4.57.6')
    assert hub.specifier.contains('0.36.2'), (
        'the base hub window must intersect the training extra '
        '(transformers 4.57.x needs hub<1.0)'
    )
