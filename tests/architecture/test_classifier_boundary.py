"""The optional classifier stays behind its seams.

Four seams own it. ``daecore.classifier`` is the capability: the installation
record, the vocabulary, what the classifier reads, what a label means and what
it adds to the agent contract. ``inference/roles/classifier*`` is the model. The
daemon's labeler and switch are its two jobs. ``_facet_labels`` holds the derived
tables.

So a better model changes the model seam and nothing that reads labels, and a
new use of labels reads ``daecore.classifier.labels`` and never the model. The
model's own flows may reach it; every other reader goes through that one module,
which is the only part of the capability that reads the pin.
"""
from __future__ import annotations

import re

import pytest

from tests.architecture import _census, _import_graph

MODEL = frozenset({'daecore.inference.roles.classifier', 'daecore.inference.roles.classifier_artifacts'})
MODEL_READERS = frozenset({
    'daecore.classifier.labels',  # What a stored label means, for every other reader.
    'daecore.daemon.classifier_setup',  # The switch stages, probes and collects the model.
    'daecore.daemon.labeler',  # The only code that runs it.
})

# A model's own name stays where a new model replaces it: its pin, its adapter
# and the placements that select it. Nothing else may depend on which model it is.
MODEL_NAME = re.compile('gliclass', re.IGNORECASE)
MODEL_NAME_OWNERS = frozenset({
    'inference/profile/registry.py',
    'inference/roles/classifier.py',
    'inference/roles/classifier_artifacts.py',
    'model_ids.py',
})


def _outside_the_seams(edges) -> list[str]:
    return sorted(
        module for module, targets in edges.items()
        if MODEL & targets.keys() and module not in MODEL
        and not module.startswith('daecore.inference.') and module not in MODEL_READERS
    )


def _naming_the_model(sources) -> list[str]:
    return sorted(name for name, text in sources.items() if MODEL_NAME.search(text) and name not in MODEL_NAME_OWNERS)


def test_only_the_seams_reach_the_model():
    assert _outside_the_seams(_import_graph.import_graph().edges) == []


def test_only_the_model_seam_names_the_model():
    sources = {path.relative_to(_census.SRC).as_posix(): path.read_text(encoding='utf-8')
               for path in _census.SRC.rglob('*.py')}
    assert _naming_the_model(sources) == []


@pytest.mark.parametrize('reader', ['daecore.server.health', 'daecore.memory.filtering', 'daecore.classifier.facets'])
def test_a_reader_reaching_the_model_is_found(reader):
    edges = {module: dict(targets) for module, targets in _import_graph.import_graph().edges.items()}
    edges.setdefault(reader, {})['daecore.inference.roles.classifier_artifacts'] = frozenset({'deferred'})
    assert _outside_the_seams(edges) == [reader]


def test_a_module_naming_the_model_is_found():
    assert _naming_the_model({'server/health.py': 'a GLiClass bundle', 'model_ids.py': 'gliclass-v2'}) == ['server/health.py']
