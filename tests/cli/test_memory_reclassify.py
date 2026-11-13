"""`daecore memory reclassify` labels owed text here, or shows the background labeler's progress."""
from __future__ import annotations

import json
import time
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.classifier.inputs import input_digest, memory_input
from daecore.cli.commands.memory import reclassify
from daecore.daemon.labeler import labeling_lease
from daecore.memory.store import MemoryStore
from tests._helpers.classification import FakeClassifier, label_owed, use_classifier
from tests._helpers.memory_store import store_config

pytestmark = pytest.mark.usefixtures('checked_daecore_home', 'canonical_store_authority')

TEXTS = ('The pool holds ten workers.', 'Retries back off after each failure.')


@pytest.fixture
def config(tmp_path, monkeypatch):
    config = SimpleNamespace(
        **vars(store_config(tmp_path)),
        index_path=tmp_path / 'no-index.db',
        resources=SimpleNamespace(gpu_reserve_mb=0),
    )
    monkeypatch.setattr('daecore.config.load_config', lambda: config)
    with closing(MemoryStore(config)) as store:
        for text in TEXTS:
            store.remember(text)
    return config


def _run(**options) -> int:
    return reclassify.cmd_reclassify(SimpleNamespace(**{'json': False, 'dry_run': False, **options}))


def _labels(config, contract: str) -> dict:
    with closing(MemoryStore(config)) as store:
        return store.facet_labels([input_digest(memory_input(text)) for text in TEXTS], contract=contract)


def _no_classifier_load(monkeypatch) -> None:
    monkeypatch.setattr('daecore.inference.roles.classifier.load_default',
                        lambda *_args, **_kwargs: pytest.fail('the classifier was loaded'))


def test_dry_run_counts_what_is_owed_without_loading_the_classifier(config, monkeypatch, capsys):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    _no_classifier_load(monkeypatch)

    assert _run(dry_run=True, json=True) == exit_codes.OK

    assert json.loads(capsys.readouterr().out) == {
        'disposition': 'preview',
        'labeled': 0,
        'owed': {'memories': 2, 'passages': 0, 'inputs': 2, 'retrying': 0, 'due': 2},
        'dry_run': True,
        'ok': True,
    }
    assert _run(dry_run=True) == exit_codes.OK
    assert 'Owed labels: 2 memories, 0 document passages (2 distinct texts)' in capsys.readouterr().out
    assert _labels(config, classifier.contract_digest) == {}


def test_labels_everything_owed_in_the_foreground(config, monkeypatch, capsys):
    classifier = FakeClassifier(facet='procedure')
    use_classifier(monkeypatch, classifier)

    assert _run() == exit_codes.OK

    assert 'Labeled 2 texts; nothing is owed' in capsys.readouterr().out
    assert sorted(classifier.calls) == sorted(TEXTS)
    labels = _labels(config, classifier.contract_digest)
    assert {label.content_types for label in labels.values()} == {('procedure',)} and len(labels) == 2

    assert _run(json=True) == exit_codes.OK
    envelope = json.loads(capsys.readouterr().out)
    assert envelope['disposition'] == 'labeled' and envelope['labeled'] == 0
    assert envelope['owed'] == {'memories': 0, 'passages': 0, 'inputs': 0, 'retrying': 0, 'due': 0}
    assert len(classifier.calls) == 2


def test_while_another_process_labels_it_shows_that_progress_instead(config, monkeypatch, capsys):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    _no_classifier_load(monkeypatch)
    waits = []

    def background_labels(seconds):
        # The lease holder labels everything while the command waits.
        waits.append(seconds)
        if len(waits) == 1:
            with closing(MemoryStore(config)) as store:
                assert label_owed(store, classifier=classifier) == 2

    monkeypatch.setattr(time, 'sleep', background_labels)
    with labeling_lease() as held:
        assert held
        assert _run(json=True) == exit_codes.OK

    captured = capsys.readouterr()
    envelope = json.loads(captured.out)
    assert envelope['disposition'] == 'labeled' and envelope['labeled'] == 0
    assert envelope['owed']['inputs'] == 0
    # It waited once and its progress counted the other process's labels.
    assert len(waits) == 1
    assert '2 / 2' in captured.err
    assert len(_labels(config, classifier.contract_digest)) == 2


def test_without_a_classifier_it_refuses_and_changes_nothing(config, monkeypatch, capsys):
    use_classifier(monkeypatch, None)

    assert _run(json=True) == exit_codes.FAILED

    envelope = json.loads(capsys.readouterr().out)
    assert envelope['ok'] is False and envelope['code'] == 'reclassify.unavailable'
    assert 'schema_version' not in envelope


def test_unreadable_corpus_is_incomplete_after_memory_labels_commit(config, monkeypatch, capsys):
    classifier = FakeClassifier()
    use_classifier(monkeypatch, classifier)
    config.index_path.write_bytes(b'unreadable serving index')
    assert _run(json=True) == exit_codes.PARTIAL
    envelope = json.loads(capsys.readouterr().out)
    assert envelope['disposition'] == 'incomplete'
    assert envelope['labeled'] == 2 and envelope['owed']['memories'] == 0
    assert envelope['owed']['inputs'] is None and envelope['owed']['passages'] is None
