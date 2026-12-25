"""Health keeps generation identity separate from index reads and model loads."""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from daecore.server import lifecycle, model_residency
from daecore.storage.index import connections, pointer
from daecore.storage.index.generations import candidates, publication
from tests._helpers.serving_index import create_index

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def publish(base):
    staged = candidates.begin_generation(base)
    create_index(staged)
    publication.commit_generation(base, staged)
    return json.loads(pointer.pointer_path(base).read_text(encoding='utf-8'))


def test_health_follows_the_exact_current_generation_and_flip_timestamp(health):
    base, read = health
    empty = read()
    assert empty['generation'] is empty['last_flip'] is None
    for _ in range(2):
        pointer = publish(base)
        snapshot = read()
        assert snapshot['generation'] == pointer['generation']
        assert snapshot['last_flip'] == pointer['created_at']


def test_generation_remains_observable_when_other_health_index_reads_fail(health, monkeypatch):
    base, read = health
    pointer = publish(base)

    reads = []

    def unreadable(*args, **_kwargs):
        reads.append(args)
        raise OSError('index temporarily unreadable')

    monkeypatch.setattr(connections, 'open_db', unreadable)
    monkeypatch.setattr(connections, 'open_db_readonly', unreadable)
    snapshot = read()
    assert snapshot['generation'] == pointer['generation']
    assert snapshot['last_flip'] == pointer['created_at']
    assert reads, 'the fault must reach the unrelated index-backed health facts'


def test_broken_pointer_keeps_health_serializable_and_does_not_report_an_old_generation(health):
    base, read = health
    publish(base)
    pointer.pointer_path(base).write_text('{broken pointer', encoding='utf-8')
    snapshot = read()
    assert snapshot['generation'] is snapshot['last_flip'] is None
    json.dumps(snapshot)


def test_health_keeps_the_configured_index_path_and_answers_during_model_construction(health, monkeypatch):
    from daecore.inference.model import registry

    base, read = health
    pointer = publish(base)
    serving = lifecycle.get_context()
    building, release = threading.Event(), threading.Event()

    class Model:
        def embed(self, texts, **_kwargs):
            return [[0.0] * 768 for _ in texts]

    def construct(**_kwargs):
        building.set()
        assert release.wait(5)
        return Model()

    monkeypatch.setattr(registry, 'register_embed_model', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(model_residency, 'make_embedder', construct)
    read()  # Establish the fixed hardware metadata before the overlap probe.
    serving.run_background('health-model-construction', lambda: serving.embed('health overlap'))
    with ThreadPoolExecutor(1) as observers:
        try:
            assert building.wait(5)
            # Construction stays held until after this read (or its own 5 s), so
            # any shorter bound still proves the read did not wait for it.
            snapshot = observers.submit(read).result(4)
            assert snapshot['generation'] == pointer['generation']
            assert snapshot['last_flip'] == pointer['created_at']
        finally:
            release.set()
