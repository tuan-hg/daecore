"""Packing one document with the registered readers and the process-wide counting limit."""
from __future__ import annotations

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace, WhitespaceSplit
from tokenizers.processors import TemplateProcessing

from daecore.chunking.counter import CompositeTotalTokenCounter, DocumentCounter
from daecore.chunking.packer import pack_text
from daecore.chunking.record_packer import pack_records
from daecore.documents.readers import file_reader
from daecore.input_budget import TimeLimitExceeded, parsing_budget
from daecore.retrieval import file_ingest
from daecore.retrieval import ingest_governor as counting


@pytest.fixture
def readers(tmp_path, monkeypatch):
    paths = {}
    for name, splitter in [('words', WhitespaceSplit()), ('punctuation', Whitespace())]:
        tokenizer = Tokenizer(WordLevel(vocab={'?': 0, '[A]': 1, '[B]': 2}, unk_token='?'))
        tokenizer.pre_tokenizer = splitter
        if name == 'words':
            tokenizer.post_processor = TemplateProcessing(single='[A] $A [B]', special_tokens=[('[A]', 1), ('[B]', 2)])
        paths[name] = tmp_path / f'{name}.json'
        tokenizer.save(str(paths[name]))
    counter = CompositeTotalTokenCounter.from_files(paths)
    workers = counting.DocumentWorkers()
    try:
        yield counter, workers, frozenset(counter.artifact_sha256.values())
    finally:
        workers._resize(1)


def test_unknown_files_custom_counters_and_changed_settings_keep_original_measurement(readers, monkeypatch):
    counter, workers, hashes = readers
    with workers.for_file(counter) as chosen:
        assert chosen is counter
    monkeypatch.setattr(counting, 'document_tokenizer_digests', lambda: hashes)
    custom = CompositeTotalTokenCounter(encoders=counter._encoders, artifact_sha256=counter.artifact_sha256)
    with workers.for_file(custom) as chosen:
        assert chosen is custom
    tokenizer = counter._encoders['words']
    try:
        tokenizer.enable_padding(length=32)
        with workers.for_file(counter) as chosen:
            assert chosen is counter
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=10)
        with workers.for_file(counter) as chosen:
            assert chosen is counter
    finally:
        tokenizer.no_padding()
        tokenizer.no_truncation()


@pytest.mark.parametrize(('path', 'body'), [
    ('guide.md', '# Title\n\n' + '短い é 👩🏽‍🚀,a! ' * 140 + '\n\n```py\n' + 'print(2)\n' * 70 + '```\n'),
    ('events.jsonl', '{"name":"lift","location":"' + '平台 5, north. ' * 60 + '"}\n{"name":"lift"}\n'),
    ('bus.csv', 'name,route\ntrain,"' + 'café, stop. ' * 60 + '"\nbus,12\n'),
])
def test_indexed_text_ranges_and_identity_match_the_ordinary_reader(readers, monkeypatch, path, body):
    counter, workers, hashes = readers
    reader = file_reader(path, declared=True)
    result = reader.read(body.encode(), path, {})
    packer = pack_records if reader.records else pack_text

    def pack(selected):
        return packer(result, counter=selected, max_total_tokens=64, workspace_id='a', source_path=path)

    expected = pack(counter)
    assert expected.limit is None and len(expected.passages) > 1
    monkeypatch.setattr(counting, 'document_tokenizer_digests', lambda: hashes)
    with workers.for_file(counter) as scoped:
        got = pack(scoped)
    assert got == expected
    for passage in got.passages:
        assert counter.count_total(passage.passage.text) == passage.total_tokens <= 64


def test_file_reader_checks_demand_and_skips_positions_for_whole_paragraphs(readers, monkeypatch, tmp_path):
    counter, _, hashes = readers
    monkeypatch.setattr(counting, 'document_tokenizer_digests', lambda: hashes)
    observed = []
    original = counter.measure_batch

    def measure(texts, **kwargs):
        observed.append(kwargs.get('offset_tokenizer'))
        return original(texts, **kwargs)

    requests = []
    monkeypatch.setattr(counter, 'measure_batch', measure)
    monkeypatch.setattr(file_ingest.DOCUMENT_WORKERS, 'quiet_seconds', lambda timeout: requests.append(timeout) or 1)
    raw = b'First paragraph.\n\nSecond paragraph.\n'
    copy = tmp_path / 'guide.md'
    copy.write_bytes(raw)
    read = file_ingest.packed_files.read_file(
        file_reader(copy.name, declared=True), copy, size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
        source=SimpleNamespace(origin='declared', parser_options={}), source_path=copy.name,
        workspace_id='ws-a', geometry=SimpleNamespace(counter=counter, max_total_tokens=64))
    assert len(read.packed.passages) == 1
    if hasattr(counter._encoders['words'], 'encode_batch_fast'):
        assert requests and not any(observed)
    else:
        assert not requests and counter.offset_tokenizer in observed


def test_repeated_inputs_are_counted_once_per_file_and_eviction_keeps_batch_order(readers, monkeypatch):
    counter, workers, hashes = readers
    monkeypatch.setattr(counting, 'document_tokenizer_digests', lambda: hashes)
    monkeypatch.setattr(DocumentCounter, '_LIMIT', 2048)
    batches = []
    run = workers._totals

    def observe(encoders, width, texts):
        batches.append(tuple(texts))
        return run(encoders, width, texts)

    monkeypatch.setattr(workers, '_totals', observe)
    first = 'a,b;c+d'
    texts = ['', 'word', first, *[f'{i} é é {i} , !!' for i in range(132)], first]
    with workers.for_file(counter) as scoped:
        if not hasattr(counter._encoders['words'], 'encode_batch_fast'):
            assert scoped is counter
            return
        assert scoped.measure_batch([first] * 5) == counter.measure_batch([first] * 5)
        assert scoped.measure_batch(texts) == counter.measure_batch(texts)
        assert sum(batch.count(first) for batch in batches) == 1
        assert max(map(len, batches)) == 64
        assert first not in scoped._totals
        assert 0 < scoped._size <= scoped._LIMIT
    assert not scoped._totals
    with pytest.raises(TimeLimitExceeded), workers.for_file(counter) as second:
        second.measure_batch([first])
        assert batches[-1] == (first,)
        with parsing_budget('guide') as budget:
            budget.deadline = 0
            second.measure_batch(['new'])
    assert not second._totals


def test_worker_limit_respects_affinity_pressure_and_sustained_recovery():
    limit = counting.WorkerLimit()

    def sample(tick, free, cpus=16, reserve=0):
        limit.update(tick, cpus, 16 << 30, free << 20, reserve << 20)
        return limit.width

    assert sample(0, 4096) == 4
    assert [sample(i, free) for i, free in enumerate([1600, 1600, 3500, 1700, 1700, 1700], 1)] == [4, 4, 4, 4, 4, 2]
    assert sample(7, 2100) == 2
    for tick in range(8, 37):
        assert sample(tick, 3000) == 2
    assert sample(37, 3000) == 4
    assert sample(38, 4096, cpus=4) == 2
    assert sample(39, 4000, reserve=4500) == 1
    for tick in range(40, 69):
        assert sample(tick, 4100) == 1
    assert sample(75, 4100) == 1  # The unsampled gap can't establish recovery.
    for tick in range(76, 104):
        assert sample(tick, 4100) == 1
    assert sample(104, 4100) == 2
    assert sample(105, 4100, cpus=3) == 1


def test_worker_limit_samples_once_per_second_and_falls_back_on_missing_memory(monkeypatch):
    import psutil

    now = 1.0
    readings = iter([SimpleNamespace(total=16 << 30, available=5 << 30), None])
    monkeypatch.setattr(counting, 'time', SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(counting, 'available_cpu_count', lambda: 12)
    monkeypatch.setattr(counting, 'ram_reserve_bytes', lambda: 0)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: next(readings))
    limit = counting.WorkerLimit()
    assert limit.current() == 4
    now += 0.5
    assert limit.current() == 4
    now += 0.5
    assert limit.current() == 1


def test_a_request_cannot_extend_the_file_deadline(readers, monkeypatch):
    counter, workers, hashes = readers
    monkeypatch.setattr(counting, 'document_tokenizer_digests', lambda: hashes)
    with workers.for_file(counter) as scoped, parsing_budget('guide') as budget:
        if scoped is counter:
            assert not hasattr(counter._encoders['words'], 'encode_batch_fast')
            return

        def still_busy(timeout):
            if timeout:
                budget.deadline = 0
            return 0.0

        workers.quiet_seconds = still_busy
        with pytest.raises(TimeLimitExceeded):
            scoped.measure_batch(['x' * 200, 'y' * 200])
        assert workers._pool is None


def test_request_yield_is_bounded_per_file_and_does_not_resize_the_machine(readers, monkeypatch):
    counter, workers, hashes = readers
    monkeypatch.setattr(counting, 'document_tokenizer_digests', lambda: hashes)
    monkeypatch.setattr(workers._limit, 'current', lambda: 4)
    now = 0.0
    quiet = 0.0
    waited = []
    monkeypatch.setattr(counting, 'time', SimpleNamespace(monotonic=lambda: now))

    def demand(timeout):
        nonlocal now
        if timeout:
            waited.append(timeout)
            now += timeout
        return quiet

    workers.quiet_seconds = demand
    with workers.for_file(counter) as scoped:
        if scoped is counter:
            assert not hasattr(counter._encoders['words'], 'encode_batch_fast')
            return
        for i in range(2):
            texts = [f'{i} {j} ' * 30 for j in range(70)]
            assert scoped.measure_batch(texts) == counter.measure_batch(texts)
        assert waited == [counting._FILE_YIELD_SECONDS]
        assert workers._pool is None
        quiet = .1
        scoped.measure_batch(['a' * 300, 'b'])
        assert workers._pool is None
        quiet = 1
        scoped.measure_batch(['b' * 300, 'c'])
        assert workers._pool is not None
    quiet = 0
    with workers.for_file(counter) as scoped:
        scoped.measure_batch(['another file'])
    assert waited == [counting._FILE_YIELD_SECONDS] * 2


def test_parallel_files_share_capacity_and_recover_from_a_failed_helper(readers, monkeypatch):
    counter, workers, hashes = readers
    monkeypatch.setattr(counting, 'document_tokenizer_digests', lambda: hashes)
    monkeypatch.setattr(workers._limit, 'current', lambda: 2)
    names = set()
    texts = [f'{i} ,.' * 20 for i in range(85)]
    original = getattr(Tokenizer, 'encode_batch_fast', None)
    failure = True

    def record(self, *args, **kwargs):
        names.add(threading.current_thread())
        if failure and threading.current_thread() is not threading.main_thread():
            raise ArithmeticError('helper failed')
        return original(self, *args, **kwargs)

    if original:
        monkeypatch.setattr(Tokenizer, 'encode_batch_fast', record)
    with workers.for_file(counter) as scoped:
        if scoped is counter:
            assert not hasattr(counter._encoders['words'], 'encode_batch_fast')
            return
        with pytest.raises(ArithmeticError, match='helper failed'):
            scoped.measure_batch(texts)
        assert not scoped._totals
    assert not any(t.is_alive() for t in names if t is not threading.main_thread())
    names.clear()
    failure = False
    expected = counter.measure_batch(texts)
    callers = set()

    def count(_):
        callers.add(threading.current_thread())
        with workers.for_file(counter) as scoped:
            return scoped.measure_batch(texts)

    with ThreadPoolExecutor(max_workers=3) as pool:
        assert list(pool.map(count, range(6))) == [expected] * 6
    helper, = names - callers - {threading.main_thread()}
    monkeypatch.setattr(workers._limit, 'current', lambda: 1)
    assert count(0) == expected
    assert not helper.is_alive()
