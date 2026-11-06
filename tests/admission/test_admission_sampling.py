"""Both admission readers feed the same byte-window and text-assembly contract."""
from __future__ import annotations

import builtins

import pytest

from daecore.admission import cascade
from daecore.admission.discovery import Candidate
from daecore.admission.prototypes import RELEASE_BANDS, ProtoScore
from daecore.admission.report import FileVerdict
from daecore.admission.student import STAGE2_ELIGIBLE_PROSE_REASON
from tests.admission._support import _AbstainingStudent


@pytest.fixture
def sampled(monkeypatch):
    samples = []

    class Scorer:
        def __init__(self, *_args, **_kwargs):
            pass

        def score_batch(self, texts):
            samples.extend(texts)
            return [ProtoScore(0.8, 0.1, 0.7, 'admit') for _ in texts]

    monkeypatch.setattr(cascade, 'ProtoScorer', Scorer)
    monkeypatch.setattr(cascade, 'stage1_classify', lambda candidate, _rules:
                        FileVerdict(candidate.rel_path, 'unsure', 'stage1', STAGE2_ELIGIBLE_PROSE_REASON))

    def read(path, *, snapshot):
        samples.clear()
        if snapshot:
            result = cascade.classify_workspace(
                path.parent, student_model=_AbstainingStudent(), embed_fn=lambda texts: [],
                bands=RELEASE_BANDS, reuse_decisions=False,
            )
        else:
            result = cascade.stage3_admit_unsure(
                [Candidate(path, path.name, 8192)], lambda texts: [], bands=RELEASE_BANDS,
            )
        return list(samples), result

    return read


@pytest.mark.parametrize('raw,expected', [
    (b'h' * 2048, 'h' * 2048),
    (b'h' * 2049, 'h' * 1024 + '\n[...]\n' + 'h' * 512 + '\n[...]\n' + 'h' * 498),
    (b'h' * 4096 + b'm' * 2048 + b'l' * 2048,
     'h' * 1024 + '\n[...]\n' + 'm' * 512 + '\n[...]\n' + 'l' * 498),
    (('界' * 3000).encode(),
     '界' * 341 + '\ufffd\n[...]\n' + '界' * 170 + '\ufffd\n[...]\n' + '界' * 170 + '\ufffd'),
], ids=['small', 'boundary', 'interiors', 'multibyte'])
def test_snapshot_and_fallback_preserve_the_same_exact_sample(tmp_path, sampled, raw, expected):
    path = tmp_path / 'record.md'
    path.write_bytes(raw)
    assert sampled(path, snapshot=True)[0] == [expected]
    assert sampled(path, snapshot=False)[0] == [expected]


@pytest.mark.parametrize('failed_offset', [0, 4096, 6144])
def test_fallback_requires_the_head_but_tolerates_a_missing_interior(tmp_path, monkeypatch, sampled, failed_offset):
    path = tmp_path / 'record.md'
    path.write_bytes(b'h' * 4096 + b'm' * 2048 + b'l' * 2048)
    original = builtins.open

    class ReadFault:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return self.stream.__exit__(*exc)

        def seek(self, offset):
            return self.stream.seek(offset)

        def read(self, length):
            if self.stream.tell() == failed_offset:
                raise OSError('sample window unreadable')
            return self.stream.read(length)

    def faulting_open(file, *args, **kwargs):
        stream = original(file, *args, **kwargs)
        return ReadFault(stream) if file == path else stream

    monkeypatch.setattr(builtins, 'open', faulting_open)
    samples, _ = sampled(path, snapshot=False)
    expected = [] if failed_offset == 0 else ['h' * 1024 + '\n[...]\n' + ('l' if failed_offset == 4096 else 'm') * 512]
    assert samples == expected


def test_snapshot_io_failure_cannot_reuse_partial_samples(tmp_path, monkeypatch, sampled):
    from daecore import source_capture

    path = tmp_path / 'record.md'
    path.write_text('An operational decision worth retaining.\n' * 200, encoding='utf-8')
    original = source_capture.open_checked_regular

    def faulting_open(file, **kwargs):
        if file == path:
            raise OSError('snapshot unavailable')
        return original(file, **kwargs)

    monkeypatch.setattr(source_capture, 'open_checked_regular', faulting_open)
    samples, report = sampled(path, snapshot=True)
    assert samples == []
    assert report.discovery_inventory.complete is False
    assert report.discovery_inventory.error == 'OSError'
    assert [item.rel_path for item in report.admitted] == [path.name]
    assert report.admitted[0].confidence is None
