"""Time estimates account for text length; visible progress counts real texts."""

import io

import pytest

from daecore.retrieval.build import residency as build_residency


def test_long_first_embed_slice_advances_more_than_raw_item_fraction():
    long_texts = ['L' * 6000 for _ in range(4)]
    short_texts = ['s' * 300 for _ in range(96)]
    all_texts = long_texts + short_texts

    raw_fraction = len(long_texts) / len(all_texts)
    weighted_fraction = (
        sum(build_residency.estimate_embed_progress_units(t) for t in long_texts)
        / sum(build_residency.estimate_embed_progress_units(t) for t in all_texts)
    )

    assert raw_fraction == 0.04
    assert weighted_fraction > 0.12


def test_weighted_eta_does_not_expose_compute_units(monkeypatch):
    from daecore.term.progress import Progress

    clock = [0.0]
    monkeypatch.setattr('daecore.term.progress.time.monotonic', lambda: clock[0])
    output = io.StringIO()
    with Progress('Embedding texts', 10, work_total=1000, stream=output) as progress:
        for elapsed, done, work in [(10, 2, 200), (20, 3, 400), (30, 4, 600), (40, 5, 800)]:
            clock[0] = elapsed
            progress.update(done, work_done=work)
        assert progress._eta_seconds == pytest.approx(10)
        row = progress._render_line(50, '~10s')
        assert '5 / 10' in row
        assert '50%' in row
        assert '800' not in row and '1,000' not in row
    assert '5 / 10' in output.getvalue()
