"""Work estimates account for text length."""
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
