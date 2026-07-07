"""Cost-weighted ingest progress keeps ETA honest on longest-first rebuilds.

The embed pass intentionally runs longest chunks first so DirectML sees
homogeneous batches. A raw item-count bar then samples the most expensive 4% of
the corpus first and extrapolates a pessimistic whole-run ETA. These tests pin
the progress accounting to estimated compute cost rather than raw item count.
"""

import daecore.retrieval.indexer as ix


def test_long_first_embed_slice_advances_more_than_raw_item_fraction():
    long_texts = ['L' * 6000 for _ in range(4)]
    short_texts = ['s' * 300 for _ in range(96)]
    all_texts = long_texts + short_texts

    raw_fraction = len(long_texts) / len(all_texts)
    weighted_fraction = (
        sum(ix._estimate_embed_progress_units(t) for t in long_texts)
        / sum(ix._estimate_embed_progress_units(t) for t in all_texts)
    )

    assert raw_fraction == 0.04
    assert weighted_fraction > 0.12


def test_classifier_work_counts_more_than_a_short_embed_chunk():
    short_embed = ix._estimate_embed_progress_units('short text')
    one_classifier_text = ix._estimate_classify_progress_units(1)

    assert one_classifier_text > short_embed


def test_memory_progress_units_follow_record_content_length():
    class Rec:
        def __init__(self, content, state='active'):
            self.content = content
            self.state = state

    weights = ix._memory_embed_progress_units(
        [Rec('x' * 6000), Rec('tiny'), Rec('cached'), Rec('retired', 'superseded')],
        {'cached': [0.0]},
    )

    assert set(weights) == {'x' * 6000, 'tiny'}
    assert weights['x' * 6000] > weights['tiny']
