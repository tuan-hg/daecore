"""A published generation must keep the served classifier anchor.

`classifier_version` records the classifier the STORED DATA carries. Only
`memory reclassify` moves it, writing the index and the store together so
the reconcile registry can compare them.

A build publishes a fresh database. Without an explicit carry-forward the key is
absent from every new generation, the index side reads None while the store side
still holds its value, and the split-brain rule collapses that mismatch to None —
which never equals the package version. The result is a refresh that permanently
demands a full store-wide restamp nothing needs, and running the restamp only
re-anchors the CURRENT generation, so the next refresh asks again.
"""
from __future__ import annotations

from daecore.reconcile import resolve_classifier_fingerprint as _resolve_classifier_fingerprint
from daecore.retrieval.build.pipeline import _carry_classifier_anchor
from daecore.storage.index import chunk_projection, connections, metadata

DIM = 8


def _db(tmp_path, name):
    conn = connections.open_db(tmp_path / name)
    chunk_projection.init_schema(conn, embed_dim=DIM)
    return conn


def test_anchor_is_carried_from_the_served_generation(tmp_path):
    serving = _db(tmp_path, 'serving.db')
    candidate = _db(tmp_path, 'candidate.db')
    metadata.set_meta(serving, 'classifier_version', 'mb5-v0-interim')

    _carry_classifier_anchor(candidate, serving)

    assert metadata.get_meta(candidate, 'classifier_version') == 'mb5-v0-interim'


def test_carried_anchor_stops_the_permanent_false_reclassify(tmp_path):
    """The end-to-end consequence: index and store agree, so no drift."""
    serving = _db(tmp_path, 'serving.db')
    candidate = _db(tmp_path, 'candidate.db')
    store_anchor = 'mb5-v0-interim'
    metadata.set_meta(serving, 'classifier_version', store_anchor)

    # Before the carry-forward the new generation has no anchor at all.
    assert _resolve_classifier_fingerprint(
        metadata.get_meta(candidate, 'classifier_version'), store_anchor, True, has_store=True,
    ) is None, 'a missing index anchor must read as drift'

    _carry_classifier_anchor(candidate, serving)

    assert _resolve_classifier_fingerprint(
        metadata.get_meta(candidate, 'classifier_version'), store_anchor, True, has_store=True,
    ) == store_anchor, 'a carried anchor must agree with the store'


def test_absent_serving_anchor_stays_absent(tmp_path):
    """First build, or a generation older than the carry-forward.

    Leaving it absent reads as drift, which is the safe direction: it asks for
    a reconcile rather than asserting one already happened.
    """
    serving = _db(tmp_path, 'serving.db')
    candidate = _db(tmp_path, 'candidate.db')

    _carry_classifier_anchor(candidate, serving)

    assert metadata.get_meta(candidate, 'classifier_version') is None


def test_no_serving_generation_is_a_noop(tmp_path):
    candidate = _db(tmp_path, 'candidate.db')
    _carry_classifier_anchor(candidate, None)
    assert metadata.get_meta(candidate, 'classifier_version') is None


def test_a_probe_failure_never_fails_the_build(tmp_path):
    candidate = _db(tmp_path, 'candidate.db')

    class _Broken:
        def execute(self, *a, **k):
            raise RuntimeError('unreadable serving generation')

    _carry_classifier_anchor(candidate, _Broken())  # must not raise
    assert metadata.get_meta(candidate, 'classifier_version') is None
