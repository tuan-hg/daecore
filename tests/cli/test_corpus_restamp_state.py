"""Corpus-restamp state distinguishes healthy, advised, and inapplicable."""
from unittest import mock

from daecore.cli import drift_commands as rc


def test_restamp_state_partitions_the_three_shapes():
    def _state(*, anchor, has_index, staged):
        with mock.patch.object(
            rc, '_index_fingerprints', return_value=({}, anchor, has_index),
        ), mock.patch.object(
            rc, '_classifier_bundle_staged', return_value=staged,
        ):
            return rc.corpus_restamp_state(object())

    assert _state(anchor=None, has_index=True, staged=True)[0] == 'advised'
    assert _state(anchor='mb5-v0-interim', has_index=True, staged=True) == (
        'stamped', 'mb5-v0-interim',
    )
    assert _state(anchor=None, has_index=False, staged=True) == ('not-applicable', None)
    assert _state(anchor=None, has_index=True, staged=False) == ('not-applicable', None)
