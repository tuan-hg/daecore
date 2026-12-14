"""A volatile vector hint cannot replace canonical publication authority."""
import numpy as np
import pytest

from daecore.server._embedding_handoff import EmbeddingHandoff


def put(owner, content='exact text', identity=('session', 0), vector=None):
    return owner.put(content, identity, np.array([1., 2.], dtype=np.float32) if vector is None else vector,
                     dimension=2, record_id='record')


def test_single_use_hint_keeps_exact_content_bytes_and_vector_bytes():
    owner = EmbeddingHandoff()
    original = np.array([1., 2.], dtype=np.float32)
    assert put(owner, 'é\r\ntext', vector=original)
    original[:] = 99
    for other in ('é\ntext', 'e\u0301\r\ntext', '\ufeffé\r\ntext'):
        assert owner.take(other, ('session', 0), dimension=2) is None
    result = owner.take('é\r\ntext', ('session', 0), dimension=2)
    assert result.tobytes() == np.array([1., 2.], dtype=np.float32).tobytes()
    assert owner.take('é\r\ntext', ('session', 0), dimension=2) is None


@pytest.mark.parametrize('identity', [None, ('session', 1), ('other-artifact', 0)])
def test_unknown_or_changed_execution_contract_recomputes(identity):
    owner = EmbeddingHandoff()
    put(owner)
    assert owner.take('exact text', identity, dimension=2) is None
    assert owner.snapshot()['entries'] == 0


@pytest.mark.parametrize('vector', [[float('nan'), 2.], [float('inf'), 2.], [[1., 2.]], [1.], ['x', 'y']])
def test_invalid_vector_is_never_handed_off(vector):
    owner = EmbeddingHandoff()
    assert not put(owner, vector=vector)
    assert owner.take('exact text', ('session', 0), dimension=2) is None


def test_work_prunes_expired_hints_and_enforces_both_bounds():
    clock = [10.]
    owner = EmbeddingHandoff(max_bytes=64, max_entries=2, max_age=5, clock=lambda: clock[0])
    for content in ('first', 'second', 'third'):
        put(owner, content)
    assert owner.snapshot()['entries'] == 2
    assert owner.snapshot()['bytes'] <= 64
    assert owner.take('first', ('session', 0), dimension=2) is None
    clock[0] += 6
    put(owner, 'fresh')
    assert owner.snapshot()['entries'] == 1
    assert not put(owner, 'x' * 100)
    assert owner.snapshot()['entries'] == 1
    assert owner.take('fresh', ('session', 0), dimension=3) is None
    assert owner.snapshot()['entries'] == 0


def test_removal_and_shutdown_leave_no_hints():
    owner = EmbeddingHandoff()
    put(owner)
    put(owner, 'another memory', vector=np.array([3., 4.], dtype=np.float32))
    owner.discard_record('record')
    assert owner.snapshot()['entries'] == 0
    owner.close()
    assert not put(owner, 'late')
    assert owner.snapshot()['entries'] == owner.snapshot()['bytes'] == 0
