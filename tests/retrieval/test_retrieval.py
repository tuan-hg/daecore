"""Query forms share one role-aware model batch; text matching stays deterministic."""
import pytest

from daecore.retrieval.searcher import query_variant_pairs


def test_package_import_does_not_load_search_or_models():
    import subprocess
    import sys

    code = '''
import sys
import daecore.retrieval
heavy = {'numpy', 'onnxruntime', 'torch', 'daecore.retrieval.searcher', 'daecore.server'}
assert not heavy.intersection(sys.modules), sorted(heavy.intersection(sys.modules))
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


class _RecordingEmbedder:
    def __init__(self):
        self.calls = []

    def embed(self, texts, *, input_role):
        batch = list(texts)
        self.calls.append((batch, input_role))
        return [[float(i)] for i in range(len(batch))]


@pytest.mark.parametrize('query', ['', '   '])
def test_empty_query_does_not_load_or_call_the_model(query):
    model = _RecordingEmbedder()
    assert query_variant_pairs(model, query) == []
    assert model.calls == []


@pytest.mark.parametrize('query,expected', [
    ('How do retries work?', ['How do retries work?']),
    ('What was fixed? How should retries work?',
     ['What was fixed? How should retries work?', 'What was fixed', 'How should retries work']),
])
def test_every_form_is_encoded_once_in_one_batch_with_raw_text(query, expected):
    model = _RecordingEmbedder()
    assert query_variant_pairs(model, query) == [(text, [float(i)]) for i, text in enumerate(expected)]
    assert model.calls == [(expected, 'query')]


@pytest.mark.parametrize('returned', [1, 4])
def test_missing_or_extra_model_rows_cannot_shift_query_vectors(returned):
    class Model:
        def embed(self, texts, *, input_role):
            return [[0.] for _ in range(returned)]

    with pytest.raises(ValueError):
        query_variant_pairs(Model(), 'What was fixed? How should retries work?')
