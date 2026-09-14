"""Query forms share one role-aware model batch; text matching stays deterministic."""
import unittest

import pytest

from daecore.retrieval import matches_substring_for, query_variant_pairs


def test_package_and_matching_phrase_do_not_load_search_or_models():
    import subprocess
    import sys

    code = '''
import sys
from daecore.retrieval import matches_substring_for
assert matches_substring_for('  A useful phrase\\n\\nMore detail') == 'A useful phrase'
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


class MatchesSubstringForTests(unittest.TestCase):
    """matches_substring_for — signature is (content: str | None) -> str.

    Returns the first line of the first paragraph, stripped, capped at 120 chars.

    NOTE: The audit plan's skeleton assumed an index parameter for in-range /
    out-of-range slice behaviour. The actual production signature takes a single
    content string with no index — see retrieval.py lines 35-42. Tests below
    pin the real behaviour.
    """

    def test_none_returns_empty_string(self):
        self.assertEqual(matches_substring_for(None), "")

    def test_empty_string_returns_empty_string(self):
        self.assertEqual(matches_substring_for(""), "")

    def test_whitespace_only_returns_empty_string(self):
        self.assertEqual(matches_substring_for("   \n  "), "")

    def test_single_line_under_120_returned_trimmed(self):
        self.assertEqual(matches_substring_for("  hello world  "), "hello world")

    def test_multiline_first_paragraph_returns_first_line_only(self):
        content = "line one\nline two\nline three"
        self.assertEqual(matches_substring_for(content), "line one")

    def test_multiple_paragraphs_returns_first_line_of_first_paragraph(self):
        content = "para one line one\npara one line two\n\npara two line one"
        self.assertEqual(matches_substring_for(content), "para one line one")

    def test_content_over_120_chars_truncated_to_120(self):
        long_line = "x" * 200
        result = matches_substring_for(long_line)
        self.assertEqual(len(result), 120)
        self.assertEqual(result, "x" * 120)

    def test_exactly_120_chars_not_truncated(self):
        line = "a" * 120
        self.assertEqual(matches_substring_for(line), line)

    def test_121_chars_truncated_to_120(self):
        line = "a" * 121
        result = matches_substring_for(line)
        self.assertEqual(len(result), 120)


if __name__ == "__main__":
    unittest.main()
