"""tests/test_server_prepare.py — SRV-006: prepare_context + prepare_brief.

Pins:
  - prepare_context path-traversal rejection (.. escape)
  - prepare_context empty-file graceful behavior
  - prepare_context cache key uses RESOLVED path (same file, different input paths)
  - prepare_brief multi-source result grouping
  - prepare_brief empty_sources annotation when one source returns nothing
  - prepare_brief caching: repeat call returns from cache
"""
import unittest
from pathlib import Path
from unittest.mock import patch

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


def _make_fake_result(source: str, text: str = 'snippet', score: float = 0.85) -> dict:
    return {
        'chunk_id': f'{source}-1',
        'source': source,
        'source_path': f'{source}.md',
        'text': text,
        'score': score,
        'date': '2026-01-01',
    }


# ---------------------------------------------------------------------------
# prepare_context — path-traversal + empty file + cache key
# ---------------------------------------------------------------------------

class PrepareContextPathTraversalTests(unittest.TestCase):
    """prepare_context must reject paths that escape the repo root."""

    def test_dotdot_path_returns_error_not_content(self):
        """A path using '..' components that escape repo_root must hit the security guard.

        The four error strings in `_resolve_context_path` are distinct: only
        `File path must be inside the repo` is the traversal-rejection branch.
        `File not found` is a benign in-repo miss; accepting either would let
        the test pass even if the security check were removed (because the
        target file doesn't exist on this Windows box regardless).
        """
        server, tmp_toml = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        # repo_root == parent of the temp toml file.
        # '../../etc/passwd' chain escapes that dir; on Windows it resolves
        # to C:\etc\passwd, which is outside repo_root → security guard fires.
        result = server.prepare_context('../../etc/passwd')
        self.assertIsInstance(result, str)
        self.assertIn(
            'File path must be inside the repo',
            result,
            msg=f'Expected security rejection but got: {result!r}',
        )
        # Defense-in-depth: definitely no /etc/passwd content.
        self.assertNotIn('root:', result)

    def test_absolute_path_outside_repo_returns_error(self):
        """An absolute path outside repo_root must hit the security guard.

        The chosen system path (hosts file) EXISTS and is readable on Windows.
        Without the security check, a regression would let production read
        and return its contents. Assert both the security-rejection string
        AND non-leakage of common hosts-file substrings.
        """
        server, tmp_toml = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        # Use a well-known system path that exists on Windows and POSIX.
        import sys as _sys
        if _sys.platform == 'win32':
            outside = 'C:\\Windows\\System32\\drivers\\etc\\hosts'
        else:
            outside = '/etc/hosts'
        result = server.prepare_context(outside)
        self.assertIn(
            'File path must be inside the repo',
            result,
            msg=f'Expected security rejection but got: {result!r}',
        )
        # Defense-in-depth: hosts file content must not leak through.
        self.assertNotIn('127.0.0.1', result)
        self.assertNotIn('localhost', result)

    def test_valid_relative_path_inside_repo_proceeds(self):
        """A path inside repo_root that resolves cleanly proceeds past the guard."""
        server, tmp_toml = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        repo_root = Path(tmp_toml).parent
        target = repo_root / 'sample.md'
        target.write_text('# Hello\nThis is a test doc.\n', encoding='utf-8')
        try:
            with patch.object(server, '_embed', return_value=[0.0] * 8), \
                 patch.object(server, '_search_source', return_value=[]), \
                 patch.object(server.query_log, 'append_recall'):
                result = server.prepare_context('sample.md')
            # Should not be an error.
            self.assertNotIn('ERROR', result)
            self.assertNotIn('must be inside', result)
            self.assertIn('sample.md', result)
        finally:
            target.unlink(missing_ok=True)


class PrepareContextEmptyFileTests(unittest.TestCase):
    """prepare_context must handle an empty file gracefully (no crash)."""

    def test_empty_file_returns_graceful_no_context_message(self):
        server, tmp_toml = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        repo_root = Path(tmp_toml).parent
        empty_file = repo_root / 'empty.md'
        empty_file.write_text('', encoding='utf-8')
        try:
            with patch.object(server, '_embed', return_value=[0.0] * 8), \
                 patch.object(server, '_search_source', return_value=[]), \
                 patch.object(server.query_log, 'append_recall'):
                result = server.prepare_context('empty.md')
            # Must return a string (no exception), and must not be a crash traceback.
            self.assertIsInstance(result, str)
            self.assertNotIn('Traceback', result)
            # A graceful zero-result message should appear.
            lower = result.lower()
            self.assertTrue(
                'no related context' in lower or 'empty.md' in lower,
                msg=f'Expected graceful zero-result output, got: {result!r}',
            )
        finally:
            empty_file.unlink(missing_ok=True)


class PrepareContextCacheKeyTests(unittest.TestCase):
    """Cache key uses the RESOLVED path — same content via different inputs shares cache.

    Production code comment (line ~1809):
        'Cache key uses the resolved path string so an absolute and a
        repo-relative reference to the same file share a slot.'
    This is explicitly documented as the intended behavior.
    """

    def test_relative_and_absolute_path_share_cache_slot(self):
        server, tmp_toml = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        repo_root = Path(tmp_toml).parent
        doc = repo_root / 'shared.md'
        doc.write_text('# Title\nSome content about topic.\n', encoding='utf-8')
        try:
            search_calls = []

            def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
                search_calls.append(source_filter)
                return []

            with patch.object(server, '_embed', return_value=[0.0] * 8), \
                 patch.object(server, '_search_source', side_effect=fake_search), \
                 patch.object(server.query_log, 'append_recall'):
                # First call: relative path
                result1 = server.prepare_context('shared.md')
                calls_after_first = len(search_calls)

                # Second call: absolute path to the same file
                result2 = server.prepare_context(str(doc.resolve()))
                calls_after_second = len(search_calls)

            # First call must have triggered searches.
            self.assertGreater(calls_after_first, 0)
            # Second call must NOT trigger additional searches (cache hit).
            self.assertEqual(
                calls_after_second, calls_after_first,
                msg='Absolute path should share cache slot with relative path to same file.',
            )
            # Both results must carry the same body content.
            # The banner wrapper includes an elapsed-time token that differs
            # between a cache-miss call (~Nms) and a cache-hit call (~0ms), so
            # compare the body portion only — strip the first banner line.
            def _strip_banner(s: str) -> str:
                lines = s.splitlines(keepends=True)
                # Banner is the first line starting with '**`Daecore`**'
                if lines and lines[0].startswith('**`Daecore`**'):
                    return ''.join(lines[1:])
                return s

            self.assertEqual(_strip_banner(result1), _strip_banner(result2))
        finally:
            doc.unlink(missing_ok=True)


class PrepareContextBannerTests(unittest.TestCase):
    """prepare_context banner count must describe returned context items."""

    def test_banner_counts_returned_context_items_with_source_denominator(self):
        server, tmp_toml = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        repo_root = Path(tmp_toml).parent
        doc = repo_root / 'banner.md'
        doc.write_text('# Title\nSome content about topic.\n', encoding='utf-8')
        try:
            def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
                return [_make_fake_result(source_filter)]

            with patch.object(server, '_embed', return_value=[0.0] * 8), \
                 patch.object(server, '_search_source', side_effect=fake_search), \
                 patch.object(server.query_log, 'append_recall'):
                result = server.prepare_context('banner.md', max_results=1)

            banner = result.splitlines()[0]
            self.assertIn(' · 2 sources · ', banner)
            self.assertIn(' · 2 results found · ', banner)
            self.assertIn(' · 2 context items retrieved · ', banner)
            self.assertNotIn('hits', banner)
            self.assertNotIn('bullets', banner)
            self.assertIn(
                '**Retrieval:** 2 sources searched; 2 results found; '
                '2 context items retrieved.',
                result,
            )
        finally:
            doc.unlink(missing_ok=True)

    def test_all_per_source_results_are_retrieved_without_total_cap(self):
        server, tmp_toml = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()
        repo_root = Path(tmp_toml).parent
        doc = repo_root / 'per-source.md'
        doc.write_text('# Title\nSome content about topic.\n', encoding='utf-8')
        try:
            def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
                return [
                    _make_fake_result(source_filter, text=f'{source_filter} first'),
                    {
                        **_make_fake_result(source_filter, text=f'{source_filter} second'),
                        'chunk_id': f'{source_filter}-2',
                    },
                ][:top_k]

            with patch.object(server, '_embed', return_value=[0.0] * 8), \
                 patch.object(server, '_search_source', side_effect=fake_search), \
                 patch.object(server.query_log, 'append_recall'):
                result = server.prepare_context(
                    'per-source.md',
                    max_results=2,
                )

            banner = result.splitlines()[0]
            self.assertIn(' · 2 sources · ', banner)
            self.assertIn(' · 4 results found · ', banner)
            self.assertIn(' · 4 context items retrieved · ', banner)
            self.assertIn(
                '**Retrieval:** 2 sources searched; 4 results found; '
                '4 context items retrieved.',
                result,
            )
            self.assertIn('### Relevant Lessons (2)', result)
            self.assertIn('### Relevant Errors (2)', result)
        finally:
            doc.unlink(missing_ok=True)

    def test_default_per_source_visible_cap_is_25(self):
        import inspect
        server, _ = _load_server_with_config(_BASIC_TOML)
        sig = inspect.signature(server.prepare_context)
        self.assertEqual(sig.parameters['max_results'].default, 25)
        self.assertNotIn('max_total', sig.parameters)


# ---------------------------------------------------------------------------
# prepare_brief — multi-source grouping + empty_sources + caching
# ---------------------------------------------------------------------------

class PrepareBriefMultiSourceTests(unittest.TestCase):
    """prepare_brief groups results by source with source label preserved."""

    def test_multi_source_results_appear_in_output_grouped_by_source(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
            # Return one hit per source.
            return [_make_fake_result(source_filter, text=f'text from {source_filter}')]

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', side_effect=fake_search), \
             patch.object(server.query_log, 'append_recall'):
            result = server.prepare_brief('idempotency key strategy')

        # Both source labels should appear as section headers.
        self.assertIn('Lessons', result)
        self.assertIn('Errors', result)
        # Source-specific text should be present.
        self.assertIn('text from lessons', result)
        self.assertIn('text from errors', result)
        banner = result.splitlines()[0]
        self.assertIn(' · 2 sources · ', banner)
        self.assertIn(' · 2 results found · ', banner)
        self.assertIn(' · 2 context items retrieved · ', banner)
        self.assertIn(
            '**Retrieval:** 2 sources searched; 2 results found; '
            '2 context items retrieved.',
            result,
        )

    def test_source_sections_are_labeled_by_source_name(self):
        """Section headers must carry the source label so agents can weigh by category."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
            return [_make_fake_result(source_filter)]

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', side_effect=fake_search), \
             patch.object(server.query_log, 'append_recall'):
            result = server.prepare_brief('circuit breaker')

        # Section headers follow the "### Label (N)" pattern.
        self.assertIn('### Lessons', result)
        self.assertIn('### Errors', result)


class PrepareBriefEmptySourceAnnotationTests(unittest.TestCase):
    """When one source returns nothing, prepare_brief annotates it as empty."""

    def test_empty_source_annotated_in_output(self):
        """Sources that return no results must appear in the 'no hits in:' footer."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
            # Only lessons returns results; errors returns nothing.
            if source_filter == 'lessons':
                return [_make_fake_result('lessons')]
            return []

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', side_effect=fake_search), \
             patch.object(server.query_log, 'append_recall'):
            result = server.prepare_brief('retry budget math')

        # The empty source must be named in the footer annotation.
        self.assertIn('errors', result)
        self.assertIn('no hits in', result.lower())

    def test_all_empty_sources_shows_global_no_context_message(self):
        """When every source returns nothing, the global no-context message appears."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', return_value=[]), \
             patch.object(server.query_log, 'append_recall'):
            result = server.prepare_brief('topic with zero corpus coverage')

        self.assertIn('No related context found across any indexed source', result)


class PrepareBriefCachingTests(unittest.TestCase):
    """prepare_brief must return cached result on repeat call (no re-embedding)."""

    def test_repeat_call_returns_cached_result(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        embed_calls = []
        search_calls = []

        def fake_embed(text):
            embed_calls.append(text)
            return [0.0] * 8

        def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
            search_calls.append(source_filter)
            return [_make_fake_result(source_filter)]

        with patch.object(server, '_embed', side_effect=fake_embed), \
             patch.object(server, '_search_source', side_effect=fake_search), \
             patch.object(server.query_log, 'append_recall'):
            result1 = server.prepare_brief('test caching query')
            embeds_after_first = len(embed_calls)
            searches_after_first = len(search_calls)

            result2 = server.prepare_brief('test caching query')
            embeds_after_second = len(embed_calls)
            searches_after_second = len(search_calls)

        # First call must embed and search.
        self.assertGreater(embeds_after_first, 0)
        self.assertGreater(searches_after_first, 0)

        # Second call must NOT trigger new embed or search (cache hit).
        self.assertEqual(embeds_after_second, embeds_after_first,
                         msg='Cache should prevent re-embedding on repeat call.')
        self.assertEqual(searches_after_second, searches_after_first,
                         msg='Cache should prevent re-searching on repeat call.')

        # Both results must carry the same body content.
        # The banner wrapper includes an elapsed-time token that differs
        # between a cache-miss call (~Nms) and a cache-hit call (~0ms), so
        # compare the body portion only — strip the first banner line.
        def _strip_banner(s: str) -> str:
            lines = s.splitlines(keepends=True)
            if lines and lines[0].startswith('**`Daecore`**'):
                return ''.join(lines[1:])
            return s

        self.assertEqual(_strip_banner(result1), _strip_banner(result2))

    def test_different_query_bypasses_cache(self):
        """A different query string must not return the first query's cached result."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        search_calls = []

        def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
            search_calls.append((_query, source_filter))
            return [_make_fake_result(source_filter, text=f'result for {_query}')]

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', side_effect=fake_search), \
             patch.object(server.query_log, 'append_recall'):
            server.prepare_brief('query alpha')
            calls_after_first = len(search_calls)
            server.prepare_brief('query beta')
            calls_after_second = len(search_calls)

        # Second distinct query must trigger new searches.
        self.assertGreater(calls_after_second, calls_after_first,
                           msg='Different query must bypass cache and run new search.')

    def test_cache_cleared_triggers_fresh_search(self):
        """After _cache_clear, a repeat query must re-execute the search."""
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._cache_clear()

        search_calls = []

        def fake_search(_query, _embedding, *, source_filter, top_k, **_kwargs):
            search_calls.append(source_filter)
            return []

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', side_effect=fake_search), \
             patch.object(server.query_log, 'append_recall'):
            server.prepare_brief('cache-clear test')
            calls_before_clear = len(search_calls)

        server._cache_clear()

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', side_effect=fake_search), \
             patch.object(server.query_log, 'append_recall'):
            server.prepare_brief('cache-clear test')
            calls_after_clear = len(search_calls)

        self.assertGreater(calls_after_clear, calls_before_clear,
                           msg='After _cache_clear, same query must re-run searches.')


if __name__ == '__main__':
    unittest.main()
