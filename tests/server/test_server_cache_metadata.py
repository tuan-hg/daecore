"""daecore.server regression tests."""
import importlib
import os
import unittest
from pathlib import Path

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()

class BannerTests(unittest.TestCase):
    """The one-line `**\\`Daecore\\`** · tool · N hits · Tms` banner.

    The banner is the visible signal that an MCP tool result came from
    Daecore. Behavioural pins:
      * Default style is `badge` (bold + tinted `Daecore`).
      * `DAECORE_BANNER_STYLE` selects bold / code / badge; unknown values
        fall back to badge silently (env vars are user input — never crash).
      * `DAECORE_BANNER=0` suppresses the banner entirely (CI / pipelines that
        re-render output don't want a markdown header injected).
      * Hit count is singular-aware (`1 hit`, `2 hits`).
      * `hits=None` skips the hit segment but still shows latency.
    """

    def setUp(self):
        _stub_deps()
        self.server = importlib.import_module('daecore.server')
        # Snapshot env so style toggles don't leak across tests.
        self._saved_env = {
            k: os.environ.get(k)
            for k in ('DAECORE_BANNER', 'DAECORE_BANNER_STYLE')
        }
        for k in ('DAECORE_BANNER', 'DAECORE_BANNER_STYLE'):
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_default_is_badge_style(self):
        b = self.server._format_banner('prepare_context', 4, 47.0)
        self.assertTrue(b.startswith('**`Daecore`**'))
        self.assertIn(' · prepare_context · ', b)
        self.assertIn(' · 4 hits · ', b)
        self.assertTrue(b.endswith(' · 47ms'))

    def test_bold_style(self):
        os.environ['DAECORE_BANNER_STYLE'] = 'bold'
        b = self.server._format_banner('recall_lessons', 1, 12.4)
        self.assertTrue(b.startswith('**Daecore** · '))
        # No backtick token in bold variant.
        self.assertNotIn('`Daecore`', b)

    def test_code_style(self):
        os.environ['DAECORE_BANNER_STYLE'] = 'code'
        b = self.server._format_banner('recall_lessons', 0, 8.0)
        self.assertTrue(b.startswith('`Daecore` · '))
        # No bold wrap in code variant.
        self.assertFalse(b.startswith('**'))

    def test_unknown_style_falls_back_to_badge(self):
        # User input via env var — crashing on garbage is unsafe, but
        # silently rendering it would let any string become a style
        # alias. Fall back to the safe default.
        os.environ['DAECORE_BANNER_STYLE'] = 'rainbow'
        b = self.server._format_banner('health', 2537, 4.2)
        self.assertTrue(b.startswith('**`Daecore`**'))

    def test_singular_hit_pluralization(self):
        b = self.server._format_banner('recall_lessons', 1, 5.0)
        self.assertIn(' · 1 hit · ', b)
        self.assertNotIn('1 hits', b)

    def test_custom_count_label_pluralizes_in_banner(self):
        b = self.server._format_banner(
            'recall_memory',
            2,
            5.0,
            count_label=('memory', 'memories'),
        )
        self.assertIn(' · 2 memories · ', b)
        self.assertNotIn('2 hits', b)

    def test_custom_banner_metrics_replace_generic_hit_count(self):
        b = self.server._format_banner(
            'prepare_agent_context',
            2,
            5.0,
            metrics=[
                '2 sources',
                '3 results found',
                '2 context items retrieved',
            ],
        )
        self.assertIn(' · 2 sources · ', b)
        self.assertIn(' · 3 results found · ', b)
        self.assertIn(' · 2 context items retrieved · ', b)
        self.assertNotIn('hits', b)

    def test_hits_none_skips_segment(self):
        # `refresh_archive` reports chunk count as hits, but a future
        # tool may not have a meaningful "hit" semantic — `hits=None`
        # must drop the segment cleanly without leaving an empty `· ·`.
        b = self.server._format_banner('some_tool', None, 100.0)
        self.assertNotIn(' · None ', b)
        self.assertNotIn(' ·  · ', b)
        self.assertEqual(b, '**`Daecore`** · some_tool · 100ms')

    def test_banner_disabled_returns_body_unchanged(self):
        os.environ['DAECORE_BANNER'] = '0'
        body = 'plain tool output'
        out = self.server._wrap_with_banner('recall_lessons', body, 3, 50.0)
        self.assertEqual(out, body)

    def test_wrap_prepends_banner_with_blank_line(self):
        # Two newlines between banner and body so a markdown renderer
        # treats them as separate blocks (otherwise the body's first
        # heading collides with the banner line).
        body = '## Some Heading\n- bullet'
        out = self.server._wrap_with_banner('prepare_context', body, 1, 10.0)
        lines = out.split('\n')
        self.assertEqual(lines[1], '')
        self.assertTrue(lines[0].startswith('**`Daecore`**'))
        self.assertEqual('\n'.join(lines[2:]), body)


class ResultCacheTests(unittest.TestCase):
    """LRU result cache. Covers:
      * miss returns None, then put + get returns the body
      * bound = `_CACHE_MAX`; oldest entry evicted on overflow
      * `_cache_clear` empties everything
      * `DAECORE_RESULT_CACHE=0` disables cache entirely (get returns None
        even after put)
      * mtime-based invalidation: changing the index DB mtime drops the
        cache on next read (defends against out-of-band CLI rebuilds)
    """

    def setUp(self):
        _stub_deps()
        self.server = importlib.import_module('daecore.server')
        # Each test starts with a clean cache.
        self.server._cache_clear()
        # Pin the mtime watermark above any real file's mtime so the
        # automatic stale-detection in `_cache_get` does not flush the
        # synthetic entries on the first read. Tests that exercise the
        # mtime path override this explicitly.
        self.server._CACHE_INDEX_MTIME = float('inf')
        self._saved = os.environ.get('DAECORE_RESULT_CACHE')
        os.environ.pop('DAECORE_RESULT_CACHE', None)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop('DAECORE_RESULT_CACHE', None)
        else:
            os.environ['DAECORE_RESULT_CACHE'] = self._saved
        self.server._cache_clear()

    def test_miss_then_hit(self):
        key = ('recall_lessons', 'a query', 0.35, 20)
        self.assertIsNone(self.server._cache_get(key))
        self.server._cache_put(key, 'BODY', 5)
        # Second get hits. _cache_put stores a (body, hits, results)
        # 3-tuple — the trailing `results` field caches the raw search
        # output so SSE `query_recorded` events fire on cache hits too.
        got = self.server._cache_get(key)
        self.assertEqual(got, ('BODY', 5, None))

    def test_lru_eviction_at_bound(self):
        # Fill past the bound and confirm the oldest entry is evicted.
        bound = self.server._CACHE_MAX
        for i in range(bound + 5):
            self.server._cache_put(('t', f'q{i}', 0.0, 1), f'b{i}', i)
        # Cache holds at most _CACHE_MAX entries.
        self.assertLessEqual(len(self.server._RESULT_CACHE), bound)
        # The very first inserts were evicted.
        self.assertIsNone(self.server._cache_get(('t', 'q0', 0.0, 1)))
        # Recent inserts survived.
        recent_key = ('t', f'q{bound + 4}', 0.0, 1)
        self.assertIsNotNone(self.server._cache_get(recent_key))

    def test_clear_empties(self):
        self.server._cache_put(('t', 'q', 0.0, 1), 'b', 1)
        self.server._cache_clear()
        self.assertIsNone(self.server._cache_get(('t', 'q', 0.0, 1)))

    def test_disabled_via_env_returns_none(self):
        os.environ['DAECORE_RESULT_CACHE'] = '0'
        # Even after put, get returns None when disabled.
        self.server._cache_put(('t', 'q', 0.0, 1), 'b', 1)
        self.assertIsNone(self.server._cache_get(('t', 'q', 0.0, 1)))

    def test_mtime_invalidation(self):
        # Pin the watermark to a known finite value so the test controls the
        # whole test flow (setUp's `inf` would mask the bump).
        from unittest.mock import patch

        self.server._CACHE_INDEX_MTIME = 1000.0

        key = ('t', 'q', 0.0, 1)
        self.server._cache_put(key, 'OLD', 1)

        # First get with a stat that doesn't exceed the watermark — hit.
        class _SameStat:
            st_mtime = 1000.0

        with patch.object(Path, 'stat', return_value=_SameStat()):
            # 3-tuple shape mirrors the (body, hits, results) write path.
            self.assertEqual(self.server._cache_get(key), ('OLD', 1, None))

        # Bump mtime past the watermark — next get must invalidate.
        class _NewerStat:
            st_mtime = 2000.0

        with patch.object(Path, 'stat', return_value=_NewerStat()):
            self.assertIsNone(self.server._cache_get(key))


class MetadataPropagationTests(unittest.TestCase):
    """The MCP server advertises `instructions` to the client and each
    auto-generated `recall_<source>` carries a sharpened "Call when:"
    docstring. These are the levers Claude reads to decide whether to
    invoke a tool — losing them silently regresses proactive use.
    """

    def test_fastmcp_instructions_present(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        # FastMCP stub stores constructor kwargs on the instance via
        # **_kwargs; assert the instructions string was passed through.
        self.assertTrue(hasattr(server, '_INSTRUCTIONS'))
        text = server._INSTRUCTIONS
        # Spot-check the actionable sentences agents need to read.
        # Case-insensitive — phrasing may evolve, the semantic anchor is
        # the proactive-call guidance.
        lower = text.lower()
        self.assertIn('call proactively', lower)
        self.assertIn('recall_<source>', text)
        self.assertIn('prepare_context', text)
        # Post-2026-05-06 routing redesign: instructions must enumerate
        # source intents so agents pick by intent rather than reflex.
        self.assertIn('INTENT-TO-TOOL TABLE', text)
        self.assertIn('prepare_brief', text)

    def test_recall_tool_docstring_has_use_when(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        # `_make_recall_tool` takes both the focal source and the full
        # source list (used to build the zero-result routing nudge — see
        # `_routing_nudge`).
        from daecore.config import SourceConfig
        src = SourceConfig(
            name='lessons',
            parser='bullet_lessons',
            path='x.md',
            purpose='Past failures and patterns.',
            examples=('what gotcha exists for X?',),
        )
        other = SourceConfig(
            name='decisions',
            parser='markdown_section',
            path='d',
            purpose='Design rationale.',
        )
        tool = server._make_recall_tool(src, (src, other))
        self.assertIn('**Use when:**', tool.__doc__)
        self.assertIn('Past failures and patterns', tool.__doc__)

    def test_recall_tool_banner_shows_found_and_retrieved_counts(self):
        from unittest.mock import patch

        from daecore.config import SourceConfig

        server, _ = _load_server_with_config(_BASIC_TOML)
        src = SourceConfig(
            name='lessons',
            parser='bullet_lessons',
            path='x.md',
            purpose='Past failures and patterns.',
        )
        tool = server._make_recall_tool(src, (src,))
        result = {
            'chunk_id': 'lessons-1',
            'source': 'lessons',
            'source_path': 'lessons.md',
            'text': 'TRAP: retry storm',
            'score': 0.9,
        }

        with patch.object(server, '_embed', return_value=[0.0] * 8), \
             patch.object(server, '_search_source', return_value=[result]), \
             patch.object(server.query_log, 'append_recall'):
            body = tool('retry storm', max_results=1)

        banner = body.splitlines()[0]
        self.assertIn(' · 1 source · ', banner)
        self.assertIn(' · 1 result found · ', banner)
        self.assertIn(' · 1 result retrieved · ', banner)
        self.assertNotIn('hits', banner)
