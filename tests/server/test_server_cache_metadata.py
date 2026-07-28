"""daecore.server regression tests."""
import importlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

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
        b = self.server._format_banner('recall_risks', 1, 12.4)
        self.assertTrue(b.startswith('**Daecore** · '))
        # No backtick token in bold variant.
        self.assertNotIn('`Daecore`', b)

    def test_code_style(self):
        os.environ['DAECORE_BANNER_STYLE'] = 'code'
        b = self.server._format_banner('recall_risks', 0, 8.0)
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
        b = self.server._format_banner('recall_risks', 1, 5.0)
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
            'brief',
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
        out = self.server._wrap_with_banner('recall_risks', body, 3, 50.0)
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
        self._index_tmp = tempfile.TemporaryDirectory()
        self._index_path = Path(self._index_tmp.name) / 'index.db'
        with self.server._state._singleton_lock:
            self._previous_config = self.server._state._config
            self.server._state._config = SimpleNamespace(
                index_path=self._index_path,
            )
        self._index_path.write_bytes(b'index-v1')
        # Each test starts with a clean cache.
        self.server._cache_clear()
        self.server.server_cache.mark_index_refreshed(self._index_path)
        self._saved = os.environ.get('DAECORE_RESULT_CACHE')
        os.environ.pop('DAECORE_RESULT_CACHE', None)

    def tearDown(self):
        if self._saved is None:
            os.environ.pop('DAECORE_RESULT_CACHE', None)
        else:
            os.environ['DAECORE_RESULT_CACHE'] = self._saved
        self.server._cache_clear()
        with self.server._state._singleton_lock:
            self.server._state._config = self._previous_config
        self._index_tmp.cleanup()

    def _lookup(self, key):
        return self.server._cache_lookup(key)

    def _get(self, key):
        return self._lookup(key)[0]

    def _put(self, key, body, hits):
        _, identity = self._lookup(key)
        return self.server._cache_put(
            key,
            body,
            hits,
            expected_identity=identity,
        )

    def test_miss_then_hit(self):
        key = ('recall_risks', 'a query', 0.35, 20)
        self.assertIsNone(self._get(key))
        self.assertTrue(self._put(key, 'BODY', 5))
        # Second get hits. _cache_put stores a (body, hits, results)
        # 3-tuple — the trailing `results` field caches the raw search
        # output so SSE `query_recorded` events fire on cache hits too.
        got = self._get(key)
        self.assertEqual(got, ('BODY', 5, None))

    def test_lru_eviction_at_bound(self):
        # Fill past the bound and confirm the oldest entry is evicted.
        bound = self.server._CACHE_MAX
        for i in range(bound + 5):
            self._put(('t', f'q{i}', 0.0, 1), f'b{i}', i)
        # Cache holds at most _CACHE_MAX entries.
        self.assertLessEqual(len(self.server._RESULT_CACHE), bound)
        # The very first inserts were evicted.
        self.assertIsNone(self._get(('t', 'q0', 0.0, 1)))
        # Recent inserts survived.
        recent_key = ('t', f'q{bound + 4}', 0.0, 1)
        self.assertIsNotNone(self._get(recent_key))

    def test_clear_empties(self):
        self._put(('t', 'q', 0.0, 1), 'b', 1)
        self.server._cache_clear()
        self.assertIsNone(self._get(('t', 'q', 0.0, 1)))

    def test_disabled_via_env_returns_none(self):
        os.environ['DAECORE_RESULT_CACHE'] = '0'
        # Even after put, get returns None when disabled.
        self.assertFalse(self._put(('t', 'q', 0.0, 1), 'b', 1))
        self.assertIsNone(self._get(('t', 'q', 0.0, 1)))

    def test_in_generation_database_change_invalidates(self):
        os.utime(self._index_path, (1000.0, 1000.0))
        self.server.server_cache.mark_index_refreshed(self._index_path)

        key = ('t', 'q', 0.0, 1)
        self._put(key, 'OLD', 1)

        # First get at the bound identity is a hit. The 3-tuple mirrors the
        # (body, hits, results) write path.
        self.assertEqual(self._get(key), ('OLD', 1, None))

        # An in-place delta keeps generation=-1 but changes the database
        # fingerprint, so the next get must invalidate.
        os.utime(self._index_path, (2000.0, 2000.0))
        self.assertIsNone(self._get(key))

    def test_generation_flip_invalidates_even_when_file_stats_collide(self):
        from daecore.storage.index_generations import (
            generation_path,
            pointer_path,
        )

        base = self._index_path
        base.unlink()
        fixed_mtime = 1_000_000_000.0

        def publish(generation: int) -> None:
            generation_file = generation_path(base, generation)
            generation_file.write_bytes(b'same-size')
            os.utime(generation_file, (fixed_mtime, fixed_mtime))
            pointer = pointer_path(base)
            pointer.write_text(
                json.dumps({
                    'schema': 1,
                    'generation': generation,
                    'filename': generation_file.name,
                    'created_at': 111.0,
                }),
                encoding='utf-8',
            )
            os.utime(pointer, (fixed_mtime, fixed_mtime))

        publish(1)
        self.server.server_cache.mark_index_refreshed(base)
        key = ('t', 'q', 0.0, 1)
        self._put(key, 'GEN-1', 1)
        self.assertEqual(self._get(key), ('GEN-1', 1, None))

        publish(2)
        self.assertIsNone(self._get(key))

    def test_result_started_on_prior_generation_is_not_cached_after_flip(self):
        from daecore.storage.index_generations import generation_path, pointer_path

        base = self._index_path
        base.unlink()

        def publish(generation: int) -> None:
            generation_file = generation_path(base, generation)
            generation_file.write_bytes(f'gen-{generation}'.encode())
            pointer_path(base).write_text(
                json.dumps({
                    'schema': 1,
                    'generation': generation,
                    'filename': generation_file.name,
                    'created_at': float(generation),
                }),
                encoding='utf-8',
            )

        publish(1)
        key = ('t', 'slow-query', 0.0, 1)
        cached, generation_one_identity = self._lookup(key)
        self.assertIsNone(cached)
        self.assertIsNotNone(generation_one_identity)

        publish(2)
        stored = self.server._cache_put(
            key,
            'GEN-1 RESULT',
            1,
            expected_identity=generation_one_identity,
        )

        self.assertFalse(stored)
        self.assertIsNone(self._get(key))


class MetadataPropagationTests(unittest.TestCase):
    """The MCP server advertises `instructions` to the client, and the
    fixed recall surface is enumerated by intent in the INTENT-TO-TOOL
    TABLE. These are the levers Claude reads to decide whether to invoke a
    tool — losing them silently regresses proactive use.
    """

    def test_fastmcp_instructions_present(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        # MCPServer stub stores constructor kwargs on the instance via
        # **_kwargs; assert the instructions string was passed through.
        self.assertTrue(hasattr(server, '_INSTRUCTIONS'))
        text = server._INSTRUCTIONS
        # Spot-check the actionable V3 policy anchors agents need to read.
        lower = text.lower()
        self.assertIn('route by evidence intent', lower)
        self.assertIn('server owns mechanical preflight', lower)
        # Fixed recall surface: no per-source recall_<name> tools; the
        # instructions enumerate the intent tools by name.
        self.assertIn('recall_decisions', text)
        self.assertIn('recall_risks', text)
        self.assertIn('brief', text)
        # The policy enumerates intent routing so agents choose by evidence
        # relation rather than reflex or broad fan-out.
        self.assertIn('AUP-3', text)
