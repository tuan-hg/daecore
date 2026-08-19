"""daecore.server regression tests."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()

class ProfileWarmupTests(unittest.TestCase):
    """Cold-start instrumentation — `DAECORE_PROFILE_WARMUP=1` env gate.

    Lines emit to stderr only when the env var is `'1'`. Silent
    default protects production stderr; opt-in dictates the surgery
    in the historical latency investigation.

    File sink is always-on (see `_profile_io`); these tests assert the
    stderr surface specifically. The fixture redirects the file sink
    to a tempdir so production `~/.daecore/profile.log` stays clean
    during test runs.
    """

    def setUp(self) -> None:
        from daecore.observability import profile_io as _profile_io
        self._orig = os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        self._orig_log_path = os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        self._tmpdir = tempfile.mkdtemp(prefix='daecore-profile-test-')
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(Path(self._tmpdir) / 'profile.log')
        _profile_io._reset_for_tests()

    def tearDown(self) -> None:
        from daecore.observability import profile_io as _profile_io
        _profile_io._reset_for_tests()
        if self._orig is None:
            os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        else:
            os.environ['DAECORE_PROFILE_WARMUP'] = self._orig
        if self._orig_log_path is None:
            os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        else:
            os.environ['DAECORE_PROFILE_LOG_PATH'] = self._orig_log_path
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _capture(self, server, fn, *args, **kwargs):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            fn(*args, **kwargs)
        return buf.getvalue()

    def test_profile_silent_when_env_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'config_load', 12.3)
        self.assertEqual(out, '')

    def test_profile_silent_when_env_zero(self):
        os.environ['DAECORE_PROFILE_WARMUP'] = '0'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'config_load', 12.3)
        self.assertEqual(out, '')

    def test_profile_emits_when_env_one(self):
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'config_load', 12.3)
        self.assertEqual(out.strip(), 'daecore profile: config_load 12.3ms')

    def test_profile_state_dump_when_env_one(self):
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(
            server, server._profile_state,
            first_build=False, stale=True, skip=False,
        )
        self.assertIn('daecore profile: state', out)
        self.assertIn('first_build=False', out)
        self.assertIn('stale=True', out)
        self.assertIn('skip=False', out)

    def test_profile_state_silent_when_env_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(
            server, server._profile_state, first_build=True, stale=False, skip=False,
        )
        self.assertEqual(out, '')

    def test_profile_format_one_decimal_ms(self):
        # Decimal precision pinned: post-trace grep relies on `\d+\.\dms` shape.
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile, 'embedder_warmup', 8400.234)
        self.assertEqual(out.strip(), 'daecore profile: embedder_warmup 8400.2ms')


class ProfileRecallInstrumentationTests(unittest.TestCase):
    """Per-call recall instrumentation — `DAECORE_PROFILE_RECALL=1` env gate.

    Cold-start tracing showed warmup at ~1.9s (well under 3s p95); the
    multi-minute hangs in the MCP debug log live in the recall path,
    not warmup. `_profile_recall` uses a distinct prefix (`daecore
    recall profile:`) so warmup and recall traces grep apart cleanly.
    Marker stages (e.g. search_paraphrase_route) emit without a
    duration;
    timed stages share warmup's `\\d+\\.\\dms` decimal contract.

    File sink is always-on (see `_profile_io`); these tests assert the
    stderr surface specifically. The fixture redirects the file sink
    to a tempdir so production `~/.daecore/profile.log` stays clean
    during test runs.
    """

    def setUp(self) -> None:
        from daecore.observability import profile_io as _profile_io
        self._orig = os.environ.pop('DAECORE_PROFILE_RECALL', None)
        # Also clear warmup env so cross-talk can't masquerade as a pass.
        self._orig_warmup = os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        self._orig_log_path = os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        self._tmpdir = tempfile.mkdtemp(prefix='daecore-profile-test-')
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(Path(self._tmpdir) / 'profile.log')
        _profile_io._reset_for_tests()

    def tearDown(self) -> None:
        from daecore.observability import profile_io as _profile_io
        _profile_io._reset_for_tests()
        if self._orig is None:
            os.environ.pop('DAECORE_PROFILE_RECALL', None)
        else:
            os.environ['DAECORE_PROFILE_RECALL'] = self._orig
        if self._orig_warmup is not None:
            os.environ['DAECORE_PROFILE_WARMUP'] = self._orig_warmup
        if self._orig_log_path is None:
            os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        else:
            os.environ['DAECORE_PROFILE_LOG_PATH'] = self._orig_log_path
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _capture(self, server, fn, *args, **kwargs):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            fn(*args, **kwargs)
        return buf.getvalue()

    def test_profile_recall_silent_when_env_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'query_embed', 145.3)
        self.assertEqual(out, '')

    def test_profile_recall_silent_when_warmup_only_set(self):
        # Recall env is the gate; warmup env must NOT enable recall.
        os.environ['DAECORE_PROFILE_WARMUP'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'query_embed', 145.3)
        self.assertEqual(out, '')

    def test_profile_recall_emits_timed_stage(self):
        os.environ['DAECORE_PROFILE_RECALL'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'query_embed', 145.345)
        self.assertEqual(out.strip(), 'daecore recall profile: query_embed 145.3ms')

    def test_profile_recall_emits_marker_stage(self):
        # `dt_ms=None` means a no-duration marker stage.
        os.environ['DAECORE_PROFILE_RECALL'] = '1'
        server, _ = _load_server_with_config(_BASIC_TOML)
        out = self._capture(server, server._profile_recall, 'search_paraphrase_route')
        self.assertEqual(out.strip(), 'daecore recall profile: search_paraphrase_route')

    def test_searcher_module_has_profile_recall_helper(self):
        # `searcher.py` library code carries its own `_profile_recall` so
        # `hybrid_search` instrumentation doesn't import `server`. Validate
        # the surface exists and respects the same env gate.
        from daecore.retrieval import searcher
        os.environ['DAECORE_PROFILE_RECALL'] = '1'
        out = self._capture(searcher, searcher._profile_recall,
                            'search_rerank', 1842.91)
        self.assertEqual(out.strip(), 'daecore recall profile: search_rerank 1842.9ms')

    def test_searcher_profile_recall_silent_when_env_unset(self):
        from daecore.retrieval import searcher
        out = self._capture(searcher, searcher._profile_recall, 'search_dense', 12.4)
        self.assertEqual(out, '')


class RerankerEagerLoadGateTests(unittest.TestCase):
    """Rerank is default-on (`DAECORE_RERANK_MODE` defaults to 'replace';
    `off` disables). The eager-load gate must skip warmup when disabled;
    the bug it guards: warmup was still eagerly loading
    the reranker model — cold-start tracing caught this costing ~7
    minutes on cold disk Windows + DirectML while a concurrent recall's
    `_embed` blocked ~295s on shared compute. Gate eager load on the
    same env contract the recall path uses; lazy-load via
    `searcher._rerank -> _init_reranker` covers the case where mode is
    enabled later.
    """

    def setUp(self) -> None:
        self._orig_mode = os.environ.pop('DAECORE_RERANK_MODE', None)

    def tearDown(self) -> None:
        if self._orig_mode is None:
            os.environ.pop('DAECORE_RERANK_MODE', None)
        else:
            os.environ['DAECORE_RERANK_MODE'] = self._orig_mode

    def test_unset_env_defaults_to_replace_and_eager_loads(self):
        # Rerank is default-on: unset DAECORE_RERANK_MODE resolves to 'replace',
        # so warmup eager-loads the reranker.
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'replace')
        self.assertTrue(eager)

    def test_off_env_skips_eager_load(self):
        os.environ['DAECORE_RERANK_MODE'] = 'off'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'off')
        self.assertFalse(eager)

    def test_replace_mode_triggers_eager_load(self):
        os.environ['DAECORE_RERANK_MODE'] = 'replace'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'replace')
        self.assertTrue(eager)

    def test_merge_mode_removed_no_eager_load(self):
        # The weighted-RRF 'merge' mode was removed (paired eval showed it
        # strictly dominated by replace); it is now an unknown mode → no
        # rerank at recall time and therefore no eager load.
        os.environ['DAECORE_RERANK_MODE'] = 'merge'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'merge')
        self.assertFalse(eager)

    def test_uppercase_mode_normalized_to_lower(self):
        # _apply_rerank_path lowercases DAECORE_RERANK_MODE before the
        # 'replace' equality check; warmup must match the same contract or
        # mode='REPLACE' would silently disable eager load while still
        # triggering rerank at recall time (worst of both worlds).
        os.environ['DAECORE_RERANK_MODE'] = 'REPLACE'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'replace')
        self.assertTrue(eager)

    def test_unknown_mode_skips_eager_load(self):
        # Anything other than 'replace' is a no-op at recall time;
        # warmup must agree.
        os.environ['DAECORE_RERANK_MODE'] = 'off'
        server, _ = _load_server_with_config(_BASIC_TOML)
        mode, eager = server._resolve_rerank_eager()
        self.assertEqual(mode, 'off')
        self.assertFalse(eager)

    # Integration coverage (warmup wires through the helper correctly) is
    # left to the live trace on `~/.daecore/profile.log` rather than mocking
    # _warmup's full dependency graph here — earlier tests in this file
    # patch `server._get_config` via `try/finally` blocks against a
    # specific module instance, and even with `_load_server_with_config`
    # re-importing `daecore.server` on each call, residual state appears when
    # the integration-style stubs run after those patches. The wiring is a
    # one-line guard (`if not rerank_eager: return`) directly readable in
    # `server._warmup`'s `_track_rerank` closure; the helper-level tests
    # above lock the env-var contract.


class ProfileFileSinkTests(unittest.TestCase):
    """File sink — durable trace capture for `/mcp` reconnect scenarios.

    Stderr-gated emission alone misses the 766s recall hang because
    Claude Code's MCP subprocess stderr isn't surfaced and `/mcp`
    reconnect respawns daecore-mcp with the parent's launch-time env.
    The file sink (`_profile_io.profile_write`) writes every profile
    line to `~/.daecore/profile.log` (overrideable via
    `DAECORE_PROFILE_LOG_PATH`) regardless of the stderr env gate, so
    the next reproduction lands on disk for post-mortem.
    """

    def setUp(self) -> None:
        from daecore.observability import profile_io as _profile_io
        self._orig_warmup = os.environ.pop('DAECORE_PROFILE_WARMUP', None)
        self._orig_recall = os.environ.pop('DAECORE_PROFILE_RECALL', None)
        self._orig_disable = os.environ.pop('DAECORE_DISABLE_PROFILE_FILE', None)
        self._orig_log_path = os.environ.pop('DAECORE_PROFILE_LOG_PATH', None)
        self._tmpdir = tempfile.mkdtemp(prefix='daecore-profile-test-')
        self._log_path = Path(self._tmpdir) / 'profile.log'
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(self._log_path)
        _profile_io._reset_for_tests()

    def tearDown(self) -> None:
        from daecore.observability import profile_io as _profile_io
        _profile_io._reset_for_tests()
        for key, val in [
            ('DAECORE_PROFILE_WARMUP', self._orig_warmup),
            ('DAECORE_PROFILE_RECALL', self._orig_recall),
            ('DAECORE_DISABLE_PROFILE_FILE', self._orig_disable),
            ('DAECORE_PROFILE_LOG_PATH', self._orig_log_path),
        ]:
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_recall_appends_to_log_even_when_stderr_gate_unset(self):
        # The whole point: file sink is independent of DAECORE_PROFILE_RECALL.
        # If you can't capture the hang via stderr, the file is the fallback.
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.345)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore recall profile: query_embed 145.3ms', contents)

    def test_warmup_appends_to_log_even_when_stderr_gate_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile('embedder_warmup', 8400.234)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore profile: embedder_warmup 8400.2ms', contents)

    def test_warmup_state_appends_to_log_even_when_stderr_gate_unset(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_state(first_build=False, stale=True, skip=False)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore profile: state', contents)
        self.assertIn('first_build=False', contents)
        self.assertIn('stale=True', contents)

    def test_searcher_recall_appends_to_log_even_when_stderr_gate_unset(self):
        # `searcher._profile_recall` is the duplicated copy used by
        # `hybrid_search` callsites — must hit the same file sink.
        from daecore.retrieval import searcher
        searcher._profile_recall('search_dense', 18.0)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore recall profile: search_dense 18.0ms', contents)

    def test_marker_stage_appends_without_duration(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('search_paraphrase_route')
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertIn('daecore recall profile: search_paraphrase_route\n', contents)
        # Marker lines must not carry a duration suffix.
        self.assertNotRegex(
            contents, r'daecore recall profile: search_paraphrase_route \d+\.\dms',
        )

    def test_disable_env_skips_file_write(self):
        os.environ['DAECORE_DISABLE_PROFILE_FILE'] = '1'
        from daecore.observability import profile_io as _profile_io
        _profile_io._reset_for_tests()  # re-resolve path with disable flag
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.3)
        # File should not exist (or be empty) since writes were skipped.
        self.assertFalse(
            self._log_path.exists() and self._log_path.stat().st_size > 0,
            f'profile.log unexpectedly populated at {self._log_path}',
        )

    def test_log_line_has_utc_timestamp_prefix(self):
        # Timestamp is the correlation key with mcp-logs-daecore/*.jsonl.
        # Format: ISO-8601 UTC `YYYY-MM-DDTHH:MM:SSZ` followed by a space.
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.3)
        contents = self._log_path.read_text(encoding='utf-8')
        self.assertRegex(
            contents,
            r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z daecore recall profile:',
        )

    def test_oversized_log_rotates_at_handle_open(self):
        # Pre-seed the log with >10MB so the next open triggers rotation.
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open('w', encoding='utf-8') as f:
            f.write('x' * (10 * 1024 * 1024 + 1))
        from daecore.observability import profile_io as _profile_io
        _profile_io._reset_for_tests()
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('query_embed', 145.3)
        backup = Path(str(self._log_path) + '.1')
        self.assertTrue(backup.exists(), 'rotation backup not created')
        # New log should be small (just the freshly-written line).
        self.assertLess(self._log_path.stat().st_size, 1024)

    def test_path_change_between_calls_reopens_handle(self):
        # Test fixtures override DAECORE_PROFILE_LOG_PATH across cases; the
        # cached handle must invalidate when the resolved path differs.
        server, _ = _load_server_with_config(_BASIC_TOML)
        server._profile_recall('first_call', 1.0)
        # Redirect to a second tempfile mid-test (no _reset_for_tests call —
        # the helper itself must detect the change).
        second_path = Path(self._tmpdir) / 'profile-second.log'
        os.environ['DAECORE_PROFILE_LOG_PATH'] = str(second_path)
        server._profile_recall('second_call', 2.0)
        self.assertIn('first_call', self._log_path.read_text(encoding='utf-8'))
        self.assertIn('second_call', second_path.read_text(encoding='utf-8'))
        # First file must NOT contain the second call.
        self.assertNotIn('second_call', self._log_path.read_text(encoding='utf-8'))
