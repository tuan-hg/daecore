"""daecore.config — TOML parsing, defaults, env overrides, error paths."""
import os
import tempfile
import unittest
from pathlib import Path

from daecore import config
from tests._config_factory import load_test_config


class LoadConfigTests(unittest.TestCase):
    def setUp(self):
        # Snapshot mutated env vars so tests do not pollute each other.
        self._env_keys = (
            'DAECORE_CONFIG', 'DAECORE_INDEX', 'DAECORE_EMBED_MODEL', 'DAECORE_RERANKER',
            'DAECORE_MCP_RATE_LIMIT_PER_MIN', 'DAECORE_MCP_TOOL_TIMEOUT_SEC',
        )
        self._saved = {k: os.environ.get(k) for k in self._env_keys}
        for k in self._env_keys:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _write(self, content: str) -> Path:
        # mkstemp leaves the FD open; explicitly close so Windows can unlink later.
        fd, name = tempfile.mkstemp(suffix='.toml')
        os.close(fd)
        f = Path(name)
        f.write_text(content, encoding='utf-8')
        self.addCleanup(lambda: f.unlink(missing_ok=True))
        return f

    def test_minimal_config(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\n'
            'name = "docs"\n'
            'path = "docs"\n'
        )
        cfg = load_test_config(f)
        self.assertEqual(len(cfg.sources), 1)
        self.assertEqual(cfg.sources[0].name, 'docs')
        self.assertEqual(cfg.sources[0].parser, 'auto')
        self.assertEqual(cfg.fusion.mode, 'rrf')

    def test_parser_field_is_rejected(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\n'
            'name = "docs"\n'
            'path = "docs"\n'
            'parser = "auto"\n'
        )
        with self.assertRaisesRegex(
            config.ConfigError,
            r"sources\[0\]\.parser is not configurable",
        ):
            load_test_config(f)

    def test_schema_version_mismatch_raises(self):
        f = self._write('schema_version = 999\n[[sources]]\nname = "x"\npath = "x"\n')
        with self.assertRaises(config.ConfigError):
            load_test_config(f)

    def test_missing_sources_raises(self):
        f = self._write('schema_version = 1\n')
        with self.assertRaises(config.ConfigError):
            load_test_config(f)

    def test_duplicate_source_names_raise(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "a"\n'
            '[[sources]]\nname = "x"\npath = "b"\n'
        )
        with self.assertRaises(config.ConfigError):
            load_test_config(f)

    def test_invalid_fusion_mode_raises(self):
        f = self._write(
            'schema_version = 1\n'
            '[fusion]\nmode = "garbage"\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            load_test_config(f)

    def test_retired_model_env_overrides_are_inert(self):
        # DAECORE_EMBED_MODEL / DAECORE_RERANKER retired with the selector
        # sweep: the release manifests are the only model authority.
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        os.environ['DAECORE_EMBED_MODEL'] = 'env-embedder'
        os.environ['DAECORE_RERANKER'] = 'env-reranker'
        try:
            cfg = load_test_config(f)
        finally:
            os.environ.pop('DAECORE_EMBED_MODEL', None)
            os.environ.pop('DAECORE_RERANKER', None)
        self.assertEqual(cfg.embedder_model, config.DEFAULT_EMBED_MODEL)
        self.assertEqual(cfg.reranker_model, config.DEFAULT_RERANKER_MODEL)

    def test_explicit_repo_root_resolves_relative_index_path(self):
        f = self._write(
            'schema_version = 1\n'
            '[index]\npath = "daecore/index.db"\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = load_test_config(f, repo_root=tmp)
            self.assertEqual(cfg.index_path, (Path(tmp) / 'daecore' / 'index.db').resolve())

    def test_retired_tables_are_rejected_with_guidance(self):
        for table in ('graph', 'embedder', 'induce'):
            f = self._write(
                'schema_version = 1\n'
                '[[sources]]\nname = "x"\npath = "x"\n'
                f'[{table}]\nenabled = true\n'
            )
            with self.assertRaises(config.ConfigError) as caught:
                load_test_config(f)
            message = str(caught.exception)
            self.assertIn('retired configuration table', message)
            self.assertIn(table, message)
            self.assertIn('delete the table', message)

    def test_default_fallback_when_no_user_config(self):
        # A fresh home falls back to the packaged authority template — no
        # corpus sources (those live in workspace
        # stanzas), noise ignore defaults carried on the config.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.load_config(repo_root=tmp)
            self.assertEqual(cfg.sources, ())
            self.assertIn('node_modules/', cfg.ignore_patterns)
            self.assertIsNone(cfg.config_path)

    def test_live_reindex_section_parses(self):
        # [live_reindex] owns debounce windows, not the installation switch.
        f = self._write(
            'schema_version = 1\n'
            '[live_reindex]\n'
            'quiet_window_ms = 8000\n'
            'max_wait_ms = 45000\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = load_test_config(f)
        self.assertEqual(cfg.live_reindex.quiet_window_ms, 8000)
        self.assertEqual(cfg.live_reindex.max_wait_ms, 45000)

    def test_posture_trusted_principals_parse_trimmed_and_deduplicated(self):
        f = self._write(
            'schema_version = 1\n'
            '[posture]\n'
            'trusted_principals = [" CodexSandboxUsers ", "S-1-5-21-7-1001", "CodexSandboxUsers"]\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = load_test_config(f)
        self.assertEqual(
            cfg.posture.trusted_principals, ('CodexSandboxUsers', 'S-1-5-21-7-1001'),
        )

    def test_posture_defaults_to_no_declared_principals(self):
        f = self._write('schema_version = 1\n[[sources]]\nname = "x"\npath = "x"\n')
        self.assertEqual(load_test_config(f).posture.trusted_principals, ())

    def test_posture_rejects_an_empty_principal_name(self):
        f = self._write(
            'schema_version = 1\n[posture]\ntrusted_principals = ["Everyone", "  "]\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaisesRegex(Exception, r'posture\.trusted_principals.*empty'):
            load_test_config(f)

    def test_daemon_keep_running_parses(self):
        # [daemon] keep_running must survive as a bool; default is False.
        f = self._write(
            'schema_version = 1\n[daemon]\nkeep_running = true\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        self.assertIs(load_test_config(f).daemon.keep_running, True)

    def test_daemon_idle_timeout_is_retired(self):
        # The retired lifetime knob fails naming its precise replacement.
        f = self._write(
            'schema_version = 1\n[daemon]\nidle_timeout_sec = 3600\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaisesRegex(Exception, r'idle_timeout_sec is retired.*keep_running'):
            load_test_config(f)

    def test_mcp_section_parses(self):
        f = self._write(
            'schema_version = 1\n'
            '[mcp]\n'
            'rate_limit_per_min = 7\n'
            'tool_timeout_sec = 12.5\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = load_test_config(f)
        self.assertEqual(cfg.mcp.rate_limit_per_min, 7)
        self.assertEqual(cfg.mcp.tool_timeout_sec, 12.5)

    def test_retired_update_auto_is_rejected(self):
        f = self._write(
            'schema_version = 1\n[update]\nauto = true\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaisesRegex(config.ConfigError, r'update\.auto is retired'):
            load_test_config(f)

    def test_retired_update_auto_reconcile_is_rejected(self):
        # The daemon's automatic-reconciliation executor is retired: migrations
        # are always explicit, so the gate has nothing left to configure and a
        # leftover key must fail loudly instead of silently parsing.
        f = self._write(
            'schema_version = 1\n[update]\nauto_reconcile = false\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaisesRegex(
            config.ConfigError, r'update\.auto_reconcile is retired',
        ):
            load_test_config(f)

    def test_retired_security_table_is_rejected(self):
        # Encryption is mandatory; the [security] opt-in table is retired and
        # must fail closed with guidance instead of silently parsing.
        f = self._write(
            'schema_version = 1\n[security]\nencrypt_at_rest = true\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaisesRegex(config.ConfigError, r'\[security\] is retired'):
            load_test_config(f)

    def test_mcp_rate_limit_per_min_must_be_positive(self):
        f = self._write(
            'schema_version = 1\n[mcp]\nrate_limit_per_min = 0\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            load_test_config(f)

    def test_mcp_tool_timeout_sec_must_be_non_negative(self):
        f = self._write(
            'schema_version = 1\n'
            '[mcp]\n'
            'tool_timeout_sec = -1\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            load_test_config(f)

    def test_retired_scope_table_is_rejected(self):
        for mode in ('strict', 'relaxed', 'all'):
            with self.subTest(mode=mode):
                f = self._write(
                    'schema_version = 1\n'
                    '[scope]\n'
                    f'mode = "{mode}"\n'
                    '[[sources]]\nname = "x"\npath = "x"\n'
                )
                with self.assertRaisesRegex(config.ConfigError, r'\[scope\] is retired'):
                    load_test_config(f)

    def test_retired_memory_home_env_is_inert(self):
        # DAECORE_MEMORY_HOME retired with the selector sweep: memory lives
        # under the installation home; DAECORE_HOME isolates installations.
        import tempfile

        from daecore.paths import home as _home
        saved = os.environ.pop('DAECORE_MEMORY_HOME', None)
        try:
            with tempfile.TemporaryDirectory() as custom_home:
                os.environ['DAECORE_MEMORY_HOME'] = custom_home
                f = self._write(
                    'schema_version = 1\n'
                    '[[sources]]\nname = "x"\npath = "x"\n'
                )
                cfg = load_test_config(f)
                self.assertEqual(
                    cfg.memory_root.resolve(),
                    (_home() / 'memory').resolve(),
                )
        finally:
            os.environ.pop('DAECORE_MEMORY_HOME', None)
            if saved is not None:
                os.environ['DAECORE_MEMORY_HOME'] = saved


class SourceNameValidationTests(unittest.TestCase):
    """`source.name` regex.

    Source names become MCP tool names (`recall_<name>`) and must be
    safe Python identifiers. Mixed case, hyphens, leading digits, and
    overlong names all break the auto-registration in `server.py`.
    """

    def _load(self, name: str):
        fd, fname = tempfile.mkstemp(suffix='.toml')
        os.close(fd)
        Path(fname).write_text(
            'schema_version = 1\n'
            f'[[sources]]\nname = "{name}"\npath = "x"\n',
            encoding='utf-8',
        )
        try:
            return load_test_config(fname)
        finally:
            Path(fname).unlink(missing_ok=True)

    def test_lowercase_and_underscore_accepted(self):
        cfg = self._load('lessons_v2')
        self.assertEqual(cfg.sources[0].name, 'lessons_v2')

    def test_uppercase_rejected(self):
        with self.assertRaises(config.ConfigError):
            self._load('Lessons')

    def test_hyphen_rejected(self):
        with self.assertRaises(config.ConfigError):
            self._load('how-to')

    def test_leading_digit_rejected(self):
        with self.assertRaises(config.ConfigError):
            self._load('3rd_party')

    def test_overlong_name_rejected(self):
        with self.assertRaises(config.ConfigError):
            self._load('a' * 33)  # regex caps at 32 chars + leading letter

    def test_punctuation_rejected(self):
        with self.assertRaises(config.ConfigError):
            self._load('foo.bar')


class IndexSignatureTests(unittest.TestCase):
    """Config-aware staleness via `Config.index_signature()`.

    Without this signature, mtime-only stale checks miss config changes:
    changing a release model manifest, adding a source, or changing
    `parser_options` leaves the index
    "fresh" by mtime even though every chunk was now wrong. Fixed by
    hashing index-affecting fields into daecore_meta.config_hash.

    The signature MUST change when index-affecting fields change AND
    MUST stay stable when only query-time fields change.
    """

    def _build(self, repo_root: str | None = None, **overrides):
        toml = (
            'schema_version = 1\n'
            f'[fusion]\nmode = "{overrides.get("fusion_mode", "rrf")}"\n'
            f'[[sources]]\nname = "{overrides.get("source_name", "docs")}"\n'
            f'path = "{overrides.get("source_path", "docs")}"\n'
        )
        fd, fname = tempfile.mkstemp(suffix='.toml')
        os.close(fd)
        Path(fname).write_text(toml, encoding='utf-8')
        # Pin `repo_root` explicitly so two configs in different temp
        # files don't appear to be in different repos (which would
        # legitimately invalidate the signature).
        effective_root = repo_root or str(Path(tempfile.gettempdir()).resolve())
        try:
            return load_test_config(fname, repo_root=effective_root)
        finally:
            Path(fname).unlink(missing_ok=True)

    def test_signature_stable_for_same_config(self):
        a = self._build()
        b = self._build()
        self.assertEqual(a.index_signature(), b.index_signature())

    def test_signature_changes_when_source_path_changes(self):
        a = self._build()
        b = self._build(source_path='different-docs')
        self.assertNotEqual(a.index_signature(), b.index_signature())

    def test_signature_unchanged_when_fusion_mode_changes(self):
        # Fusion is query-time only.
        a = self._build()
        b = self._build(fusion_mode='tm2c2')
        self.assertEqual(a.index_signature(), b.index_signature())

    def test_signature_changes_when_repo_root_changes(self):
        # Critical security property: two repos with identical
        # `[[sources]]` shapes but different roots MUST produce
        # different signatures so neither can serve the other's chunks
        # if a global index path is shared by accident.
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            a = self._build(repo_root=t1)
            b = self._build(repo_root=t2)
            self.assertNotEqual(a.index_signature(), b.index_signature())


class DefaultIndexPathTests(unittest.TestCase):
    """Global-only index path: the default resolves to the shared
    ``~/.daecore/index.db`` (``daecore.paths.home()/'index.db'``), NOT a
    per-repo path. Cross-repo isolation is now provided by per-row
    ``workspace_id`` tagging on one shared index, not by separate files.

    An explicit legacy ``[index].path`` remains parseable for migration.
    """

    def setUp(self):
        # Snapshot any pre-existing DAECORE_INDEX so tests don't see the
        # caller's environment leak in.
        self._saved_env = os.environ.pop('DAECORE_INDEX', None)

    def tearDown(self):
        if self._saved_env is not None:
            os.environ['DAECORE_INDEX'] = self._saved_env

    def _make_toml(self, body: str) -> str:
        fd, fname = tempfile.mkstemp(suffix='.toml')
        os.close(fd)
        Path(fname).write_text(body, encoding='utf-8')
        return fname

    def test_default_resolves_to_global_home(self):
        from daecore.paths import home
        with tempfile.TemporaryDirectory() as repo:
            fname = self._make_toml(
                'schema_version = 1\n'
                '[[sources]]\nname = "x"\npath = "x"\n'
            )
            try:
                cfg = load_test_config(fname, repo_root=repo)
            finally:
                Path(fname).unlink(missing_ok=True)
            expected = home() / 'index.db'
            self.assertEqual(cfg.index_path.resolve(), expected.resolve())

    def test_two_repos_share_global_default_path(self):
        # Global-only mode: the default index is shared across repos (rows are
        # isolated by workspace_id, not by separate files), so two repos with no
        # explicit [index].path resolve to the SAME default.
        with tempfile.TemporaryDirectory() as r1, tempfile.TemporaryDirectory() as r2:
            fname1 = self._make_toml(
                'schema_version = 1\n[[sources]]\nname = "x"\npath = "x"\n'
            )
            fname2 = self._make_toml(
                'schema_version = 1\n[[sources]]\nname = "x"\npath = "x"\n'
            )
            try:
                a = load_test_config(fname1, repo_root=r1)
                b = load_test_config(fname2, repo_root=r2)
            finally:
                Path(fname1).unlink(missing_ok=True)
                Path(fname2).unlink(missing_ok=True)
            self.assertEqual(a.index_path, b.index_path)

    def test_explicit_toml_path_overrides_default(self):
        # An explicit `[index].path` is honored, even when it points at
        # a global location (the user opted in).
        with tempfile.TemporaryDirectory() as repo:
            fname = self._make_toml(
                'schema_version = 1\n'
                '[index]\npath = "~/.claude/daecore/index.db"\n'
                '[[sources]]\nname = "x"\npath = "x"\n'
            )
            try:
                cfg = load_test_config(fname, repo_root=repo)
            finally:
                Path(fname).unlink(missing_ok=True)
            self.assertNotIn('.daecore', str(cfg.index_path))
            self.assertIn('.claude', str(cfg.index_path))

    def test_retired_index_env_override_is_inert(self):
        # DAECORE_INDEX retired with the selector sweep: only the configured
        # [index].path relocates the index.
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as env_dir:
            fname = self._make_toml(
                'schema_version = 1\n'
                '[index]\npath = "from-toml.db"\n'
                '[[sources]]\nname = "x"\npath = "x"\n'
            )
            env_target = str(Path(env_dir) / 'from-env.db')
            os.environ['DAECORE_INDEX'] = env_target
            try:
                cfg = load_test_config(fname, repo_root=repo)
            finally:
                Path(fname).unlink(missing_ok=True)
                os.environ.pop('DAECORE_INDEX', None)
            self.assertEqual(
                Path(cfg.index_path).resolve(),
                (Path(repo) / 'from-toml.db').resolve(),
            )


if __name__ == '__main__':
    unittest.main()
