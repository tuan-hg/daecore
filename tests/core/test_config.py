"""daecore.config — TOML parsing, defaults, env overrides, error paths."""
import os
import tempfile
import unittest
from pathlib import Path

from daecore import config


class LoadConfigTests(unittest.TestCase):
    def setUp(self):
        # Snapshot mutated env vars so tests do not pollute each other.
        self._env_keys = (
            'DAECORE_CONFIG', 'DAECORE_INDEX', 'DAECORE_EMBED_MODEL', 'DAECORE_RERANKER',
            'DAECORE_MCP_RATE_LIMIT_PER_MIN', 'DAECORE_MCP_TOOL_TIMEOUT_SEC',
            'DAECORE_ENCRYPT_AT_REST',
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
        # FLAGGED (Rule C): parser = "markdown_section" in TOML is ignored
        # post-cutover (forced to "auto"); expected value updated accordingly.
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\n'
            'name = "docs"\n'
            'path = "docs"\n'
            'parser = "markdown_section"\n'
        )
        cfg = config.load_config(f)
        self.assertEqual(len(cfg.sources), 1)
        self.assertEqual(cfg.sources[0].name, 'docs')
        self.assertEqual(cfg.sources[0].parser, 'auto')
        self.assertEqual(cfg.fusion.mode, 'rrf')

    def test_schema_version_mismatch_raises(self):
        f = self._write('schema_version = 999\n[[sources]]\nname = "x"\npath = "x"\n')
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_missing_sources_raises(self):
        f = self._write('schema_version = 1\n')
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_duplicate_source_names_raise(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "a"\n'
            '[[sources]]\nname = "x"\npath = "b"\n'
        )
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_invalid_fusion_mode_raises(self):
        f = self._write(
            'schema_version = 1\n'
            '[fusion]\nmode = "garbage"\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_induce_defaults_when_section_missing(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = config.load_config(f)
        # Defaults must come from `InduceConfig()` — pinning literal
        # values here would force a doc/test edit every time the
        # dataclass default moves (e.g. 2026-05-13 dirty-corpus measure
        # dropped the floor 0.70 → 0.20).
        defaults = config.InduceConfig()
        self.assertFalse(cfg.induce.enabled)
        self.assertEqual(
            cfg.induce.confidence_threshold, defaults.confidence_threshold,
        )
        self.assertEqual(cfg.induce.min_corpus_size, defaults.min_corpus_size)
        self.assertFalse(cfg.induce.reinduce_on_index)

    def test_induce_section_overrides(self):
        f = self._write(
            'schema_version = 1\n'
            '[induce]\n'
            'enabled = true\n'
            'confidence_threshold = 0.85\n'
            'min_corpus_size = 5\n'
            'reinduce_on_index = true\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = config.load_config(f)
        self.assertTrue(cfg.induce.enabled)
        self.assertEqual(cfg.induce.confidence_threshold, 0.85)
        self.assertEqual(cfg.induce.min_corpus_size, 5)
        self.assertTrue(cfg.induce.reinduce_on_index)

    def test_induce_threshold_out_of_range_raises(self):
        for bad in (1.5, -0.1):
            f = self._write(
                'schema_version = 1\n'
                f'[induce]\nconfidence_threshold = {bad}\n'
                '[[sources]]\nname = "x"\npath = "x"\n'
            )
            with self.subTest(threshold=bad):
                with self.assertRaises(config.ConfigError):
                    config.load_config(f)

    def test_induce_min_corpus_zero_raises(self):
        f = self._write(
            'schema_version = 1\n'
            '[induce]\nmin_corpus_size = 0\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_env_overrides_apply(self):
        f = self._write(
            'schema_version = 1\n'
            '[embedder]\nmodel = "from-toml-embedder"\n'
            '[reranker]\nmodel = "from-toml-reranker"\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        os.environ['DAECORE_EMBED_MODEL'] = 'env-embedder'
        os.environ['DAECORE_RERANKER'] = 'env-reranker'
        cfg = config.load_config(f)
        self.assertEqual(cfg.embedder_model, 'env-embedder')
        self.assertEqual(cfg.reranker_model, 'env-reranker')

    def test_explicit_repo_root_resolves_relative_index_path(self):
        f = self._write(
            'schema_version = 1\n'
            '[index]\npath = "daecore/index.db"\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.load_config(f, repo_root=tmp)
            self.assertEqual(cfg.index_path, (Path(tmp) / 'daecore' / 'index.db').resolve())

    def test_graph_config_and_patterns(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
            '[graph]\nenabled = true\n'
            '[[graph.patterns]]\ntype = "code"\nregex = "ID-[0-9]+"\n'
            '[[graph.patterns]]\ntype = "path"\nregex = "docs/.+\\\\.md"\n'
        )
        cfg = config.load_config(f)
        self.assertTrue(cfg.graph.enabled)
        self.assertEqual(len(cfg.graph.patterns), 2)
        self.assertEqual(cfg.graph.patterns[0].type, 'code')

    def test_invalid_graph_ref_type_raises(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
            '[[graph.patterns]]\ntype = "garbage"\nregex = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_default_fallback_when_no_user_config(self):
        # cwd has no daecore.toml AND no DAECORE_CONFIG env. Should fall back to package default.
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config.load_config(repo_root=tmp)
            self.assertEqual(len(cfg.sources), 1)
            self.assertEqual(cfg.sources[0].name, 'docs')
            self.assertEqual(cfg.sources[0].parser, 'auto')
            self.assertIsNone(cfg.config_path)

    # `cfg.embedder_model` / `cfg.reranker_model` must reflect the TOML
    # at runtime. A prior regression silently ignored the TOML when the
    # env var was unset because code paths only read `DAECORE_EMBED_MODEL`.
    # Fix threaded config through `make_embedder` / `make_reranker` /
    # `SemanticSearcher`. Test the reading half here; the threading half
    # is covered by smoke runs.
    def test_toml_model_honored_when_env_unset(self):
        f = self._write(
            'schema_version = 1\n'
            '[embedder]\nmodel = "BAAI/bge-base-en-v1.5"\n'
            '[reranker]\nmodel = "jinaai/jina-reranker-v1-turbo-en"\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = config.load_config(f)
        self.assertEqual(cfg.embedder_model, 'BAAI/bge-base-en-v1.5')
        self.assertEqual(cfg.reranker_model, 'jinaai/jina-reranker-v1-turbo-en')

    def test_live_reindex_section_parses(self):
        # [live_reindex] enabled + per-file debounce windows round-trip.
        f = self._write(
            'schema_version = 1\n'
            '[live_reindex]\n'
            'enabled = true\n'
            'quiet_window_ms = 8000\n'
            'max_wait_ms = 45000\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = config.load_config(f)
        self.assertIs(cfg.live_reindex.enabled, True)
        self.assertEqual(cfg.live_reindex.quiet_window_ms, 8000)
        self.assertEqual(cfg.live_reindex.max_wait_ms, 45000)

    def test_daemon_idle_timeout_sec_parses(self):
        # [daemon] idle_timeout_sec must survive as an int, not None.
        f = self._write(
            'schema_version = 1\n'
            '[daemon]\n'
            'idle_timeout_sec = 3600\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = config.load_config(f)
        self.assertEqual(cfg.daemon.idle_timeout_sec, 3600)
        self.assertIsInstance(cfg.daemon.idle_timeout_sec, int)

    def test_update_mcp_and_security_sections_parse(self):
        f = self._write(
            'schema_version = 1\n'
            '[update]\n'
            'auto = true\n'
            '[mcp]\n'
            'rate_limit_per_min = 7\n'
            'tool_timeout_sec = 12.5\n'
            '[security]\n'
            'encrypt_at_rest = true\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = config.load_config(f)
        self.assertIs(cfg.update.auto, True)
        self.assertEqual(cfg.mcp.rate_limit_per_min, 7)
        self.assertEqual(cfg.mcp.tool_timeout_sec, 12.5)
        self.assertIs(cfg.security.encrypt_at_rest, True)

    def test_security_encrypt_at_rest_defaults_on_for_loaded_config(self):
        f = self._write(
            'schema_version = 1\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        cfg = config.load_config(f)
        self.assertIs(cfg.security.encrypt_at_rest, True)

    def test_mcp_rate_limit_per_min_must_be_positive(self):
        f = self._write(
            'schema_version = 1\n'
            '[mcp]\n'
            'rate_limit_per_min = 0\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_mcp_tool_timeout_sec_must_be_non_negative(self):
        f = self._write(
            'schema_version = 1\n'
            '[mcp]\n'
            'tool_timeout_sec = -1\n'
            '[[sources]]\nname = "x"\npath = "x"\n'
        )
        with self.assertRaises(config.ConfigError):
            config.load_config(f)

    def test_scope_explicit_mode_beats_auto_detect(self):
        # An explicit [scope] mode must win over auto-detect and must
        # set _auto_detected = False.
        for mode in ('strict', 'relaxed', 'all'):
            with self.subTest(mode=mode):
                f = self._write(
                    'schema_version = 1\n'
                    '[scope]\n'
                    f'mode = "{mode}"\n'
                    '[[sources]]\nname = "x"\npath = "x"\n'
                )
                cfg = config.load_config(f)
                self.assertEqual(cfg.scope.mode, mode)
                self.assertFalse(
                    cfg.scope._auto_detected,
                    'explicit [scope] mode must not be marked auto-detected',
                )

    def test_daecore_memory_home_env_overrides_memory_root(self):
        # DAECORE_MEMORY_HOME env var must steer config.memory_root.
        import tempfile
        saved = os.environ.pop('DAECORE_MEMORY_HOME', None)
        try:
            with tempfile.TemporaryDirectory() as custom_home:
                os.environ['DAECORE_MEMORY_HOME'] = custom_home
                f = self._write(
                    'schema_version = 1\n'
                    '[[sources]]\nname = "x"\npath = "x"\n'
                )
                cfg = config.load_config(f)
                self.assertEqual(
                    cfg.memory_root.resolve(),
                    Path(custom_home).expanduser().resolve(),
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
            return config.load_config(fname)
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
    swapping the embedder, adding a source, or changing `parser_options`
    leaves the index
    "fresh" by mtime even though every chunk was now wrong. Fixed by
    hashing index-affecting fields into daecore_meta.config_hash.

    The signature MUST change when index-affecting fields change AND
    MUST stay stable when only query-time fields change.
    """

    def _build(self, repo_root: str | None = None, **overrides):
        toml = (
            'schema_version = 1\n'
            f'[embedder]\nmodel = "{overrides.get("embedder", "BAAI/bge-base-en-v1.5")}"\n'
            f'[reranker]\nmodel = "{overrides.get("reranker", "jinaai/jina-reranker-v1-turbo-en")}"\n'
            f'[fusion]\nmode = "{overrides.get("fusion_mode", "rrf")}"\n'
            f'[[sources]]\nname = "{overrides.get("source_name", "docs")}"\n'
            f'path = "{overrides.get("source_path", "docs")}"\n'
            f'parser = "{overrides.get("parser", "auto")}"\n'
        )
        fd, fname = tempfile.mkstemp(suffix='.toml')
        os.close(fd)
        Path(fname).write_text(toml, encoding='utf-8')
        # Pin `repo_root` explicitly so two configs in different temp
        # files don't appear to be in different repos (which would
        # legitimately invalidate the signature).
        effective_root = repo_root or str(Path(tempfile.gettempdir()).resolve())
        try:
            return config.load_config(fname, repo_root=effective_root)
        finally:
            Path(fname).unlink(missing_ok=True)

    def test_signature_stable_for_same_config(self):
        a = self._build()
        b = self._build()
        self.assertEqual(a.index_signature(), b.index_signature())

    def test_signature_changes_when_embedder_changes(self):
        a = self._build()
        b = self._build(embedder='daecore/custom-lora')
        self.assertNotEqual(a.index_signature(), b.index_signature())

    def test_signature_changes_when_source_path_changes(self):
        a = self._build()
        b = self._build(source_path='different-docs')
        self.assertNotEqual(a.index_signature(), b.index_signature())

    def test_signature_stable_when_toml_parser_value_differs(self):
        # FLAGGED (Rule C/H): post-cutover the loader forces parser='auto' regardless
        # of the TOML value; two configs with different TOML parser strings both
        # resolve to 'auto' and therefore produce the same signature.
        a = self._build()
        b = self._build(parser='markdown_h1_h2')
        self.assertEqual(a.index_signature(), b.index_signature())

    def test_signature_unchanged_when_reranker_changes(self):
        # Reranker is query-time only — swapping it doesn't invalidate the index.
        a = self._build()
        b = self._build(reranker='BAAI/bge-reranker-base')
        self.assertEqual(a.index_signature(), b.index_signature())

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


class IndexSignatureInduceTests(unittest.TestCase):
    """`[induce]` / `[induce.classifier]` / sidecar changes invalidate the index.

    Those settings drive what fields/spans get persisted into chunks. If
    they aren't hashed, a DB built under `induce.enabled = false` would
    keep being served as "fresh" after the user flips induction on,
    serving chunks with no `induced_spans` while the new code path
    expects them.
    """

    def _build_with_induce(
        self,
        *,
        repo_root: str,
        induce_block: str = '',
    ) -> 'config.Config':
        toml = (
            'schema_version = 1\n'
            '[[sources]]\nname = "docs"\npath = "docs"\n'
        ) + induce_block
        fd, fname = tempfile.mkstemp(suffix='.toml')
        os.close(fd)
        Path(fname).write_text(toml, encoding='utf-8')
        try:
            return config.load_config(fname, repo_root=repo_root)
        finally:
            Path(fname).unlink(missing_ok=True)

    def test_signature_changes_when_induce_enabled_flips(self):
        with tempfile.TemporaryDirectory() as t:
            off = self._build_with_induce(repo_root=t)
            on = self._build_with_induce(
                repo_root=t,
                induce_block='[induce]\nenabled = true\n',
            )
            self.assertNotEqual(off.index_signature(), on.index_signature())

    def test_signature_changes_when_induce_threshold_changes(self):
        with tempfile.TemporaryDirectory() as t:
            a = self._build_with_induce(
                repo_root=t,
                induce_block='[induce]\nconfidence_threshold = 0.2\n',
            )
            b = self._build_with_induce(
                repo_root=t,
                induce_block='[induce]\nconfidence_threshold = 0.8\n',
            )
            self.assertNotEqual(a.index_signature(), b.index_signature())

    def test_signature_changes_when_classifier_bundle_path_changes(self):
        with tempfile.TemporaryDirectory() as t:
            a = self._build_with_induce(
                repo_root=t,
                induce_block=(
                    '[induce.classifier]\nenabled = true\n'
                    'bundle_path = ".daecore/lora-p5a"\n'
                ),
            )
            b = self._build_with_induce(
                repo_root=t,
                induce_block=(
                    '[induce.classifier]\nenabled = true\n'
                    'bundle_path = ".daecore/lora-p5b"\n'
                ),
            )
            self.assertNotEqual(a.index_signature(), b.index_signature())

    def test_signature_changes_when_classifier_score_threshold_changes(self):
        with tempfile.TemporaryDirectory() as t:
            a = self._build_with_induce(
                repo_root=t,
                induce_block=(
                    '[induce.classifier]\nenabled = true\nscore_threshold = 0.2\n'
                ),
            )
            b = self._build_with_induce(
                repo_root=t,
                induce_block=(
                    '[induce.classifier]\nenabled = true\nscore_threshold = 0.7\n'
                ),
            )
            self.assertNotEqual(a.index_signature(), b.index_signature())

    def test_signature_changes_when_sidecar_appears(self):
        # Re-mining new induced rules into `.daecore/induced-rules.json`
        # alters persisted chunk metadata on the next index pass; the
        # signature MUST observe sidecar identity so the DB rebuilds.
        # Snapshot the signature BEFORE the sidecar exists — index_signature()
        # stats the filesystem on every call, so a deferred comparison would
        # see the sidecar from both sides.
        with tempfile.TemporaryDirectory() as t:
            tdp = Path(t)
            absent_sig = self._build_with_induce(repo_root=t).index_signature()
            (tdp / '.daecore').mkdir()
            sidecar = tdp / '.daecore' / 'induced-rules.json'
            sidecar.write_text('{"version":1,"rules":[]}', encoding='utf-8')
            present_sig = self._build_with_induce(repo_root=t).index_signature()
            self.assertNotEqual(absent_sig, present_sig)

    def test_loader_fallbacks_match_dataclass_defaults(self):
        # `[induce]` and `[induce.classifier]` defaults MUST be sourced
        # from the dataclass, not literal numbers in the loader. A user
        # writing `[induce]\nenabled = true` (no threshold) should get
        # the SAME threshold as a user who omits `[induce]` entirely.
        with tempfile.TemporaryDirectory() as t:
            omit = self._build_with_induce(repo_root=t)
            empty_block = self._build_with_induce(
                repo_root=t, induce_block='[induce]\n[induce.classifier]\n',
            )
            self.assertEqual(
                omit.induce.confidence_threshold,
                empty_block.induce.confidence_threshold,
                'loader fallback diverged from InduceConfig default',
            )
            self.assertEqual(
                omit.induce.min_corpus_size,
                empty_block.induce.min_corpus_size,
            )
            self.assertEqual(
                omit.induce.reinduce_on_index,
                empty_block.induce.reinduce_on_index,
            )
            self.assertEqual(
                omit.induce.classifier.score_threshold,
                empty_block.induce.classifier.score_threshold,
                'loader fallback diverged from InduceClassifierConfig default',
            )
            self.assertEqual(
                omit.induce.classifier.bundle_path,
                empty_block.induce.classifier.bundle_path,
            )
            self.assertEqual(
                omit.induce.classifier.enabled,
                empty_block.induce.classifier.enabled,
            )

    def test_signature_changes_when_sidecar_content_replaced(self):
        # A re-mine that produces a new sidecar by writing fresh JSON
        # bumps mtime even on coarse-grained filesystems; verify the
        # signature picks that up. Same eager-snapshot rule as above.
        import time
        with tempfile.TemporaryDirectory() as t:
            tdp = Path(t)
            (tdp / '.daecore').mkdir()
            sidecar = tdp / '.daecore' / 'induced-rules.json'
            sidecar.write_text('{"version":1,"rules":[]}', encoding='utf-8')
            a_sig = self._build_with_induce(repo_root=t).index_signature()
            # Sleep a hair longer than typical NTFS mtime granularity so
            # a fresh write is guaranteed to land in a later tick.
            time.sleep(0.05)
            sidecar.write_text(
                '{"version":1,"rules":[{"name":"x","applies_to_shape":"any",'
                '"pattern":"^x:","field":"x","extract":"$0","confidence":0.9}]}',
                encoding='utf-8',
            )
            b_sig = self._build_with_induce(repo_root=t).index_signature()
            self.assertNotEqual(a_sig, b_sig)


class DefaultIndexPathTests(unittest.TestCase):
    """Global-only index path: the default resolves to the shared
    ``~/.daecore/index.db`` (``daecore.paths.home()/'index.db'``), NOT a
    per-repo path. Cross-repo isolation is now provided by per-row
    ``workspace_id`` tagging on one shared index, not by separate files.

    Explicit ``[index].path`` and ``DAECORE_INDEX`` still win.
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
                cfg = config.load_config(fname, repo_root=repo)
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
                a = config.load_config(fname1, repo_root=r1)
                b = config.load_config(fname2, repo_root=r2)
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
                cfg = config.load_config(fname, repo_root=repo)
            finally:
                Path(fname).unlink(missing_ok=True)
            self.assertNotIn('.daecore', str(cfg.index_path))
            self.assertIn('.claude', str(cfg.index_path))

    def test_env_var_overrides_default_and_toml(self):
        # Env-supplied path must beat both TOML and the per-repo default.
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as env_dir:
            fname = self._make_toml(
                'schema_version = 1\n'
                '[index]\npath = "from-toml.db"\n'
                '[[sources]]\nname = "x"\npath = "x"\n'
            )
            env_target = str(Path(env_dir) / 'from-env.db')
            os.environ['DAECORE_INDEX'] = env_target
            try:
                cfg = config.load_config(fname, repo_root=repo)
            finally:
                Path(fname).unlink(missing_ok=True)
                os.environ.pop('DAECORE_INDEX', None)
            self.assertEqual(cfg.index_path, Path(env_target))


if __name__ == '__main__':
    unittest.main()
