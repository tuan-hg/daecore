"""The `remember` write surface and the recall visibility it produces."""
import tempfile
import types
import unittest
from pathlib import Path

from tests._helpers.memory_state import set_exact_record_state
from tests._server_test_helpers import (  # noqa: E402
    _BASIC_TOML,
    _load_server_with_config,
    _stub_deps,
)

_stub_deps()


class McpRememberTests(unittest.TestCase):
    """Memory-write policy regression coverage. The `remember` MCP tool is the
    agent-reachable write surface — a new record starts in `auto` tier mode,
    effectively short and ACTIVE, stamps the authored origin subtype from MCP
    `clientInfo.name`, and stamps `workspace_id` from the resolved active
    workspace (request cwd against the workspace registry).
    """

    def _temp_store_config(self, td):
        root = Path(td)
        return types.SimpleNamespace(repo_root=root, index_path=root / 'index.db')

    def _ctx_with_client(self, client_name):
        info = types.SimpleNamespace(name=client_name)
        params = types.SimpleNamespace(clientInfo=info)
        sess = types.SimpleNamespace()
        sess.client_params = params
        return types.SimpleNamespace(session=sess)

    def _reset_store(self, server):
        drainer = server._state._outbox_drainer
        if drainer is not None:
            drainer.stop()
        server._state._outbox_drainer = None
        store = server._state._memory_store
        if store is not None:
            # SQLCipher holds an open handle; close before the tempdir goes.
            store.close()
        server._state._memory_store = None

    def test_remember_registered_as_mcp_tool(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        self.assertIn('remember', set(server.mcp._tools))

    def test_memory_store_singleton_tracks_active_config(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            try:
                store = server._get_memory_store()
                self.assertEqual(
                    store.backend.memory_dir,
                    Path(td) / '.daecore' / 'projects' / 'default',
                )
                self.assertIs(store, server._get_memory_store())
            finally:
                self._reset_store(server)

    def test_remember_writes_an_active_auto_tier_record(self):
        from daecore.memory.coordinates import Attention
        from daecore.memory.lifecycle import TierMode

        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            try:
                ctx = self._ctx_with_client('claude-code')
                body = server.remember(
                    content="trap: cosine threshold mis-tuned for BGE",
                    ctx=ctx,
                )
                self.assertIn('Stored `mem_', body)
                self.assertIn('attention: active', body)
                store = server._get_memory_store()
                records = list(store.list_records())
                self.assertEqual(len(records), 1)
                # Creation is itself the first qualifying anchor, so the new
                # record is ACTIVE with a derived deadline — never a
                # probationary state a caller has to earn its way out of.
                self.assertIs(records[0].tier_mode, TierMode.AUTO)
                self.assertIs(records[0].attention_state(), Attention.ACTIVE)
                self.assertIsNotNone(records[0].dormant_at)
            finally:
                # Stop the live-projection drainer before the tempdir is
                # removed — it projects into the index under td.
                self._reset_store(server)

    def test_remember_refuses_content_above_the_real_ceiling(self):
        from daecore.memory.schema import MAX_MEMORY_CONTENT_BYTES

        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            try:
                ctx = self._ctx_with_client('claude-code')
                body = server.remember(
                    content='x' * (MAX_MEMORY_CONTENT_BYTES + 1),
                    ctx=ctx,
                )

                self.assertTrue(
                    body.startswith('REFUSED [action_preflight.invalid_content]:'),
                    f'oversize remember must refuse cleanly, got: {body[:200]}',
                )
                self.assertIn('memory content limit', body)
                self.assertEqual(
                    list(server._get_memory_store().list_records(include_inactive=True)),
                    [],
                )
            finally:
                self._reset_store(server)

    def test_remember_success_output_is_compact_and_actionable(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            try:
                ctx = self._ctx_with_client('Codex CLI')
                body = server.remember(
                    content="pattern: compact MCP output keeps the useful fields",
                    ctx=ctx,
                )

                self.assertIn('Stored `mem_', body)
                self.assertIn('facets: observation', body)
                # The lifecycle line states the derived state AND the deadline
                # that produced it, so the caller never has to infer either.
                self.assertIn(
                    'lifecycle: tier: short (auto) | attention: active | '
                    'dormant after: ',
                    body,
                )
                self.assertIn(
                    'durability: canonical store + projection outbox '
                    'committed (FULL)',
                    body,
                )
                self.assertIn('source: codex-cli', body)
                self.assertIn('workspace:', body)
                self.assertIn(
                    'classification: unavailable; no current facet stamp',
                    body,
                )
                self.assertIn(
                    'operator recovery: daecore memory reclassify',
                    body,
                )
                self.assertNotIn('async', body)
                self.assertNotIn('WAL', body)
            finally:
                self._reset_store(server)

    def test_projection_wakeup_failure_does_not_recast_a_durable_write(self):
        import unittest.mock

        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            try:
                ctx = self._ctx_with_client('codex-cli')
                with unittest.mock.patch.object(
                    server,
                    '_notify_projection_drainer',
                    side_effect=RuntimeError('wake failed'),
                ):
                    body = server.remember(
                        content='durable write survives a missed worker wakeup',
                        ctx=ctx,
                    )

                self.assertNotIn('ERROR', body)
                self.assertIn('disposition: created', body)
                self.assertIn('projection_wakeup_deferred', body)
                self.assertEqual(
                    len(server._get_memory_store().list_records()),
                    1,
                )
            finally:
                self._reset_store(server)

    def test_remember_describes_the_shape_recall_delivers_whole(self):
        """The tool description carries the owned excerpt step as a number, so
        the shape it asks for and the packet it produces cannot drift apart."""
        from daecore.retrieval.context_composer import MEMORY_EXCERPT_LADDER_CHARS

        server, _ = _load_server_with_config(_BASIC_TOML)
        doc = server.remember.__doc__
        self.assertIn(f'{MEMORY_EXCERPT_LADDER_CHARS[0]:,} characters', doc)
        self.assertIn('One decision or finding per call', doc)
        self.assertIn('in the same turn', doc)

    def test_remember_output_flags_a_body_longer_than_recall_delivers_whole(self):
        from daecore.memory.remember import RememberDisposition, RememberWriteResult
        from daecore.retrieval.context_composer import MEMORY_EXCERPT_LADDER_CHARS
        from tests._helpers.records import make_record

        _load_server_with_config(_BASIC_TOML)
        from daecore.server.tools.memory import _format_remember_success_body

        whole = MEMORY_EXCERPT_LADDER_CHARS[0]
        long_body = _format_remember_success_body(
            RememberWriteResult(
                record=make_record('a bundle of decisions ' * 80),
                disposition=RememberDisposition.CREATED,
            ),
            durable_outbox=True,
        )
        self.assertIn(f'recall shows the first {whole:,}', long_body)
        self.assertIn('split distinct insights into separate entries', long_body)

        short_body = _format_remember_success_body(
            RememberWriteResult(
                record=make_record('one decision and its reason'),
                disposition=RememberDisposition.CREATED,
            ),
            durable_outbox=True,
        )
        self.assertNotIn('length:', short_body)

    def test_near_duplicate_output_points_at_supersede(self):
        """The existing text was kept, so the caller must learn its wording was
        not stored as the body and where a real correction goes."""
        from daecore.memory.remember import RememberDisposition, RememberWriteResult
        from tests._helpers.records import make_record

        _load_server_with_config(_BASIC_TOML)
        from daecore.server.tools.memory import _format_remember_success_body

        kept = make_record('the existing memory text')
        body = _format_remember_success_body(
            RememberWriteResult(
                record=kept, disposition=RememberDisposition.NEAR_DUPLICATE,
            ),
            durable_outbox=True,
        )
        self.assertIn('disposition: near_duplicate', body)
        self.assertIn(f'the existing text of `{kept.id}` was kept', body)
        self.assertIn('alternate phrasing', body)
        self.assertIn('call supersede_memory', body)
        self.assertNotIn('length:', body)

    def test_remember_stamps_origin_subtype_from_clientinfo(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            try:
                ctx = self._ctx_with_client('Codex CLI')
                server.remember(content="observation a", ctx=ctx)
                store = server._get_memory_store()
                r = list(store.list_records())[0]
                # `Codex CLI` normalises to `codex-cli` per `_extract_agent_attribution`
                # and lands as the server-stamped authored origin subtype.
                self.assertEqual(r.origin_subtype, 'codex-cli')
            finally:
                self._reset_store(server)

    def test_remember_stamps_authored_origin(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            try:
                ctx = self._ctx_with_client('claude-code')
                server.remember(content="observation for origin stamping", ctx=ctx)
                store = server._get_memory_store()
                r = list(store.list_records())[0]
                # daecore_remember writes are agent-authored, not the imported
                # catch-all default. Guards write-path -> flush -> store stamping.
                self.assertEqual(r.origin.value, 'authored')
                self.assertEqual(r.origin_subtype, 'claude-code')
            finally:
                self._reset_store(server)

    def test_remember_reports_unpersisted_write_failure(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        import unittest.mock
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            ctx = self._ctx_with_client('claude-code')
            fake_store = types.SimpleNamespace(
                remember=unittest.mock.Mock(
                    side_effect=OSError('timed out waiting for memory store lock')
                )
            )
            with unittest.mock.patch.object(
                server, '_get_memory_store', return_value=fake_store,
            ):
                body = server.remember(
                    content="write should not claim success",
                    ctx=ctx,
                )
            self.assertIn('ERROR', body)
            self.assertIn('timed out waiting for memory store lock', body)
            self.assertIn('memory write was not persisted', body)

    def test_remember_reports_unpersisted_write_os_errors(self):
        server, _ = _load_server_with_config(_BASIC_TOML)
        import unittest.mock
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            ctx = self._ctx_with_client('claude-code')
            fake_store = types.SimpleNamespace(
                remember=unittest.mock.Mock(side_effect=OSError('disk write failed'))
            )
            with unittest.mock.patch.object(
                server, '_get_memory_store', return_value=fake_store,
            ):
                body = server.remember(
                    content="write should not claim success",
                    ctx=ctx,
                )
            self.assertIn('ERROR', body)
            self.assertIn('disk write failed', body)
            self.assertIn('memory write was not persisted', body)

    def test_remember_reports_store_replacement_contention(self):
        from daecore.memory.access_lock import StoreAccessBusyError

        server, _ = _load_server_with_config(_BASIC_TOML)
        import unittest.mock
        with tempfile.TemporaryDirectory() as td:
            server._state._config = self._temp_store_config(td)
            self._reset_store(server)
            ctx = self._ctx_with_client('claude-code')
            fake_store = types.SimpleNamespace(
                remember=unittest.mock.Mock(
                    side_effect=StoreAccessBusyError('store replacement owns the lease')
                )
            )
            with unittest.mock.patch.object(
                server, '_get_memory_store', return_value=fake_store,
            ):
                body = server.remember(
                    content='contention must return a tool result',
                    ctx=ctx,
                )
            self.assertIn('ERROR', body)
            self.assertIn('store replacement owns the lease', body)
            self.assertIn('memory write was not persisted', body)


class DormantRecallVisibilityTests(unittest.TestCase):
    """A fresh write is immediately recallable, and a dormant one stays
    recallable, end to end. Retrieval itself commits no lifecycle credit:
    only an acknowledged delivery receipt can move a record's deadline.
    """

    def _temp_store_config(self, td):
        # `recall` counts configured sources for its banner, so the stand-in
        # config declares an empty source set rather than omitting the field.
        # The real server configuration always names the generational index
        # consumed by the projection worker, even when no generation exists.
        root = Path(td)
        return types.SimpleNamespace(
            repo_root=root,
            index_path=root / 'index.db',
            sources=(),
        )

    def _recall(self, server, query):
        """Drive the real store through recall with no projected index rows.

        `memory_hits is None` is the fresh-install shape: the composer falls
        back to the lexical scorer over the store, so this exercises the live
        record's own lifecycle gating rather than a stubbed context.
        """
        from unittest.mock import patch
        with patch.object(server, '_search_recall_channels',
                          return_value=([], None, {})), \
             patch.object(server, '_embed', return_value=[0.0] * 8):
            return server.recall(query)

    def _close(self, server, store):
        drainer = server._state._outbox_drainer
        if drainer is not None:
            drainer.stop()
        server._state._outbox_drainer = None
        singleton = server._state._memory_store
        if singleton is not None:
            singleton.close()
        server._state._memory_store = None
        store.close()

    def test_a_fresh_write_is_recallable_and_recall_grants_no_credit(self):
        from daecore.memory.coordinates import Attention
        from daecore.memory.store import MemoryStore

        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            try:
                seeded = store.remember(
                    "circuit breaker timeout retry policy stripe",
                ).record
                self.assertIs(seeded.attention_state(), Attention.ACTIVE)

                body_one = self._recall(server, 'circuit breaker timeout')
                body_two = self._recall(server, 'retry policy stripe')
                self.assertIn(seeded.id, body_one)
                self.assertIn(seeded.id, body_two)

                after = store.get(seeded.id)
                # Two delivered recalls, no acknowledgement: the deadline and
                # its basis event are exactly where the write left them.
                self.assertEqual(after.dormant_at, seeded.dormant_at)
                self.assertEqual(
                    after.dormancy_basis_event_id, seeded.dormancy_basis_event_id,
                )
                self.assertEqual(after.auto_long_until, seeded.auto_long_until)
            finally:
                self._close(server, store)

    def test_a_dormant_record_still_surfaces_on_recall(self):
        """Dormancy bounds unsolicited delivery, never searchability.

        A caller-facing visibility toggle would make "outside the working set"
        behave like "not searchable" and lose evidence explicitly requested.
        """
        from datetime import timedelta

        from daecore.memory.coordinates import Attention
        from daecore.memory.schema import utc_now
        from daecore.memory.store import MemoryStore

        server, _ = _load_server_with_config(_BASIC_TOML)
        with tempfile.TemporaryDirectory() as td:
            cfg = self._temp_store_config(td)
            server._state._config = cfg
            store = MemoryStore(cfg)
            try:
                seeded = store.remember("dormant content about zebra protocol").record
                aged = store.get(seeded.id)
                aged.dormant_at = utc_now() - timedelta(days=1)
                set_exact_record_state(store, [aged])
                self.assertIs(
                    store.get(seeded.id).attention_state(), Attention.DORMANT,
                )
                body = self._recall(server, 'zebra protocol')

                self.assertIn(seeded.id, body)
                self.assertIn('dormant content about zebra protocol', body)
            finally:
                self._close(server, store)
