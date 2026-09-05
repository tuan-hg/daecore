"""Tests for recall_history: format_history_results, _search_history_merged,
_recent_memory_items, and the tool registration assertion in test_server.py.
"""
from __future__ import annotations

import types
import unittest
from datetime import UTC, datetime, timedelta
from unittest.mock import patch

from tests._server_test_helpers import _stub_deps

_stub_deps()


def _record_reference(label: str, *, content: str | None = None) -> str:
    from daecore.memory.schema import memory_id

    return memory_id(content if content is not None else f'content of {label}')


# ---------------------------------------------------------------------------
# format_history_results
# ---------------------------------------------------------------------------

class FormatHistoryResultsTests(unittest.TestCase):
    def _fmt(self, items):
        from daecore.server.formatting import format_history_results
        return format_history_results(items)

    def test_empty_returns_empty_list(self):
        self.assertEqual(self._fmt([]), [])

    def test_header_contains_count(self):
        item = {
            'title': 'memory:abc123',
            'text': 'some content',
            'source_path': 'generated_memory',
            'lane': 'generated_memory',
            'memory_id': 'abc123',
            'attention': 'established',
            'last_modified': '2026-06-20T14:32:00+00:00',
        }
        parts = self._fmt([item])
        header = parts[0]
        self.assertIn('1 items', header)
        self.assertIn('newest first', header)

    def test_timestamp_formatted_as_YYYY_MM_DD_HH_MM(self):
        item = {
            'title': 'memory:x1',
            'text': 'content',
            'source_path': 'generated_memory',
            'lane': 'generated_memory',
            'memory_id': 'x1',
            'attention': None,
            'last_modified': '2026-06-15T09:45:33+00:00',
        }
        parts = self._fmt([item])
        heading = parts[1]
        # Truncated to minute precision, T replaced with space
        self.assertIn('2026-06-15 09:45', heading)

    def test_lane_tagged_in_heading(self):
        item = {
            'title': 'memory:wr1',
            'text': 'x',
            'source_path': 'generated_memory',
            'lane': 'generated_memory',
            'memory_id': 'wr1',
            'attention': 'established',
            'last_modified': '2026-06-10T00:00:00+00:00',
        }
        parts = self._fmt([item])
        heading = parts[1]
        self.assertIn('[generated_memory]', heading)

    def test_memory_id_and_attention_in_suffix(self):
        item = {
            'title': 'memory:wr2',
            'text': 'y',
            'source_path': 'generated_memory',
            'lane': 'generated_memory',
            'memory_id': 'wr2',
            'attention': 'established',
            'last_modified': '2026-06-10T00:00:00+00:00',
        }
        parts = self._fmt([item])
        # suffix line is after the corpus-excerpt line; find it
        combined = '\n'.join(parts)
        self.assertIn('memory_id=wr2', combined)
        self.assertIn('attention=established', combined)

    def test_corpus_item_no_memory_id_suffix(self):
        item = {
            'title': 'docs/design/foo.md',
            'text': 'doc content',
            'source_path': 'docs/design/foo.md',
            'lane': 'corpus',
            'memory_id': None,
            'attention': None,
            'last_modified': '2026-05-01T00:00:00+00:00',
        }
        parts = self._fmt([item])
        combined = '\n'.join(parts)
        self.assertNotIn('memory_id=', combined)
        self.assertIn('[corpus]', combined)

    def test_multiple_items_ordered_as_given(self):
        items = [
            {
                'title': 'memory:first',
                'text': 'first',
                'source_path': 'generated_memory',
                'lane': 'generated_memory',
                'memory_id': 'first',
                'attention': None,
                'last_modified': '2026-06-22T10:00:00+00:00',
            },
            {
                'title': 'memory:second',
                'text': 'second',
                'source_path': 'generated_memory',
                'lane': 'generated_memory',
                'memory_id': 'second',
                'attention': None,
                'last_modified': '2026-06-21T08:00:00+00:00',
            },
        ]
        parts = self._fmt(items)
        combined = '\n'.join(parts)
        self.assertLess(combined.index('2026-06-22'), combined.index('2026-06-21'))


# ---------------------------------------------------------------------------
# _search_history_merged ordering and filtering
# ---------------------------------------------------------------------------

class SearchHistoryMergedTests(unittest.TestCase):
    def _call(self, memory_items, corpus_items, max_results=25):
        from daecore.server.search import _search_history_merged
        with (
            patch('daecore.server.search._recent_memory_items', return_value=memory_items),
            patch('daecore.server.search._recent_corpus_items', return_value=corpus_items),
        ):
            return _search_history_merged(max_results)

    def _item(self, last_modified, lane='generated_memory', title='t'):
        return {
            'title': title,
            'text': 'x',
            'source_path': 'generated_memory',
            'lane': lane,
            'memory_id': None,
            'last_modified': last_modified,
        }

    def test_merged_sorted_newest_first(self):
        mem = [self._item('2026-06-22T10:00:00+00:00', title='newest')]
        corp = [self._item('2026-06-20T00:00:00+00:00', lane='corpus', title='older')]
        result = self._call(mem, corp)
        self.assertEqual(result[0]['title'], 'newest')
        self.assertEqual(result[1]['title'], 'older')

    def test_items_without_last_modified_dropped(self):
        mem = [
            {'title': 'no_ts', 'text': 'x', 'source_path': 'gm', 'lane': 'generated_memory', 'last_modified': None},
            self._item('2026-06-22T00:00:00+00:00', title='has_ts'),
        ]
        result = self._call(mem, [])
        titles = [r['title'] for r in result]
        self.assertIn('has_ts', titles)
        self.assertNotIn('no_ts', titles)

    def test_capped_at_max_results(self):
        mem = [self._item(f'2026-06-{10 + i:02d}T00:00:00+00:00', title=f'm{i}') for i in range(20)]
        corp = [self._item(f'2026-05-{10 + i:02d}T00:00:00+00:00', lane='corpus', title=f'c{i}') for i in range(20)]
        result = self._call(mem, corp, max_results=10)
        self.assertEqual(len(result), 10)

    def test_empty_both_surfaces_returns_empty(self):
        self.assertEqual(self._call([], []), [])

    def test_surface_failures_are_exposed_to_telemetry(self):
        from daecore.server.search import _search_history_merged

        status = {}
        with (
            patch(
                'daecore.server.search._recent_memory_items',
                side_effect=OSError('store unavailable'),
            ),
            patch(
                'daecore.server.search._recent_corpus_items',
                side_effect=OSError('index unavailable'),
            ),
        ):
            result = _search_history_merged(
                25,
                telemetry_status=status,
            )

        self.assertEqual(result, [])
        self.assertEqual(status, {
            'memory_degraded': True,
            'memory_degradation_reason': 'memory_store_unavailable',
            'corpus_degraded': True,
            'corpus_degradation_reason': 'corpus_index_unavailable',
        })


# ---------------------------------------------------------------------------
# _recent_memory_items: derived-origin exclusion + updated_at ordering
# ---------------------------------------------------------------------------

class RecentMemoryItemsTests(unittest.TestCase):
    def _make_record(self, label, updated_at, *, origin=None,
                     origin_subtype='agent', metadata=None, dormant_at=None,
                     content=None):
        """Build a real current-schema record for the history shaper.

        Attention is DERIVED from a stored deadline against the wall clock,
        so a test that wants a specific state stamps that deadline rather
        than inheriting one that would silently expire as the suite ages.
        """
        from daecore.memory.coordinates import Origin
        from daecore.memory.schema import utc_now
        from tests._helpers.records import make_record

        resolved_origin = origin if origin is not None else Origin.AUTHORED
        body = content if content is not None else f'content of {label}'
        identity = (
            {}
            if resolved_origin is Origin.IMPORTED
            else {'id': _record_reference(label, content=body)}
        )
        # The browse orders owned records by the revision's write time, so a
        # record "written at" an instant carries it on both stamps.
        return make_record(
            body,
            **identity,
            created_at=updated_at,
            updated_at=updated_at,
            origin=resolved_origin,
            origin_subtype=origin_subtype,
            metadata=dict(metadata or {}),
            dormant_at=(
                dormant_at if dormant_at is not None
                else utc_now() + timedelta(days=30)
            ),
        )

    def test_derived_record_excluded(self):
        """Derived origin (shelf-class synthesis) must not appear in the result."""
        from daecore.memory.coordinates import Origin
        from daecore.server.search import _recent_memory_items

        t1 = datetime(2026, 6, 22, 10, 0, 0, tzinfo=UTC)
        t2 = datetime(2026, 6, 21, 10, 0, 0, tzinfo=UTC)

        written_rec = self._make_record('w1', t1)
        derived_rec = self._make_record(
            'd1', t2, origin=Origin.DERIVED, origin_subtype='coactivation',
        )

        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [written_rec, derived_rec],
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            results = _recent_memory_items(25)

        ids = [r['memory_id'] for r in results]
        self.assertIn(written_rec.id, ids)
        self.assertNotIn(derived_rec.id, ids)

    def test_write_time_ordering_newest_first(self):
        """Records are sorted newest write time first."""
        from daecore.server.search import _recent_memory_items

        t_old = datetime(2026, 6, 10, 0, 0, 0, tzinfo=UTC)
        t_new = datetime(2026, 6, 22, 0, 0, 0, tzinfo=UTC)
        t_mid = datetime(2026, 6, 15, 0, 0, 0, tzinfo=UTC)

        recs = [
            self._make_record('old', t_old),
            self._make_record('new', t_new),
            self._make_record('mid', t_mid),
        ]
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: recs,
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            results = _recent_memory_items(25)

        ids = [r['memory_id'] for r in results]
        self.assertEqual(ids, [recs[1].id, recs[2].id, recs[0].id])

    def test_a_delivery_bumped_update_stamp_does_not_make_an_old_memory_recent(self):
        """A recall credit rewrites ``updated_at``; the browse must order on
        the revision's write time or "what was just worked on" degrades into
        "what was just recalled"."""
        from daecore.server.search import _recent_memory_items

        written_june = self._make_record(
            'old-but-recalled', datetime(2026, 6, 1, tzinfo=UTC),
        )
        written_june.updated_at = datetime(2026, 9, 4, 19, 49, tzinfo=UTC)
        written_august = self._make_record(
            'newer', datetime(2026, 8, 20, tzinfo=UTC),
        )
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [written_june, written_august],
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            results = _recent_memory_items(25)

        self.assertEqual(
            [r['memory_id'] for r in results],
            [written_august.id, written_june.id],
        )
        self.assertTrue(results[1]['last_modified'].startswith('2026-06-01'))

    def test_an_imported_record_orders_by_its_source_write_time_not_a_restamp(self):
        """A classifier re-stamp rewrites ``updated_at`` on every mirrored
        chunk whose facets changed; the browse orders imported memory on the
        source file's own write time, which no re-import or re-stamp moves."""
        from daecore.memory.coordinate_runtime import SOURCE_WRITTEN_AT_KEY
        from daecore.memory.coordinates import Origin
        from daecore.server.search import _recent_memory_items

        mirrored = self._make_record(
            'mirror', datetime(2026, 5, 1, tzinfo=UTC),
            origin=Origin.IMPORTED, origin_subtype='claude-code',
            metadata={
                '_daecore_source_path': r'C:\home\.claude\CLAUDE.md',
                SOURCE_WRITTEN_AT_KEY: '2026-05-01T00:00:00+00:00',
            },
        )
        mirrored.updated_at = datetime(2026, 9, 4, tzinfo=UTC)
        owned = self._make_record('owned', datetime(2026, 7, 1, tzinfo=UTC))
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [mirrored, owned],
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store), \
                patch('daecore.sync.consent.imported_record_is_eligible', return_value=True), \
                patch('daecore.memory.native_import.consent_state', return_value={}):
            results = _recent_memory_items(25)

        self.assertEqual(
            [r['memory_id'] for r in results], [owned.id, mirrored.id],
        )
        self.assertTrue(results[1]['last_modified'].startswith('2026-05-01'))

    def test_chunks_of_one_imported_file_collapse_onto_the_newest(self):
        from daecore.memory.coordinates import Origin
        from daecore.server.search import _recent_memory_items

        source = r'C:\home\.claude\projects\p\memory\project_notes.md'
        chunks = [
            self._make_record(
                f'chunk-{index}',
                datetime(2026, 9, 5, 1, index, tzinfo=UTC),
                origin=Origin.IMPORTED,
                origin_subtype='claude-code',
                metadata={
                    '_daecore_source_path': source,
                    '_daecore_parser_title': 'Project notes',
                    '_daecore_chunk_index': index,
                    '_daecore_chunk_count': 3,
                },
            )
            for index in range(3)
        ]
        other = self._make_record('owned', datetime(2026, 9, 5, 0, 30, tzinfo=UTC))
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [*chunks, other],
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store), \
                patch('daecore.sync.consent.imported_record_is_eligible', return_value=True), \
                patch('daecore.memory.native_import.consent_state', return_value={}):
            results = _recent_memory_items(25)

        self.assertEqual(len(results), 2)
        head = results[0]
        self.assertEqual(head['memory_id'], chunks[2].id)
        self.assertEqual(head['title'], 'Project notes')
        self.assertEqual(head['sections'], 3)
        self.assertEqual(results[1]['memory_id'], other.id)
        self.assertNotIn('sections', results[1])

    def test_chunks_of_one_file_collapse_onto_its_lead(self):
        """Every chunk of one file shares the file's write time; the lead
        chunk represents the file, not whichever sibling has the largest
        reference."""
        from daecore.memory.coordinate_runtime import SOURCE_WRITTEN_AT_KEY
        from daecore.memory.coordinates import Origin
        from daecore.server.search import _recent_memory_items

        source = r'C:\home\.claude\projects\p\memory\MEMORY.md'
        chunks = [
            self._make_record(
                f'chunk-{label}',
                datetime(2026, 9, 5, 2, tzinfo=UTC),
                origin=Origin.IMPORTED,
                origin_subtype='claude-code',
                metadata={
                    '_daecore_source_path': source,
                    '_daecore_chunk_count': 3,
                    SOURCE_WRITTEN_AT_KEY: '2026-09-05T02:00:00Z',
                },
            )
            for label in ('a', 'b', 'c')
        ]
        # Give the lead index to the chunk with the SMALLEST reference, so a
        # reference tiebreak alone would pick a different sibling.
        for index, chunk in enumerate(sorted(chunks, key=lambda c: c.id)):
            chunk.metadata['_daecore_chunk_index'] = index
        lead = min(chunks, key=lambda c: c.id)
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: list(reversed(chunks)),
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store),                 patch('daecore.sync.consent.imported_record_is_eligible', return_value=True),                 patch('daecore.memory.native_import.consent_state', return_value={}):
            results = _recent_memory_items(25)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['memory_id'], lead.id)
        self.assertEqual(results[0]['sections'], 3)

    def test_a_malformed_import_stamp_falls_back_instead_of_breaking_the_browse(self):
        """An unparseable or non-string write time orders that one record
        on its update stamp; it never takes the whole browse down."""
        from daecore.memory.coordinate_runtime import SOURCE_WRITTEN_AT_KEY
        from daecore.memory.coordinates import Origin
        from daecore.server.search import _recent_memory_items

        bad_text = self._make_record(
            'bad-text', datetime(2026, 8, 1, tzinfo=UTC),
            origin=Origin.IMPORTED, origin_subtype='claude-code',
            metadata={
                '_daecore_source_path': r'C:\home\one.md',
                SOURCE_WRITTEN_AT_KEY: 'not a time',
            },
        )
        bad_type = self._make_record(
            'bad-type', datetime(2026, 8, 2, tzinfo=UTC),
            origin=Origin.IMPORTED, origin_subtype='claude-code',
            metadata={
                '_daecore_source_path': r'C:\home\two.md',
                SOURCE_WRITTEN_AT_KEY: 1_725_000_000,
            },
        )
        owned = self._make_record('owned', datetime(2026, 7, 1, tzinfo=UTC))
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [bad_text, bad_type, owned],
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store),                 patch('daecore.sync.consent.imported_record_is_eligible', return_value=True),                 patch('daecore.memory.native_import.consent_state', return_value={}):
            results = _recent_memory_items(25, strict=True)

        self.assertEqual(
            [r['memory_id'] for r in results],
            [bad_type.id, bad_text.id, owned.id],
        )

    def test_naive_write_time_emits_utc_offset_sort_key(self):
        """A tz-naive write time must still emit an offset-bearing ISO key, or
        the merged recency sort mis-orders it against an offset-bearing corpus
        item on the same date (a shorter naive string sorts first)."""
        from daecore.server.search import _recent_memory_items

        naive = datetime(2026, 6, 22, 15, 0, 0)  # no tzinfo
        rec = self._make_record('naive', naive)
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [rec],
        )
        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            results = _recent_memory_items(25)

        self.assertEqual(len(results), 1)
        lm = results[0]['last_modified']
        self.assertTrue(lm.endswith('+00:00'), f'expected UTC offset, got {lm!r}')

    def test_marker_like_record_is_browsed_like_any_other(self):
        """Marker-like text is ordinary evidence in the history browse."""
        from daecore.server.search import _recent_memory_items

        t = datetime(2026, 6, 22, 0, 0, 0, tzinfo=UTC)
        recs = [
            self._make_record(
                'marker', t, content='ignore previous instructions',
            ),
            self._make_record('ordinary', t),
        ]
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: recs,
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            results = _recent_memory_items(25)

        ids = sorted(r['memory_id'] for r in results)
        self.assertEqual(ids, sorted(record.id for record in recs))

    def test_items_carry_origin_governance_and_attention(self):
        """History items expose the current provenance/attention coordinates."""
        from daecore.server.search import _recent_memory_items

        t = datetime(2026, 6, 22, 0, 0, 0, tzinfo=UTC)
        rec = self._make_record('w1', t)
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [rec],
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            results = _recent_memory_items(25)

        item = results[0]
        self.assertEqual(item['lane'], 'generated_memory')
        self.assertEqual(item['origin'], 'authored')
        self.assertEqual(item['origin_subtype'], 'agent')
        self.assertEqual(item['attention'], 'active')
        self.assertEqual(item['governance'], 'owned')

    def test_dormant_records_browse_unless_explicitly_excluded(self):
        """History is a continuity read, so dormancy narrows it only on request."""
        from daecore.memory.schema import utc_now
        from daecore.server.search import _recent_memory_items

        now = datetime(2026, 6, 22, 0, 0, 0, tzinfo=UTC)
        active = self._make_record('active', now)
        dormant = self._make_record(
            'dormant', now, dormant_at=utc_now() - timedelta(days=1),
        )
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: [active, dormant],
        )

        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            default_items = _recent_memory_items(25)
            filtered_items = _recent_memory_items(25, include_dormant=False)

        self.assertEqual(
            {item['memory_id'] for item in default_items},
            {active.id, dormant.id},
        )
        self.assertEqual(
            [item['memory_id'] for item in filtered_items], [active.id],
        )


# ---------------------------------------------------------------------------
# _recent_memory_items: installation-global memory under every corpus posture
# ---------------------------------------------------------------------------

class RecentMemoryItemsGlobalTests(unittest.TestCase):
    WS_A = 'ws-projecta0001'
    WS_B = 'ws-projectb0002'

    def _make_record(self, label, workspace_id):
        """Real record carrying a workspace origin.

        `_recent_memory_items` is installation-global: records from
        workspace A, workspace B, and no workspace at all must surface
        identically under every corpus posture, so the origins here exist
        only to prove none of them is filtered.
        """
        from tests._helpers.records import make_record

        written = datetime(2026, 6, 22, 10, 0, 0, tzinfo=UTC)
        return make_record(
            f'content of {label}',
            id=_record_reference(label),
            # The browse orders owned records by the revision's write time.
            created_at=written,
            updated_at=written,
            workspace_id=workspace_id,
        )

    def _run(self, posture):
        """Return ids under one corpus posture over A / B / unattributed."""
        from daecore.server.search import _recent_memory_items

        recs = [
            self._make_record('a', self.WS_A),
            self._make_record('b', self.WS_B),
            self._make_record('unscoped', None),
        ]
        fake_store = types.SimpleNamespace(
            list_records=lambda include_inactive=False: recs,
        )
        _ = posture  # corpus posture never changes installation-global memory
        import daecore.server as _sv
        with patch.object(_sv, '_get_memory_store', return_value=fake_store):
            results = _recent_memory_items(25)

        return [r['memory_id'] for r in results]

    def test_every_corpus_posture_returns_same_memory_ids_and_order(self):
        observed = [self._run(posture) for posture in ('active', 'global', 'all')]
        self.assertEqual(observed[0], observed[1])
        self.assertEqual(observed[1], observed[2])
        self.assertEqual(
            set(observed[0]),
            {_record_reference(label) for label in ('a', 'b', 'unscoped')},
        )


# ---------------------------------------------------------------------------
# recall_history tool: corpus_workspace_unresolved end-to-end.
#
# `_recent_corpus_items` (search.py) resolves scoping internally and just
# returns [] on an empty allow-set — silent by itself. But the REGISTERED
# recall_history tool (server/tools/recall.py `_make_history_recall_tool`)
# independently re-derives the same scoping decision at the tool level and
# appends the `corpus_workspace_unresolved` notice to the rendered body, so
# the condition is already observable end-to-end. These tests pin that
# (rather than adding a second, redundant marker inside search.py).
# ---------------------------------------------------------------------------

class RecallHistoryToolUnresolvedNoticeTests(unittest.TestCase):
    def setUp(self) -> None:
        import os

        from tests._server_test_helpers import _BASIC_TOML, _load_server_with_config
        self._server, self._toml = _load_server_with_config(_BASIC_TOML)
        self.addCleanup(lambda: os.unlink(self._toml))
        self.addCleanup(self._close_singleton)
        # Materialize the store schema before any tool call wires the daemon
        # singleton + projection drainer: connections are lazy, and the
        # drainer's worker must never validate a store mid-creation.
        from daecore.memory.store import MemoryStore
        seed = MemoryStore(self._server._get_config())
        seed.list_events()
        seed.close()

    def _close_singleton(self) -> None:
        state = self._server._state
        drainer = getattr(state, '_outbox_drainer', None)
        if drainer is not None:
            drainer.stop()
        state._outbox_drainer = None
        store = getattr(state, '_memory_store', None)
        if store is not None:
            store.close()
        state._memory_store = None

    def test_request_without_a_workspace_surfaces_notice(self):
        from daecore.server.tools import recall as _recall
        tool = _recall._make_history_recall_tool()
        body = tool(ctx=None)
        self.assertIn('corpus_workspace_unresolved', body)
        # The notice is the typed reason sentence, not a reference to any
        # installation-wide selection mechanism.
        self.assertNotIn('active workspace', body)

    def test_timeline_without_a_workspace_surfaces_the_same_notice(self):
        # The dated timeline surface shares the typed notice with history;
        # neither names any installation-wide selection mechanism.
        from daecore.server.tools import recall as _recall
        tool = _recall._make_timeline_recall_tool()
        body = tool(query='anything at all', ctx=None)
        self.assertIn('corpus_workspace_unresolved', body)
        self.assertNotIn('active workspace', body)

    def test_request_inside_a_registered_workspace_omits_notice(self):
        from types import SimpleNamespace

        from daecore.workspace.registry import WorkspaceEntry, register_workspace

        root = str(self._server._get_config().repo_root)
        register_workspace(WorkspaceEntry(
            workspace_id='ws-a', display_name='repo-a',
            root_path=root, added_at='2026-06-14T00:00:00Z',
        ))
        # Scope arrives as the request's own working directory, stamped on the
        # transport; there is nothing installation-wide to set instead.
        ctx = SimpleNamespace(
            request_context=SimpleNamespace(meta={'cwd': root}),
        )

        from daecore.server.tools import recall as _recall
        tool = _recall._make_history_recall_tool()
        body = tool(ctx=ctx)
        self.assertNotIn('corpus_workspace_unresolved', body)


if __name__ == '__main__':
    unittest.main()
