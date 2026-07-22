"""Multi-signal generated-memory conflict detection tests."""
from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path

from daecore.memory import (
    MemoryState,
    MemoryStore,
    MemoryTier,
    apply_agent_resolution,
    build_conflict_packets,
    resolve_conflicts,
)
from daecore.memory.conflict_signals import (
    cosine_similarity,
    embed_records,
    evaluate_conflict,
    shared_terms,
    tokens,
)
from daecore.memory.policy import (
    CONFLICT_FLAG_THRESHOLD,
    CONFLICT_SIGNAL_WEIGHTS,
    SEMANTIC_DIVERGENCE_COSINE_THRESHOLD,
)
from daecore.memory.schema import MemoryRecord, memory_id


def _record(content: str, *, workspace_id: str | None = None, tier: MemoryTier = MemoryTier.SHORT) -> MemoryRecord:
    return MemoryRecord(
        id=memory_id(content),
        content=content,
        tier=tier,
        workspace_id=workspace_id,
    )


def _config(root: Path):
    return types.SimpleNamespace(repo_root=root)


def _remember_with_facet(store, content: str, score: float, **kwargs):
    return store.remember(
        content,
        types=['trap'],
        facet_posteriors={'trap': score},
        classifier_version='test-classifier-v1',
        tau_version='test-tau-v1',
        **kwargs,
    )


class TokenizationTests(unittest.TestCase):
    def test_tokens_filter_stopwords_and_short_terms(self):
        self.assertEqual(
            tokens('Use TLS for production but not in dev'),
            {'tls', 'production', 'but', 'not', 'dev'},
        )

    def test_tokens_are_unicode_aware(self):
        result = tokens('使用 TLS 加密生产 traffic')
        self.assertIn('tls', result)
        self.assertIn('traffic', result)
        self.assertIn('加密生产', result)
        self.assertNotIn('使用', result)

    def test_tokens_keep_dotted_paths_and_dashed_identifiers(self):
        result = tokens('daecore.toml and store-id are first-class')
        self.assertIn('daecore.toml', result)
        self.assertIn('store-id', result)
        self.assertIn('first-class', result)

    def test_shared_terms_intersect_lowercased(self):
        overlap = shared_terms(
            _record('Mirror Daecore CHANGES to public repo'),
            _record('mirror daecore changes after every commit'),
        )
        self.assertEqual(overlap, {'mirror', 'daecore', 'changes'})


class DetectorTests(unittest.TestCase):
    def test_negation_asymmetry_fires_when_one_side_negated(self):
        report = evaluate_conflict(
            _record('Always run daecore refresh after pulling new sources'),
            _record('Never run daecore refresh after pulling new sources'),
        )
        self.assertIn('negation_asymmetry', {signal.name for signal in report.signals})

    def test_negation_asymmetry_self_compare_never_fires(self):
        # Self-compare (identical content both sides) must never fire
        # negation_asymmetry. Attribution note: this does NOT kill the
        # line-160 symmetry-guard mutant (`==` -> `!=`) in isolation -- for
        # identical content the redundant line-162
        # `left.content == right.content` guard independently blocks the
        # signal too (that mutant is already killed by
        # test_negation_asymmetry_fires_when_one_side_negated above, which
        # uses asymmetric content). Line 162 itself is unreachable dead code:
        # identical content guarantees identical match-truthiness, so
        # line 160 always returns None first -- no test can kill a mutant on
        # line 162 alone. This test only kills a mutant that disables BOTH
        # guards at once (e.g. an unconditional signal on identical content).
        rec = _record('Never run daecore refresh after pulling new sources')
        report = evaluate_conflict(rec, rec)
        self.assertEqual(report.signals, ())
        self.assertEqual(report.score, 0.0)
        self.assertFalse(report.flagged)

    def test_negation_asymmetry_below_min_shared_terms_does_not_fire(self):
        # Exactly 2 shared terms (CONFLICT_MIN_SHARED_TERMS - 1) with genuine
        # negation asymmetry must NOT fire. Kills a dropped/weakened
        # `len(shared) < CONFLICT_MIN_SHARED_TERMS` guard (removed entirely,
        # or the floor lowered to <= 2) -- NOT the `<` -> `<=` flip (2 <= 3
        # is still True, same outcome as `<`); that flip is killed by the
        # at-boundary sibling test below.
        left = _record('Never enable widget alpha')
        right = _record('Please enable widget beta')
        self.assertEqual(shared_terms(left, right), {'enable', 'widget'})  # N-1 == 2
        report = evaluate_conflict(left, right)
        self.assertNotIn('negation_asymmetry', {signal.name for signal in report.signals})

    def test_negation_asymmetry_fires_at_min_shared_terms_boundary(self):
        # Exactly CONFLICT_MIN_SHARED_TERMS=3 shared terms with negation
        # asymmetry MUST fire. Kills the `<` -> `<=` flip specifically:
        # 3 < 3 is False (original proceeds and fires) but 3 <= 3 is True (a
        # `<=` mutant would wrongly return None here); also kills
        # floor-raising mutants (3 -> 4).
        left = _record('Never enable widget alpha bravo')
        right = _record('Please enable widget alpha charlie')
        self.assertEqual(shared_terms(left, right), {'enable', 'widget', 'alpha'})  # N == 3
        report = evaluate_conflict(left, right)
        self.assertIn('negation_asymmetry', {signal.name for signal in report.signals})

    def test_antonym_pair_fires_on_opposed_direction(self):
        report = evaluate_conflict(
            _record('Agents must use parity-check before mirror push'),
            _record('Agents must not use parity-check before mirror push'),
        )
        self.assertIn('antonym_pair', {signal.name for signal in report.signals})

    def test_semantic_divergence_uses_cosine_when_available(self):
        report = evaluate_conflict(
            _record('Use TLS for all production database connections'),
            _record('Switch to plaintext for all production database connections'),
            cosine=0.30,
        )
        self.assertIn('semantic_divergence', {signal.name for signal in report.signals})
        signal = next(s for s in report.signals if s.name == 'semantic_divergence')
        self.assertEqual(signal.evidence['cosine'], 0.30)

    def test_semantic_divergence_boundary_does_not_fire(self):
        report = evaluate_conflict(
            _record('Use TLS for all production database connections'),
            _record('Switch to plaintext for all production database connections'),
            cosine=SEMANTIC_DIVERGENCE_COSINE_THRESHOLD,
        )
        self.assertNotIn('semantic_divergence', {signal.name for signal in report.signals})

    def test_numeric_disagreement_fires_for_same_key_different_value(self):
        report = evaluate_conflict(
            _record('Agent timeout=30s for daecore parity sync'),
            _record('Agent timeout=60s for daecore parity sync'),
        )
        signal = next(s for s in report.signals if s.name == 'numeric_disagreement')
        self.assertEqual(signal.evidence['key'], 'timeout')
        self.assertEqual(signal.evidence['unit'], 's')

    def test_numeric_disagreement_skips_when_units_differ(self):
        # Kills a dropped/weakened `left_unit != right_unit` guard in
        # _numeric_disagreement (e.g. collapsing the `or` down to just the
        # value check): same key with DIFFERENT values (30 vs 45) but
        # mismatched units must NOT fire -- a value-only check would wrongly
        # fire here since 30 != 45.
        report = evaluate_conflict(
            _record('Agent timeout=30s for daecore parity sync'),
            _record('Agent timeout=45m for daecore parity sync'),
        )
        self.assertNotIn('numeric_disagreement', {signal.name for signal in report.signals})

    def test_supersession_marker_is_weak_without_corroboration(self):
        report = evaluate_conflict(
            _record('Daecore parity hook is deprecated for new mirror flows'),
            _record('Daecore parity hook covers new mirror flows reliably'),
        )
        self.assertEqual({s.name for s in report.signals}, {'supersession_marker'})
        self.assertFalse(report.flagged)

    def test_different_workspace_short_circuits(self):
        # Two records attributed to DIFFERENT workspaces (both non-None) are
        # parallel truths about different codebases — never a conflict.
        report = evaluate_conflict(
            _record('Always use parity-check before push', workspace_id='ws-daecore'),
            _record('Never use parity-check before push', workspace_id='ws-companion'),
        )
        self.assertEqual(report.signals, ())
        self.assertFalse(report.flagged)

    def test_unattributed_record_still_conflicts(self):
        # An unattributed record (workspace_id=None) has no identity to
        # separate it — it conflicts with anything, attributed or not.
        report = evaluate_conflict(
            _record('Always use parity-check before push', workspace_id='ws-daecore'),
            _record('Never use parity-check before push'),
        )
        self.assertIn('antonym_pair', {signal.name for signal in report.signals})


class AggregationTests(unittest.TestCase):
    def test_negation_and_antonym_share_category_no_double_count(self):
        report = evaluate_conflict(
            _record('Agents must use parity-check before mirror push'),
            _record('Agents must not use parity-check before mirror push'),
        )
        self.assertIn('antonym_pair', {signal.name for signal in report.signals})
        self.assertIn('negation_asymmetry', {signal.name for signal in report.signals})
        self.assertAlmostEqual(report.score, CONFLICT_SIGNAL_WEIGHTS['antonym_pair'], places=6)

    def test_cross_category_signals_sum(self):
        report = evaluate_conflict(
            _record('Daecore retry-budget=30 for the parity worker pool today'),
            _record(
                'Daecore retry-budget=60 for the parity worker pool today; '
                'old approach replaced by the new manifest pipeline'
            ),
        )
        expected = (
            CONFLICT_SIGNAL_WEIGHTS['numeric_disagreement']
            + CONFLICT_SIGNAL_WEIGHTS['supersession_marker']
        )
        self.assertAlmostEqual(report.score, expected, places=6)
        self.assertTrue(report.flagged)

    def test_score_threshold_constant_matches_policy(self):
        self.assertEqual(CONFLICT_FLAG_THRESHOLD, 0.50)


class _FakeEmbedder:
    def __init__(self, vector_map: dict[str, list[float]]):
        self._map = vector_map

    def embed(self, texts, batch_size=8, parallel=1):
        for text in texts:
            yield self._map[text]


class CosineAndEmbedderTests(unittest.TestCase):
    def test_cosine_helper(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
        self.assertAlmostEqual(cosine_similarity([0.6, 0.8], [0.6, 0.8]), 1.0)
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 0.0])

    def test_embed_records_caches_vectors_by_id(self):
        a = _record('use tls everywhere')
        b = _record('switch to plaintext everywhere')
        vectors = embed_records([a, b], _FakeEmbedder({
            'use tls everywhere': [1.0, 0.0],
            'switch to plaintext everywhere': [0.0, 1.0],
        }))
        self.assertEqual(set(vectors), {a.id, b.id})
        # Kills an id<->vector mispairing (e.g. a reversed/off-by-one zip in
        # embed_records): pin each id to ITS OWN vector, not just the key set.
        self.assertEqual(vectors[a.id], [1.0, 0.0])
        self.assertEqual(vectors[b.id], [0.0, 1.0])


class ConflictPacketIntegrationTests(unittest.TestCase):
    def test_packet_includes_detection_evidence_with_signals(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            _remember_with_facet(
                store,
                'Agents must use parity-check before mirror push',
                0.85,
                tier=MemoryTier.SHORT,
            )
            _remember_with_facet(
                store,
                'Agents must not use parity-check before mirror push',
                0.60,
                tier=MemoryTier.SHORT,
            )
            packets = build_conflict_packets(store)
            detection = packets[0]['evidence']['detection']
            self.assertTrue(detection['flagged'])
            self.assertGreaterEqual(detection['score'], CONFLICT_FLAG_THRESHOLD)
            self.assertIn('antonym_pair', {s['name'] for s in detection['signals']})

    def test_semantic_only_conflict_caught_with_embedder(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            a_content = 'Configure database connections for production traffic'
            b_content = 'Tear down database connections for production traffic'
            store.remember(a_content, tier=MemoryTier.SHORT)
            store.remember(b_content, tier=MemoryTier.SHORT)
            packets = build_conflict_packets(store, embedder=_FakeEmbedder({
                a_content: [1.0, 0.0],
                b_content: [-1.0, 0.0],
            }))
            detection = packets[0]['evidence']['detection']
            self.assertEqual({s['name'] for s in detection['signals']}, {'semantic_divergence'})
            self.assertTrue(detection['flagged'])

    def test_embedder_failure_falls_back_to_lexical_signals(self):
        class _BoomEmbedder:
            def embed(self, texts, batch_size=8, parallel=1):
                raise RuntimeError('embedder offline')

        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            store.remember(
                'Always run daecore refresh after pulling new sources',
                tier=MemoryTier.SHORT,
            )
            store.remember(
                'Never run daecore refresh after pulling new sources',
                tier=MemoryTier.SHORT,
            )
            packets = build_conflict_packets(store, embedder=_BoomEmbedder())
            self.assertEqual(len(packets), 1)
            self.assertIsNone(packets[0]['evidence']['detection']['cosine'])

    def test_resolve_conflicts_uses_multi_signal_evaluator(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            winner = _remember_with_facet(
                store,
                'Agents must use parity-check before mirror push',
                0.90,
                tier=MemoryTier.SHORT,
                evidence={'source': 'test'},
            )
            loser = _remember_with_facet(
                store,
                'Agents must not use parity-check before mirror push',
                0.50,
                tier=MemoryTier.SHORT,
            )
            decisions = resolve_conflicts(store, apply=True)
            self.assertTrue(any(d.action.value == 'supersede' for d in decisions))
            loser_record = store.get(loser.id)
            self.assertEqual(loser_record.state, MemoryState.SUPERSEDED)
            self.assertEqual(loser_record.superseded_by, winner.id)

    def test_apply_agent_resolution_revalidates_active_conflict_pair(self):
        with tempfile.TemporaryDirectory() as td:
            store = MemoryStore(_config(Path(td)))
            winner = _remember_with_facet(
                store,
                'Agents must use parity-check before mirror push',
                0.90,
                tier=MemoryTier.SHORT,
            )
            loser = _remember_with_facet(
                store,
                'Agents must not use parity-check before mirror push',
                0.55,
                tier=MemoryTier.SHORT,
            )
            packet = build_conflict_packets(store)[0]
            result = apply_agent_resolution(store, {
                'conflict_id': packet['conflict_id'],
                'action': 'supersede',
                'winner_id': winner.id,
                'loser_id': loser.id,
                'confidence': 0.85,
                'reasoning': 'Daecore parity-check is the documented invariant.',
            })
            self.assertTrue(result['applied'])
            self.assertEqual(result['action'], 'supersede')
            self.assertEqual(store.get(loser.id).state, MemoryState.SUPERSEDED)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
