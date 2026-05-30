"""SituationVector builder (Salience stage 1 — Observe)."""
from __future__ import annotations

from daecore.salience.situation import SituationVector, build_situation


def test_build_situation_maps_all_fields():
    s = build_situation({
        'zone': 'payments',
        'file': 'api/src/pay.ts',
        'code_anchors': [{'file_path_pattern': 'pay.ts', 'symbol_name': 'charge'}],
        'tool': 'Edit',
        'prompt': 'fix the refund path',
        'recent_recall_ids': ['m1', 'm2'],
        'recent_edit_paths': ['api/src/pay.ts'],
        'session_id': 'sess-1',
        'context_window_tokens': 200000,
        'estimated_used_tokens': 90000,
    })
    assert s.zone == 'payments'
    assert s.file_path == 'api/src/pay.ts'
    assert s.code_anchors == ({'file_path_pattern': 'pay.ts', 'symbol_name': 'charge'},)
    assert s.tool == 'Edit'
    assert s.prompt == 'fix the refund path'
    assert s.recent_recall_ids == ('m1', 'm2')
    assert s.session_id == 'sess-1'
    assert s.context_window_tokens == 200000
    assert s.estimated_used_tokens == 90000


def test_zone_derived_from_file_when_not_supplied():
    assert build_situation({'file': 'api/src/x.ts'}).zone == 'api'
    assert build_situation({'file_path': 'apps/web/page.tsx'}).zone == 'apps'


def test_zone_derivation_handles_windows_separators():
    assert build_situation({'file': 'api\\src\\x.ts'}).zone == 'api'


def test_explicit_zone_wins_over_derivation():
    assert build_situation({'zone': 'custom', 'file': 'api/x.ts'}).zone == 'custom'


def test_empty_payload_safe_defaults():
    s = build_situation({})
    assert s == SituationVector()
    assert s.zone == 'unanchored'
    assert s.code_anchors == ()
    assert s.prompt == ''
    assert s.context_window_tokens == 0
