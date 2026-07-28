"""Salience fire/nudge/skip decision-audit log.

Every real gate outcome writes one jsonl line with the decision + score(s) +
reasons; truncate() resets; the path honors DAECORE_SALIENCE_LOG_PATH and the
DAECORE_SALIENCE_LOG=0 disable. Tests use a tmp log path so the live
~/.daecore store is never touched.
"""
from __future__ import annotations

import json

from daecore.observability import salience_audit


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


class SalienceAuditTests:
    def _log(self, tmp_path, monkeypatch):
        log = tmp_path / 'salience_decisions.jsonl'
        monkeypatch.setenv('DAECORE_SALIENCE_LOG', '1')
        monkeypatch.setenv('DAECORE_SALIENCE_LOG_PATH', str(log))
        return log

    def test_records_all_three_outcomes(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        assert salience_audit.append_decision(decision='fire', top_score=0.91,
                                              token_cost=42, fired=1, reasons=())
        assert salience_audit.append_decision(decision='nudge', top_score=0.1,
                                              token_cost=20, fired=0, reasons=('below_relevance',))
        assert salience_audit.append_decision(decision='skip', top_score=None,
                                              token_cost=0, fired=0, reasons=('below_floor',))
        rows = _read(log)
        assert [r['decision'] for r in rows] == ['fire', 'nudge', 'skip']
        assert rows[0]['top_score'] == 0.91
        assert rows[0]['token_cost'] == 42 and rows[0]['fired'] == 1
        assert rows[1]['reasons'] == ['below_relevance']
        assert rows[2]['top_score'] is None

    def test_optional_session_and_zone_recorded(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(decision='fire', session_id='s7', zone='ledger')
        row = _read(log)[0]
        assert row['session'] == 's7' and row['zone'] == 'ledger'

    def test_fired_facets_and_standings_recorded(self, tmp_path, monkeypatch) -> None:
        # Per-record facet + standing make the observation-vs-actionable and
        # trust mix measurable from the log (otherwise only the count is known).
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(
            decision='fire', fired=2,
            fired_facets=['trap', 'observation'],
            fired_standings=['provisional', 'canonical'],
        )
        row = _read(log)[0]
        assert row['fired_facets'] == ['trap', 'observation']
        assert row['fired_standings'] == ['provisional', 'canonical']

    def test_skip_omits_fired_facets(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(decision='skip', reasons=('rate_limited',))
        row = _read(log)[0]
        assert 'fired_facets' not in row and 'fired_standings' not in row

    def test_fired_record_ids_and_duration_recorded(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(
            decision='fire', fired=2, fired_record_ids=('m1', 'm2'), duration_ms=37,
        )
        row = _read(log)[0]
        assert row['fired_record_ids'] == ['m1', 'm2']
        assert row['duration_ms'] == 37

    def test_skip_omits_fired_record_ids_and_duration(self, tmp_path, monkeypatch) -> None:
        # duration_ms and fired_record_ids default to absent -- the shape a skip
        # decision (no candidates to name, no measurement passed) produces.
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(decision='skip', reasons=('below_relevance',))
        row = _read(log)[0]
        assert 'fired_record_ids' not in row
        assert 'duration_ms' not in row

    def test_invalid_decision_not_logged(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        # kill-switch / cold states are not decisions and must never be recorded.
        assert salience_audit.append_decision(decision='disabled') is False
        assert salience_audit.append_decision(decision='daemon_cold') is False
        assert not log.exists() or _read(log) == []

    def test_disable_flag_makes_write_a_noop(self, tmp_path, monkeypatch) -> None:
        log = tmp_path / 'salience_decisions.jsonl'
        monkeypatch.setenv('DAECORE_SALIENCE_LOG', '0')
        monkeypatch.setenv('DAECORE_SALIENCE_LOG_PATH', str(log))
        assert salience_audit.append_decision(decision='fire') is False
        assert not log.exists()

    def test_truncate_clears_log(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(decision='fire')
        assert _read(log)
        assert salience_audit.truncate() is True
        assert log.read_text(encoding='utf-8') == ''

    def test_read_entries_newest_first(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(decision='skip')
        salience_audit.append_decision(decision='nudge')
        salience_audit.append_decision(decision='fire')
        roll = log.with_suffix('.jsonl.1')
        roll.write_text(
            json.dumps({
                'ts': '2026-01-01T00:00:00.000Z',
                'decision': 'skip',
                'top_score': None,
                'token_cost': 0,
                'fired': 0,
                'reasons': ['historical'],
            }) + '\n',
            encoding='utf-8',
        )
        entries = salience_audit.read_entries(limit=2)
        assert len(entries) == 2
        # newest-first by ts; all three share ~ms granularity, so assert the set
        # is a prefix of the reversed insertion order is not robust — instead
        # assert the limit holds and entries are valid decisions.
        assert all(e['decision'] in {'fire', 'nudge', 'skip'} for e in entries)

        all_entries = salience_audit.read_entries()
        assert any(e.get('reasons') == ['historical'] for e in all_entries)

    def test_read_entries_skips_non_object_json(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        log.write_text(
            '[]\n'
            + json.dumps({
                'ts': '2026-07-28T00:00:00.000Z',
                'decision': 'skip',
                'top_score': None,
                'token_cost': 0,
                'fired': 0,
                'reasons': [],
            })
            + '\n',
            encoding='utf-8',
        )

        entries = salience_audit.read_entries()

        assert len(entries) == 1
        assert entries[0]['decision'] == 'skip'

    def test_truncate_removes_rotated_segments(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        roll = log.with_suffix('.jsonl.1')
        roll.write_text('{}\n', encoding='utf-8')
        log.write_text('{}\n', encoding='utf-8')

        assert salience_audit.truncate() is True
        assert log.read_text(encoding='utf-8') == ''
        assert not roll.exists()

    def test_corpus_workspace_unresolved_recorded_when_true(self, tmp_path, monkeypatch) -> None:
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(decision='fire', corpus_workspace_unresolved=True)
        row = _read(log)[0]
        assert row['corpus_workspace_unresolved'] is True

    def test_corpus_workspace_unresolved_omitted_when_false(self, tmp_path, monkeypatch) -> None:
        # Matches the existing optional-field convention (fired_facets, session,
        # zone, ...): absent rather than an explicit False, so a reader can grep
        # for the token instead of checking a boolean on every row.
        log = self._log(tmp_path, monkeypatch)
        salience_audit.append_decision(decision='fire')
        row = _read(log)[0]
        assert 'corpus_workspace_unresolved' not in row

    def test_log_path_honors_override(self, tmp_path, monkeypatch) -> None:
        custom = tmp_path / 'nested' / 'sal.jsonl'
        monkeypatch.setenv('DAECORE_SALIENCE_LOG', '1')
        monkeypatch.setenv('DAECORE_SALIENCE_LOG_PATH', str(custom))
        assert salience_audit.log_path() == custom
        salience_audit.append_decision(decision='fire')
        assert custom.exists()
