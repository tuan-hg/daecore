"""A passing verifier receipt requires the installed reader's own evidence."""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import (
    document_reader,
    lifecycle,
    memory_readback,
    profiles,
    published_update,
    runner,
    update_exercise,
)
from installation_verifier.receipt import Receipt, Step

from daecore.document_extraction.level import protections
from daecore.document_formats import READER_PACKAGES


def test_reader_proof_covers_the_platform_policy_and_every_reader():
    assert set(document_reader.PROTECTIONS) == set(protections(sys.platform))
    assert set(document_reader.FORMATS) == set(READER_PACKAGES)


@pytest.mark.usefixtures('held_decoder')
def test_every_format_is_read_with_only_what_an_installation_has(tmp_path, monkeypatch):
    """The check runs inside an installation, which has no library that writes Word or PowerPoint files."""
    for library in ('docx', 'pptx'):
        monkeypatch.setitem(sys.modules, library, None)
    fixtures = runpy.run_path(str(Path(__file__).resolve().parents[3] / document_reader.FIXTURES))
    assert document_reader.read_formats(fixtures, tmp_path) == dict.fromkeys(document_reader.FORMATS, True)


@pytest.mark.parametrize('profile', profiles.names())
def test_missing_reader_check_cannot_pass_any_profile(profile, tmp_path):
    required = profiles.resolve(profile).scenarios
    book = Receipt(path=tmp_path / 'receipt.json', profile=profile, required_scenarios=required,
                   run_id='reader', started_at='2026-12-13T00:00:00Z', roles={})
    try:
        for name in required:
            if name != profiles.READER_SCENARIO:
                book.step(Step(name=name, status='passed'))
        assert book.finish(finished_at='2026-12-13T00:01:00Z') != 'passed'
        assert book.payload['scenario_coverage']['missing'] == [profiles.READER_SCENARIO]
    finally:
        book.close()


@pytest.mark.parametrize('profile', [profiles.RELEASE, profiles.UPDATE, profiles.PUBLISHED])
def test_each_update_checks_the_candidate_before_removal(verify_installation, monkeypatch, profile, tmp_path):
    """A candidate with a paused reader must fail even after a successful install or update."""
    events = []
    def candidate_ready(*args, **kwargs):
        events.append('candidate')
        return True

    monkeypatch.setattr(lifecycle, 'exercise_lifecycle', candidate_ready)
    monkeypatch.setattr(update_exercise, 'exercise_update', candidate_ready)
    monkeypatch.setattr(published_update, 'exercise_published_update', candidate_ready)
    monkeypatch.setattr(memory_readback, 'record_relevance_mapping', lambda *args, **kwargs: True)
    outcome = runner.Outcome(('python',), 0, '{"level":"moment","formats":{},"protections":{}}', '', 1)
    drive = SimpleNamespace(
        active_runtime_python=lambda: Path('candidate'), probe_python=lambda *args, **kwargs: outcome,
        retain_for_diagnosis=lambda failed: events.append(failed),
        record=lambda name, **row: events.append((name, row['status'])),
        receipt=SimpleNamespace(payload={}, open_claim=lambda **claim: events.append(claim['name'])),
    )
    args = SimpleNamespace(expected_corpus_additions=None, baseline_manifest=tmp_path / 'baseline.json',
                           candidate_source=tmp_path, update_crash_at=None, after_crash=None, accelerator='cpu',
                           dependency_wheel=[], baseline_dependency_wheel=[], measurement_obligations=())
    result = verify_installation._ExerciseResult()
    verify_installation._EXERCISES[profile](
        drive, args, result, manifest=tmp_path / 'candidate.json', payload={'package': {'version': '1.0'}},
        baseline=(Path('base.whl'), Path('base.tar.gz'), {}), tooling_root=tmp_path, candidate_wheel=Path('new.whl'),
    )
    assert events == ['candidate', outcome, (profiles.READER_SCENARIO, 'failed'), *profiles.FULL_REMOVAL_SCENARIOS]
    assert not result.cacheable


@pytest.mark.parametrize('fault', [
    None, 'no_runtime', 'paused', 'incomplete', 'allowed', 'unconfirmed', 'missing_format', 'wrong_type',
    'timeout', 'malformed',
])
def test_reader_receipt_requires_a_held_level_paired_denials_and_all_reads(fault):
    python = Path('candidate') if fault != 'no_runtime' else None
    results = []
    retained = []
    evidence = {'level': 'held', 'protections': dict.fromkeys(document_reader.PROTECTIONS, 'denied'),
                'formats': dict.fromkeys(document_reader.FORMATS, True)}
    if fault == 'paused':
        evidence['level'] = 'moment'
    if fault == 'incomplete':
        del evidence['protections']['network']
    if fault in ('allowed', 'unconfirmed'):
        evidence['protections']['write'] = fault
    if fault == 'missing_format':
        del evidence['formats']['pptx']
    if fault == 'wrong_type':
        evidence['formats']['pdf'] = 1

    def reply(script, *, python, timeout):
        assert python == Path('candidate')
        return runner.Outcome(('python', '-c', script), 124 if fault == 'timeout' else 0,
                              'invalid' if fault == 'malformed' else json.dumps(evidence), '', 1)

    drive = SimpleNamespace(active_runtime_python=lambda: python, probe_python=reply,
                            retain_for_diagnosis=retained.append,
                            record=lambda name, **row: results.append((name, row)))
    assert document_reader.exercise(drive) is (fault is None)
    (name, row), = results
    assert name == profiles.READER_SCENARIO
    assert row['status'] == ('passed' if fault is None else 'failed')
    assert bool(retained) == (fault not in (None, 'no_runtime'))
