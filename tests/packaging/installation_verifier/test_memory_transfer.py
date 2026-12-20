"""The release verifier must exercise both sides of an additive transfer."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from installation_verifier import (
    classifier_switch,
    document_reader,
    lifecycle,
    measurements,
    memory_readback,
    memory_transfer,
    profiles,
    removal,
    runner,
)
from installation_verifier.receipt import Receipt, Step

from tests.transfer._harness import DESTINATION_USER, TransferHomes


@pytest.mark.usefixtures('isolated_daemon_endpoint', 'offline_passage_geometry')
def test_transfer_probe_publishes_and_replays_a_real_file(tmp_path):
    homes = TransferHomes(tmp_path)
    homes.prepare_destination()
    shared = homes.seed_destination_record(memory_transfer.SHARED)
    folder = tmp_path / 'transfer'
    with homes.receiving():
        proof = memory_transfer.round_trip(folder)
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    assert proof['shared'] == shared
    assert destination['records'][proof['incoming']].content == memory_transfer.INCOMING
    assert not list(folder.glob('*.daecore'))
    assert len(list((homes.destination / 'imports').glob('*.json'))) == 1


def test_release_cannot_pass_without_transfer(tmp_path):
    required = profiles.resolve(profiles.RELEASE).scenarios
    book = Receipt(path=tmp_path / 'receipt.json', profile=profiles.RELEASE, required_scenarios=required,
                   run_id='transfer', started_at='2026-12-20T00:00:00Z', roles={})
    try:
        for name in required:
            if name != profiles.TRANSFER_SCENARIO:
                book.step(Step(name=name, status='passed'))
        assert book.finish(finished_at='2026-12-20T00:01:00Z') != 'passed'
        assert book.payload['scenario_coverage']['missing'] == [profiles.TRANSFER_SCENARIO]
    finally:
        book.close()


@pytest.mark.parametrize('fault', [None, 'export', 'import', 'probe', 'search', 'degraded', 'wrong_id',
                                   'unranked', 'local', 'arrival'])
def test_release_requires_transfer_and_both_readbacks_before_removal(verify_installation, tmp_path, monkeypatch, fault):
    events = []
    monkeypatch.setattr(lifecycle, 'exercise_lifecycle', lambda *a, **kw: True)
    monkeypatch.setattr(document_reader, 'exercise', lambda drive: True)
    monkeypatch.setattr(measurements, 'measure_envelope', lambda *a, **kw: events.append('measured'))
    monkeypatch.setattr(memory_readback, 'record_relevance_mapping', lambda *a, **kw: True)
    monkeypatch.setattr(classifier_switch, 'exercise_classifier_switch', lambda *a, **kw: True)
    monkeypatch.setattr(removal, 'exercise_removal', lambda drive: events.append('adopted') or True)
    monkeypatch.setattr(verify_installation, '_remove_completely',
                        lambda *a, passed, **kw: events.append(('remove', passed)))

    def response(**payload):
        return runner.Outcome(('installed',), 0, json.dumps(payload), '', 1)

    searches = 0

    def run(*args, **kwargs):
        nonlocal searches
        if args[0] == 'memory':
            if args[1] == fault:
                return response(ok=True)
            return runner.Outcome(('installed',), 2, '{"ok":false,"refusal_code":"usage"}', '', 1, accept=(2,))
        if args[0] == 'remember':
            return response(memory_id='local')
        if args[0] == 'status':
            return response(daemon={'state': 'running', 'recall_ready': True})
        if args[1] == '--inspect':
            identity = args[2]
            content = memory_transfer.SHARED if identity == 'local' else memory_transfer.INCOMING
            record = {'id': identity, 'content': 'wrong' if fault == identity else content}
            return response(ok=True, inspection={'id': identity, 'record': record})
        searches += 1
        if fault == 'search' or searches > 1:
            return runner.Outcome(('installed',), 1, '{"ok":false}', '', 1)
        return response(ok=True, channels={'memory': {'attempted': True, 'degraded': fault == 'degraded'}},
                        selection={'status': 'degraded' if fault == 'unranked' else 'confident'},
                        items=[{'channel': 'memory', 'excerpt': memory_transfer.INCOMING,
                                'reference': 'local' if fault == 'wrong_id' else 'arrival'}])

    drive = SimpleNamespace(
        box=SimpleNamespace(root=tmp_path), active_runtime_python=lambda: tmp_path / 'python', run=run,
        probe_python=lambda *a, **kw: response(shared='local', incoming=None if fault == 'probe' else 'arrival'),
        retain_for_diagnosis=lambda _: None, record=lambda name, **row: events.append((name, row['status'])),
    )
    verify_installation._EXERCISES[profiles.RELEASE](
        drive, SimpleNamespace(accelerator='cpu'), verify_installation._ExerciseResult(),
        tooling_root=tmp_path, candidate_wheel=tmp_path / 'candidate.whl',
    )
    assert events == ['measured', (profiles.TRANSFER_SCENARIO, 'failed' if fault else 'passed'),
                      *([] if fault else ['adopted']), ('remove', fault is None)]
