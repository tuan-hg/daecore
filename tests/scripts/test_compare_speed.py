"""Hosted machines vary, so only a slowdown beyond a system's own change, on two systems, is reported."""
from __future__ import annotations

import io
import json
import zipfile

import compare_speed
import pytest
import release_run
from compare_speed import BEFORE, RECENT

SYSTEMS = list(release_run.PROFILE_RUNNERS)
USUAL = {'recall_first': 1500.0, 'recall_warm': 500.0, 'status_warm': 600.0, 'version_probe': 200.0, 'memory_write_ack': 1200.0}


def _runs(now=None, *, everywhere=1.0):
    """Runs that wobble by a tenth. ``now`` maps a system to what its newest runs multiply."""
    runs = []
    for number in range(BEFORE + RECENT):
        newest = number >= BEFORE
        runs.append({system: {
            name: value * (0.95 + 0.05 * (number % 3))
            * ((now or {}).get(system, {}).get(name, everywhere) if newest else 1.0)
            for name, value in USUAL.items()} for system in SYSTEMS})
    return runs


@pytest.mark.parametrize(('now', 'everywhere', 'names'), [
    ({}, 1.0, []),
    ({SYSTEMS[0]: {'recall_first': 1.5}, SYSTEMS[2]: {'recall_first': 1.5}}, 1.0, ['recall_first']),
    ({SYSTEMS[0]: {'recall_first': 3.0}}, 1.0, []),
    ({}, 1.8, []),
    ({system: {'recall_warm': 1.5 * 1.8} for system in SYSTEMS}, 1.8, ['recall_warm']),
    ({system: {'recall_first': 0.5, 'status_warm': 0.5, 'version_probe': 0.5} for system in SYSTEMS}, 1.0, []),
], ids=['unchanged', 'two-systems', 'one-system', 'slow-machines', 'slower-on-slow-machines', 'others-got-faster'])
def test_only_a_slowdown_beyond_the_machines_own_on_two_systems_is_reported(now, everywhere, names):
    assert compare_speed.slower(compare_speed.changes(_runs(now, everywhere=everywhere))) == names


def test_one_slow_run_is_not_a_slowdown_and_a_new_measurement_has_nothing_to_compare():
    runs = _runs()
    for system in SYSTEMS:
        runs[-1][system]['recall_first'] *= 10
        for run in runs[-RECENT:]:
            run[system]['new_measurement'] = 9000.0
    found = compare_speed.changes(runs)
    assert compare_speed.slower(found) == [] and 'new_measurement' not in found


def _archive(rows) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, 'w') as archive:
        archive.writestr('release-receipt.json', json.dumps({'measurements': [
            *({'name': name, 'p50': value} for name, value in rows.items()), {'name': 'not_measured', 'p50': None}]}))
    return data.getvalue()


@pytest.fixture
def github(monkeypatch):
    """GitHub's two lists and its downloads, over the runs that ``serve`` is given, newest first."""
    def serve(runs, *, without=()):
        api, answers = f'{release_run.API}/repos/o/r/actions', {}
        newest_first = [(1000 + number, run) for number, run in enumerate(runs)][::-1]
        answers[f'{api}/workflows/tests.yml/runs?branch=main&event=push&status=completed&per_page=100&page=1'] = {
            'workflow_runs': [{'id': key, 'head_sha': f'{key}abcdef0123'} for key, _ in newest_first]}
        for key, run in newest_first:
            answers[f'{api}/runs/{key}/artifacts?per_page=100&page=1'] = {'artifacts': [
                {'name': f'release-profile-receipt-{system}', 'expired': False, 'archive_download_url': f'{key}/{system}'}
                for system in run if (key, system) not in without]
                + [{'name': 'release-profile-failure-1-macos-latest', 'expired': False, 'archive_download_url': 'never'}]}
            answers |= {f'{key}/{system}': _archive(rows) for system, rows in run.items()}
        monkeypatch.setattr(release_run, '_json', lambda url, token=None: answers[url])
        monkeypatch.setattr(release_run, '_fetch', lambda url, token=None: answers[url])
    return serve


def test_a_slowdown_fails_the_run_and_names_the_commits(github, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('GITHUB_STEP_SUMMARY', str(tmp_path / 'summary.md'))
    github(_runs({system: {'recall_first': 2.0} for system in SYSTEMS}))
    assert compare_speed.main(['--repo', 'o/r']) == 1
    shown = capsys.readouterr().out
    assert f'recall_first. Look at what changed from {1000 + BEFORE - 1}abcde to {1000 + BEFORE + RECENT - 1}abcde.' in shown
    assert '1500 → 3000' in shown and 'not_measured' not in shown
    assert (tmp_path / 'summary.md').read_text(encoding='utf-8') == shown


def test_a_run_without_all_three_receipts_is_left_out(github, monkeypatch, capsys):
    monkeypatch.delenv('GITHUB_STEP_SUMMARY', raising=False)
    runs = _runs()
    github([*runs, runs[-1]], without={(1000 + BEFORE + RECENT, SYSTEMS[1])})
    assert compare_speed.main(['--repo', 'o/r']) == 0
    assert f'to {1000 + BEFORE + RECENT - 1}abcde' in capsys.readouterr().out
    github(runs[1:])
    assert compare_speed.main(['--repo', 'o/r']) == 0
    assert f'Only {BEFORE + RECENT - 1} complete runs' in capsys.readouterr().out
