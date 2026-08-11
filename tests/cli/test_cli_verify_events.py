"""CLI tests for event semantic-convention linting."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    src_path = str(ROOT / 'src')
    existing_pythonpath = env.get('PYTHONPATH')
    env['PYTHONPATH'] = (
        src_path if not existing_pythonpath else src_path + os.pathsep + existing_pythonpath
    )
    return subprocess.run(
        [sys.executable, '-m', 'daecore', *args],
        cwd=ROOT,
        env=env,
        encoding='utf-8',
        capture_output=True,
        check=False,
    )


def test_verify_events_cli_passes_for_valid_home(tmp_path) -> None:
    (tmp_path / 'mcp_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-05-26T00:00:00+00:00',
            'kind': 'read_audit',
            'level': 'info',
            'tool': 'recall_risks',
            'records_read': 1,
            'duration_ms': 4.0,
        }) + '\n',
        encoding='utf-8',
    )

    result = _run_cli('verify', 'events', '--home', str(tmp_path), '--format', 'json')

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload['ok'] is True
    assert payload['records_checked'] == 1


def test_verify_events_cli_fails_for_unknown_event_name(tmp_path) -> None:
    (tmp_path / 'mcp_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-05-26T00:00:00+00:00',
            'kind': 'read_audit_typo',
            'level': 'info',
        }) + '\n',
        encoding='utf-8',
    )

    result = _run_cli('verify', 'events', '--home', str(tmp_path), '--format', 'json')

    assert result.returncode == 1
    payload = json.loads(result.stdout)
    assert payload['ok'] is False
    assert payload['issues'][0]['code'] == 'unknown_event_name'
    assert payload['issues'][0]['file'] == 'mcp_events.jsonl'
