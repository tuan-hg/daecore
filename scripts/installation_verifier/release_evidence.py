"""Check the evidence from an installed CI run before rehearsing a release.

The tagged checkout supplies the obligations. The receipt reports how its
runner met them. Artifact identities are checked separately by release_run.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from installation_verifier import profiles
from installation_verifier.receipt import (
    SCHEMA,
    STATUS_PASSED,
    distribution,
    measurement_verdict,
    scenario_coverage,
)


def read_release_receipt(path: Path) -> dict:
    """Never let the last of two conflicting fields decide the outcome."""
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError('duplicate field in the installed verifier receipt')
        return fields

    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique_fields)


def _rows(receipt: dict, key: str) -> list[dict]:
    rows = receipt.get(key)
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get('name'), str) or not row['name']
        for row in rows
    ):
        raise ValueError(f'missing or malformed release {key}')
    return rows


def _duration(value: object) -> bool:
    # JSON booleans compare equal to 0 and 1 in Python.
    return (type(value) is int or (isinstance(value, float) and math.isfinite(value))) and value >= 0


def _check_measurements(rows: list[dict], required: tuple[str, ...]) -> None:
    if sorted(row['name'] for row in rows) != sorted(required):
        raise ValueError('expected one result for every release measurement')
    for row in rows:
        name = row['name']
        raw = row.get('raw')
        if not isinstance(raw, list) or not raw or not all(map(_duration, raw)) or row.get('unit') != 'ms':
            raise ValueError(f'invalid samples for {name}')
        if type(row.get('samples')) is not int or row['samples'] != len(raw):
            raise ValueError(f'incorrect sample count for {name}')
        expected = distribution(raw)
        for field in ('min', 'p50', 'p95', 'p99', 'max'):
            if not _duration(row.get(field)) or row[field] != expected[field]:
                raise ValueError(f'{name} {field} disagrees with the samples')
        limit, _ = profiles.measurement_limit(name)
        verdict = measurement_verdict(expected['p95'], limit)
        if ('threshold' not in row or row['threshold'] != limit
                or row.get('verdict') != verdict or verdict not in (STATUS_PASSED, 'open')):
            raise ValueError(f'{name} did not meet the approved measurement policy')


def verify_release_evidence(receipt: dict, system: str) -> None:
    """Reject a partial or contradictory receipt, even with a passing summary."""
    if (not isinstance(receipt, dict) or receipt.get('schema') != SCHEMA
            or receipt.get('profile') != profiles.RELEASE or receipt.get('verdict') != STATUS_PASSED
            or not isinstance(receipt.get('host'), dict) or receipt['host'].get('system') != system
            or not isinstance(receipt.get('finished_at'), str) or not receipt['finished_at']
            or receipt.get('leaked_operator_paths') != [] or receipt.get('open_claims') != []):
        raise ValueError('CI did not record a passing installed release profile')

    # Match release-profile.yml. A receipt from a different exercise cannot
    # waive a key-store check by omitting it from its own list of obligations.
    artifact = receipt.get('artifact')
    if (not isinstance(artifact, dict) or artifact.get('requested_accelerator') != 'cpu'
            or artifact.get('update_crash_boundary') is not None):
        raise ValueError('expected the release CPU profile')
    profile = profiles.resolve(profiles.RELEASE)
    required = profile.required_scenarios(
        crash_at=None, accelerator='cpu', macos_keychain=system == 'Darwin', linux_keyring=system == 'Linux',
    )
    if receipt.get('required_scenarios') != list(required):
        raise ValueError('the required scenarios differ from the release profile')
    steps = _rows(receipt, 'steps')
    if any(step.get('status') != STATUS_PASSED for step in steps):
        raise ValueError('the receipt includes a step that did not pass')
    actual = scenario_coverage(required, steps)
    reported = receipt.get('scenario_coverage')
    if actual['missing']:
        raise ValueError(f"missing required release steps: {', '.join(actual['missing'])}")
    if reported != actual or reported['complete'] is not True:
        raise ValueError('the recorded steps do not prove complete release coverage')
    _check_measurements(_rows(receipt, 'measurements'), profile.measurements)
