"""Read an installation's state through the update probe and compare it across an update."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from installation_verifier import runner

_UPDATE_PROBE = Path(__file__).with_name('update_probe.py')


_PROBE_SCHEMA = 5


def update_pipeline_readback(
    drive, *, python=None, probe_models=False, verify_vectors=True, expected_additions=None,
):
    script = _UPDATE_PROBE.read_text(encoding='utf-8') + (
        f'\nprint(json.dumps(snapshot(probe_models={probe_models!r}, '
        f'verify_vectors={verify_vectors!r}, expected_additions={expected_additions!r}), sort_keys=True))\n'
    )
    outcome = drive.probe_python(script, python=python, timeout=300)
    payload = runner.json_object(outcome) if outcome.ok else None
    if payload is None or payload.get('schema') != _PROBE_SCHEMA:
        payload = None
    return outcome, payload


_FIELD_MAPS = frozenset({'records', 'events', 'stored_records', 'stored_events'})


def pipeline_evidence(state):
    """A readback for the receipt: counts, identities, and digests, never field maps."""
    if not isinstance(state, dict):
        return {}
    return {key: value for key, value in state.items() if key not in _FIELD_MAPS}


def _entry_differences(label, before, after):
    """Field-level differences between two ``{id: {field: digest}}`` maps."""
    problems = [f'{label} {key} is missing afterwards' for key in sorted(before.keys() - after.keys())]
    problems += [f'{label} {key} appeared' for key in sorted(after.keys() - before.keys())]
    for key in sorted(before.keys() & after.keys()):
        changed = sorted(
            field for field in before[key].keys() | after[key].keys()
            if before[key].get(field) != after[key].get(field)
        )
        if changed:
            problems.append(f'{label} {key} changed {changed}')
    return problems


_PRESERVED_COUNTS = (
    'memory_records', 'memory_events', 'memory_chunks',
    'corpus_chunks', 'corpus_parents', 'corpus_atoms',
)


_DERIVED_DIGESTS = ('corpus_content_sha256', 'corpus_vectors_sha256', 'memory_vectors_sha256')


# What a rollback restores exactly, beyond the canonical memory: a forward
# update may legitimately change each of these.
_RESTORED_IDENTITIES = (
    'record_holds_sha256', 'corpus_rows_sha256', 'corpus_parent_rows_sha256', 'generation_pointer',
    'update_state_sha256', 'pending_update_state_sha256', 'profile_record_sha256',
)


def _preservation_problems(before, after):
    """What both directions owe: the same records, events, counts and corpus."""
    problems = _entry_differences('record', before['records'], after['records'])
    problems += _entry_differences('event', before['events'], after['events'])
    if (
        before['events'].keys() == after['events'].keys()
        and before['event_order_sha256'] != after['event_order_sha256']
    ):
        problems.append('the event history order changed')
    stored_before, stored_after = before['stored_records'], after['stored_records']
    problems += [f'stored record {key} is missing afterwards' for key in sorted(stored_before.keys() - stored_after.keys())]
    problems += [f'stored record {key} appeared' for key in sorted(stored_after.keys() - stored_before.keys())]
    problems += [
        f'{key} {before[key]} -> {after[key]}'
        for key in _PRESERVED_COUNTS if before[key] != after[key]
    ]
    if before['corpus_atoms'] <= 0:
        problems.append('the baseline holds no corpus atoms')
    if before['corpus_atoms_sha256'] != after['corpus_atoms_sha256']:
        problems.append('corpus source atoms changed')
    if before.get('classifier_installed') != after.get('classifier_installed'):
        problems.append('the classifier choice changed')
    if before['embedding_identity'] == after['embedding_identity']:
        problems += [
            f'{key} changed under the same embedding identity'
            for key in _DERIVED_DIGESTS if before[key] != after[key]
        ]
    return problems


def _settling_problems(after):
    """Work a finished update must not leave behind, in either direction."""
    problems = []
    if after.get('maintenance_active') is not False:
        problems.append('maintenance is still active')
    if not after.get('projection_matches'):
        problems.append('the memory projection does not match its records')
    if after.get('pending_projection') != 0 or after.get('pending_withdrawals') != 0:
        problems.append('projection work is still pending')
    return problems


def _restoration_problems(before, after):
    """A rollback restores bytes; loading could hide a normalized change."""
    stored_before, stored_after = before['stored_records'], after['stored_records']
    problems = [
        f'stored record {key} changed its bytes'
        for key in sorted(stored_before.keys() & stored_after.keys())
        if stored_before[key] != stored_after[key]
    ]
    if before['stored_events'] != after['stored_events']:
        problems.append('stored events changed their bytes or order')
    problems += [
        f'{key} differs from the predecessor before the update'
        for key in (
            'embedding_identity', 'fingerprints', 'drift',
            'active_profile', 'profile_mode', *_RESTORED_IDENTITIES,
        )
        if before.get(key) != after.get(key)
    ]
    return problems


def _currency_problems(after):
    """What only a candidate owes: everything fully current for the new runtime."""
    problems = []
    if after.get('drift') != []:
        problems.append(f"drift remains: {after.get('drift')}")
    if after.get('valid_corpus_vectors') != after['corpus_chunks']:
        problems.append('some corpus vectors are missing or invalid')
    installed, placements = after.get('classifier_installed'), after.get('classifier_placements')
    if type(installed) is not bool:
        problems.append('the classifier installation state was not read')
    elif not installed:
        if placements:
            problems.append('classifier placements exist without an installed classifier')
    elif not (
        isinstance(placements, list) and len(placements) == 1
        and {row.get('role') for row in placements} == {'bulk_classification'}
        and all(
            row.get('expected_provider') == row.get('actual_provider') and row.get('actual_provider')
            for row in placements
        )
    ):
        problems.append('classifier placements do not match the selected profile')
    return problems


def load_expected_additions(path):
    """Read passage and parent identifiers mapped to digests of their JSON-encoded text."""
    try:
        data = json.loads(Path(path).read_bytes())
        if (isinstance(data, dict) and data.keys() == {'passages', 'parents'}
                and all(isinstance(rows, dict) for rows in data.values())
                and any(data.values()) and all(
                    key and isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}', digest)
                    for rows in data.values() for key, digest in rows.items())):
            return data
    except (OSError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    raise argparse.ArgumentTypeError('expected passage and parent ids mapped to SHA-256 text digests')


def _retained_corpus(before, after, expected):
    check = after.get('addition_check')
    if not isinstance(check, dict) or check.get('added') != expected:
        return ['the observed additions differ from the expected passage or parent identities or text']
    remaining = check.get('retained')
    counts = {'corpus_chunks': len(expected['passages']), 'corpus_parents': len(expected['parents']),
              'corpus_atoms': check.get('added_atoms')}
    keys = (*counts, 'corpus_atoms_sha256', 'corpus_vectors_sha256', 'corpus_content_sha256')
    if not isinstance(remaining, dict) or remaining.keys() != set(keys):
        return ['the retained corpus readback is incomplete']
    problems = [f'{key} changed in the retained corpus' for key in keys if before[key] != remaining[key]]
    for key, added in counts.items():
        if type(added) is not int or added < 0 or after[key] != before[key] + added:
            problems.append(f'{key} does not account for the expected additions')
    return problems


def pipeline_problems(before, after, *, candidate, expected_additions=None):
    """Why *after* does not preserve *before*, as named problems; empty when it does.

    Canonical records and their events are compared field by field, event
    history in order, every stored record by id, every count exactly, and the
    corpus source atoms by digest. Content and vector digests must also hold
    while the embedding identity is unchanged. After a candidate update the
    state must be fully current; after a restored predecessor it must equal
    the state before: stored bytes, stamps, profile, and every restorable
    identity included.
    """
    if not isinstance(before, dict) or not isinstance(after, dict):
        return ['a pipeline readback is missing']
    required = (
        'records', 'events', 'event_order_sha256', 'stored_records', 'stored_events',
        *_PRESERVED_COUNTS, 'corpus_atoms_sha256', 'embedding_identity', *_DERIVED_DIGESTS,
        *_RESTORED_IDENTITIES,
    )
    missing = [key for key in required if key not in before or key not in after]
    if missing:
        return [f'a pipeline readback lacks {missing}']
    preserved = after
    if expected_additions:
        if not candidate:
            return ['an exact rollback cannot include additions']
        problems = _retained_corpus(before, after, expected_additions)
        if problems:
            return problems
        preserved = {**after, **after['addition_check']['retained']}
    return (
        _preservation_problems(before, preserved)
        + _settling_problems(after)
        + (_currency_problems(after) if candidate else _restoration_problems(before, after))
    )


def unchanged_pipeline_problems(before, after):
    """Cleanup owes exact preservation and a still-valid serving candidate."""
    return (pipeline_problems(before, after, candidate=False)
            + pipeline_problems(after, after, candidate=True))
