"""Check the file ledger against the tables it will replace, with its own reading of them.

The expectation is derived here from the raw records: the source manifest with its discovery receipt, the
parser, discovery and header rows of the ingestion report, and the passages table, with the discovery inventory
for fingerprints. Nothing is taken from the code that writes the ledger. A file any of those records names needs
a row. Every difference is reported; a caller lists the ones it intends, each with the value the ledger holds
instead and the reason, and an unlisted difference, a listed one that does not happen and a listed one with
another value all fail.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass

# The report adds what a native reader omitted to the parser's reason; the ledger keeps it in its notes.
_OMITTED = '; omitted: '


@dataclass(frozen=True)
class Difference:
    path: str
    field: str
    expected: object
    actual: object


def refusal_without_fingerprint(*paths: str) -> dict:
    """The intended difference of a refused file: the receipt fingerprints it, and its ledger row carries none."""
    return {(path, 'fingerprint'): (None, 'a refusal row carries no fingerprint') for path in paths}


def _meta(conn, key):
    row = conn.execute('SELECT value FROM daecore_meta WHERE key = ?', (key,)).fetchone()
    return None if row is None else json.loads(row[0])


def _parsed_expectation(rows, order, options, count) -> dict:
    """What the first declaration's parser row, in the stanza's order, says the file's row holds."""
    _, name, origin, disposition, digest, reason = min(
        rows, key=lambda row: order.index(row[1]) if row[1] in order else len(order))
    lane = 'declared' if origin == 'declared' else 'discovered'
    owner = name if lane == 'declared' else None
    detail = (reason or '').split(_OMITTED)[0]
    want = {'lane': lane, 'source_name': owner, 'fingerprint': digest}
    if count:
        return want | {'verdict': 'indexed', 'reason': disposition, 'detail': detail, 'passage_count': count,
                       'stored_owner': (lane, owner), 'parser_options': options.get(name, {})}
    if disposition == 'unreadable':
        return want | {'verdict': None, 'passage_count': None, 'attempt_cause': detail}
    return want | {'verdict': 'left_out', 'reason': 'empty' if disposition in ('parsed', 'empty') else disposition,
                   'detail': detail, 'passage_count': None}


def _expected_files(conn, workspace_id: str) -> dict[str, dict]:
    from daecore.retrieval.build.discovery import ws_discovery_inventory_key
    from daecore.retrieval.workspace_resolution import ws_source_manifest_key

    manifest = _meta(conn, ws_source_manifest_key(workspace_id)) or {}
    sources = (manifest.get('config') or {}).get('sources', ())
    order = [source['name'] for source in sources]
    options = {source['name']: source.get('parser_options') or {} for source in sources}
    receipt = manifest.get('admission_report') or {}
    inventory = _meta(conn, ws_discovery_inventory_key(workspace_id)) or {}
    digests = {item['path']: item['sha256'] for item in inventory.get('candidates', ())}
    refused = {item['rel_path']: item['reason'] for item in receipt.get('rejected', ())}
    taken = {item['rel_path'] for item in receipt.get('admitted', ())}
    # The report's own record of discovery's decisions names files too.
    for path, verdict, reason in conn.execute(
            "SELECT source_path, verdict, reason FROM ingestion_report_entries WHERE workspace_id = ? "
            "AND entry_kind = 'admission' AND origin = 'discovered'", (workspace_id,)):
        if verdict == 'reject':
            refused.setdefault(path, reason)
        else:
            taken.add(path)
    stored: dict[str, set] = defaultdict(set)
    for path, passage in conn.execute(
            'SELECT source_path, id FROM chunks WHERE workspace_id = ? AND memory_id IS NULL', (workspace_id,)):
        stored[path].add(passage)
    parsed: dict[str, list] = defaultdict(list)
    for row in conn.execute(
            "SELECT source_path, source_name, origin, parser_disposition, input_content_sha256, reason "
            "FROM ingestion_report_entries WHERE workspace_id = ? AND entry_kind = 'parser'", (workspace_id,)):
        parsed[row[0]].append(tuple(row))
    expected: dict[str, dict] = {}
    # The inventory lists every file discovery's walk saw, those a declaration owns included, and a declared
    # file's update does not refresh it: it supplies fingerprints, never membership.
    for path in set(parsed) | set(refused) | taken | set(stored):
        count = len(stored.get(path, ()))
        if path in refused:
            expected[path] = {'lane': 'discovered', 'source_name': None, 'verdict': 'left_out', 'reason': 'refused',
                              'detail': refused[path], 'passage_count': None,
                              'fingerprint': digests.get(path)}
        elif parsed.get(path):
            expected[path] = _parsed_expectation(parsed[path], order, options, count)
        else:
            # Named by the receipt, discovery's rows or the passages but by no parser row: it still needs a row.
            expected[path] = {'verdict': 'indexed', 'passage_count': count} if count else {}
    return expected


def _observed(row) -> dict:
    fingerprint = row.stored_fingerprint if row.passage_count else (row.verdict_fingerprint or row.attempt_fingerprint)
    return {
        'lane': row.lane, 'source_name': row.source_name, 'verdict': row.verdict, 'reason': row.reason,
        'detail': row.detail, 'passage_count': row.passage_count, 'fingerprint': fingerprint,
        'stored_owner': (row.stored_lane, row.stored_source_name),
        'parser_options': None if row.stored_parser_options is None else json.loads(row.stored_parser_options),
        'attempt_cause': row.attempt_cause,
    }


def _workspace_differences(conn, workspace_id: str) -> list[Difference]:
    """The workspace's row against the report's header and, when discovery walked, its inventory."""
    from daecore.retrieval.build.discovery import ws_discovery_inventory_key
    from daecore.storage.index import file_ledger

    header = conn.execute('SELECT enumeration_complete, enumeration_error FROM ingestion_reports '
                          'WHERE workspace_id = ?', (workspace_id,)).fetchone()
    record = file_ledger.read_workspace(conn, workspace_id)
    if header is None or record is None:
        if header is None and record is None:
            return []
        return [Difference('', 'workspace', 'present' if header else 'absent', 'present' if record else 'absent')]
    want = {'complete': bool(header[0]), 'error': header[1]}
    got = {'complete': record.walk_complete, 'error': record.walk_error}
    inventory = _meta(conn, ws_discovery_inventory_key(workspace_id))
    if inventory is not None:
        want |= {'policy': inventory.get('ignore_sha256'),
                 'ignore_files': sorted(map(tuple, inventory.get('ignore_files', ())))}
        got |= {'policy': record.policy_sha256, 'ignore_files': sorted(map(tuple, json.loads(record.ignore_files)))}
    return [Difference('', f'workspace {field}', want[field], got[field]) for field in want if want[field] != got[field]]


def ledger_differences(conn, workspace_id: str, *, file_bytes: dict[str, bytes] | None = None) -> list[Difference]:
    """Every way the workspace's ledger disagrees with the tables it will replace.

    ``file_bytes`` maps paths to the bytes the caller knows each file holds; a stored or verdict fingerprint is
    then checked against their digest as well.
    """
    from daecore.storage.index import file_ledger

    expected = _expected_files(conn, workspace_id)
    actual = file_ledger.read_files(conn, workspace_id)
    differences = [Difference(path, 'row', 'present', 'absent') for path in sorted(expected.keys() - actual.keys())]
    differences += [Difference(path, 'row', 'absent', 'present') for path in sorted(actual.keys() - expected.keys())]
    for path in sorted(expected.keys() & actual.keys()):
        want, seen = expected[path], _observed(actual[path])
        differences += [Difference(path, field, want[field], seen[field])
                        for field in want if want[field] != seen[field]]
        if file_bytes is not None and path in file_bytes and seen['fingerprint'] is not None:
            real = hashlib.sha256(file_bytes[path]).hexdigest()
            if seen['fingerprint'] != real:
                differences.append(Difference(path, 'fingerprint bytes', real, seen['fingerprint']))
    return differences + _workspace_differences(conn, workspace_id)


def assert_ledger_agrees(conn, workspace_id: str, *, intended: dict | None = None,
                         file_bytes: dict[str, bytes] | None = None) -> None:
    """Fail on a difference ``intended`` does not list, on a listed one that does not happen, and on a listed one
    whose ledger value is not the listed value.

    ``intended`` maps ``(path, field)`` to ``(the value the ledger holds, the reason it differs)``.
    """
    intended = intended or {}
    found = {(item.path, item.field): item for item in ledger_differences(conn, workspace_id, file_bytes=file_bytes)}
    unlisted = [found[key] for key in found.keys() - intended.keys()]
    missing = sorted(intended.keys() - found.keys())
    other = [found[key] for key in found.keys() & intended.keys() if found[key].actual != intended[key][0]]
    assert not unlisted and not missing and not other, (
        f'unlisted differences: {unlisted}; listed but absent: {missing}; listed with another value: {other}')
