"""Read the evidence for a workspace's suggestions inside its serving snapshot."""
from __future__ import annotations

import json
import re
import struct
from collections import Counter, defaultdict

# A fingerprint may seed at most 496 unordered candidate pairs (32 choose 2).
# More frequent fingerprints still count in the exact comparison of a candidate.
UNIT_FILE_CAP = 32
_NAME_NUMBERS = re.compile(r'(?<![A-Za-z0-9])(?:v(?:er(?:sion)?)?[-_ ]*)?(\d+(?:\.\d+)*)(?![A-Za-z0-9])', re.I)


def content_signals(evidence):
    """Single-file suggestions are functions of text alone; tables supply no pattern evidence."""
    found = {}
    if evidence['word_count'] < 40:
        found['nearly_empty'] = {'words': evidence['word_count']}
    lines = evidence['pattern_line_count']
    if lines >= 5 and evidence['sentence_line_share'] < .05:
        found['no_readable_sentences'] = {'lines': lines, 'sentence_line_share': evidence['sentence_line_share']}
        if 5 * evidence['distinct_templates'] <= lines:
            found['looks_like_machine_output'] = {'lines': lines, 'templates': evidence['distinct_templates']}
    return found


def _versioned_name(path):
    name = path.rsplit('/', 1)[-1].casefold()
    parts, versions = [], []
    end = 0
    for number in _NAME_NUMBERS.finditer(name):
        parts.append(name[end:number.start(1)])
        versions.append(tuple(map(int, number[1].split('.'))))
        end = number.end(1)
    return (*parts, name[end:]), versions


def _older(left, right):
    if left[2] is None or right[2] is None or left[2] >= right[2]:
        return False
    a, av = _versioned_name(left[0])
    b, bv = _versioned_name(right[0])
    return a != b or all(x <= y for x, y in zip(av, bv, strict=True))


def copy_comparisons(conn, workspace, cap=UNIT_FILE_CAP, *, visibility=None):
    """Stream the incomplete files and exact multiset overlap of seeded pairs in this snapshot."""
    if cap < 1:
        raise ValueError('the unit file cap must be positive')
    admission, params = visibility.sql(alias='d') if visibility and visibility.excluded else ('1', ())
    all_visible = '' if not params else 'AND file_id IN (SELECT file_id FROM members)'
    members = f"""
        WITH bounds(workspace, cap) AS (VALUES (?1, ?2)), members AS NOT MATERIALIZED (
          SELECT h.file_id, d.source_path AS path, length(h.units)/32 AS n,
                 d.input_sha256_bytes AS whole, l.verdict_mtime_ns AS mtime
          FROM documents d JOIN document_hygiene h ON h.document_id=d.id
          LEFT JOIN ledger_files l USING(workspace_id, source_path)
          WHERE d.workspace_id=(SELECT workspace FROM bounds) AND d.origin='corpus' AND ({admission})
        ), postings AS NOT MATERIALIZED (
          SELECT fingerprint, file_id, occurrences FROM document_unit_postings WHERE workspace_id=?1 {all_visible}
        ) """
    unexamined = (row[0] for row in conn.execute(members + """
        , common AS (SELECT fingerprint FROM postings GROUP BY fingerprint HAVING count(*)>?2)
        SELECT m.path FROM common f JOIN postings p USING(fingerprint)
        JOIN members m USING(file_id) GROUP BY m.file_id
        HAVING 5*sum(p.occurrences)>=3*m.n ORDER BY m.path
    """, (workspace, cap, *params)))
    # Drive the join by rare fingerprints. Joining the postings first expands a
    # single popular unit to billions of pairs before the cap can discard it.
    # Only the least shared seed emits its pair; no global pair set is needed.
    pairs = conn.execute(members + """
        , rare AS (SELECT fingerprint FROM postings GROUP BY fingerprint HAVING count(*) BETWEEN 2 AND ?2),
        seeds AS (
          SELECT p.file_id AS a, q.file_id AS b FROM rare f
          CROSS JOIN postings p ON p.fingerprint=f.fingerprint
          CROSS JOIN postings q ON q.fingerprint=f.fingerprint AND q.file_id>p.file_id
          WHERE NOT EXISTS (
            SELECT 1 FROM document_unit_postings x JOIN document_unit_postings y
              ON y.file_id=q.file_id AND y.fingerprint=x.fingerprint
            WHERE x.file_id=p.file_id AND x.fingerprint<f.fingerprint AND NOT EXISTS (
              SELECT 1 FROM postings z WHERE z.fingerprint=x.fingerprint LIMIT 1 OFFSET ?2
            )
          )
        )
        SELECT a.path, a.n, a.mtime, b.path, b.n, b.mtime,
               (SELECT sum(min(x.occurrences,y.occurrences)) FROM document_unit_postings x
                JOIN document_unit_postings y ON y.file_id=b.file_id AND y.fingerprint=x.fingerprint
                WHERE x.file_id=a.file_id) AS overlap
        FROM seeds s JOIN members a ON a.file_id=s.a JOIN members b ON b.file_id=s.b
        WHERE a.whole<>b.whole
    """, (workspace, cap, *params))
    return unexamined, pairs


def literal_ignore_line(path, *, folder=False):
    """Anchor a literal path, including gitignore metacharacters and trailing spaces."""
    literal = re.sub(r'([\\?*\[\]])', r'\\\1', path).replace(' ', '[ ]')
    return '/' + literal + ('/' if folder else '')


def copy_matches(conn, workspace_id, *, cap=UNIT_FILE_CAP, visibility=None):
    """Return incomplete paths and a stream of all confirmed copy and version suggestions.

    Identical groups are represented by their first path and every other member. This costs
    one row per duplicate even when a group has more members than the unit frequency cap.
    """
    incomplete, pairs = copy_comparisons(conn, workspace_id, cap, visibility=visibility)
    return incomplete, _copy_matches(conn, workspace_id, pairs, visibility)


def _copy_matches(conn, workspace_id, pairs, visibility):
    previous_digest = representative = None
    admission, params = visibility.sql(alias='d') if visibility else ('1', ())
    for path, digest, units in conn.execute(f"""
        SELECT d.source_path, d.input_sha256_bytes, length(h.units)/32
        FROM documents d JOIN document_hygiene h ON h.document_id=d.id
        WHERE d.workspace_id=? AND d.origin='corpus' AND ({admission}) ORDER BY d.input_sha256_bytes, d.source_path
    """, (workspace_id, *params)):
        if digest == previous_digest:
            yield path, 'copy', {'path': representative, 'share': 1.0, 'shared_units': units, 'identical_file': True}
        else:
            previous_digest, representative = digest, path
    for row in pairs:
        left, right, shared = row[:3], row[3:6], row[6]
        for a, b in ((left, right), (right, left)):
            if shared * 10 < 6 * a[1]:
                continue
            if shared * 10 >= 9 * max(a[1], b[1]) and a[0] < b[0]:
                continue
            older = _older(a, b)
            conflict = a[2] is not None and b[2] is not None and a[2] < b[2] and not older
            signals = []
            if older:
                signals.append('older_version')
            if shared * 10 >= 9 * a[1] or conflict:
                signals.append('copy')
            for signal in signals:
                yield a[0], signal, {'path': b[0], 'share': shared / a[1], 'shared_units': shared}


def _content(conn, workspace_id, visibility):
    admission, params = visibility.sql(alias='d') if visibility else ('1', ())
    for path, features in conn.execute(f"""
        SELECT d.source_path, h.features FROM documents d JOIN document_hygiene h ON h.document_id=d.id
        WHERE d.workspace_id=? AND d.origin='corpus' AND ({admission})
    """, (workspace_id, *params)):
        if reasons := content_signals(json.loads(features)):
            yield path, reasons


def flagged_file_count(conn, workspace_id, *, visibility=None):
    """The number of distinct files meeting a suggestion, independent of grouping and inbound references."""
    flagged = {path for path, _ in _content(conn, workspace_id, visibility)}
    _, matches = copy_matches(conn, workspace_id, visibility=visibility)
    flagged.update(path for path, _, _ in matches)
    return len(flagged)


def matching_examples(conn, workspace, path, other):
    """Show up to three shared units in source order, with one-based positions in both files."""
    from daecore.documents.record_units import decode_record_units
    from daecore.storage.index.payloads import read_text_payloads

    units, spans, text_key, record_key = conn.execute(
        'SELECT h.units, h.spans, d.text_sha256_bytes, d.record_units_ref_bytes '
        'FROM document_hygiene h JOIN documents d ON d.id=h.document_id WHERE workspace_id=? AND source_path=?',
        (workspace, path)).fetchone()
    target, = conn.execute('SELECT h.units FROM document_hygiene h JOIN documents d ON d.id=h.document_id '
                           'WHERE workspace_id=? AND source_path=?', (workspace, other)).fetchone()
    first = {}
    for i in range(0, len(target), 32):
        first.setdefault(target[i:i+32], i//32)
    positions = []
    for offset in range(0, len(units), 32):
        there = first.pop(units[offset:offset+32], None)
        if there is not None:
            positions.append((offset//32, there))
            if len(positions) == 3:
                break
    if not positions:
        return []
    text, = read_text_payloads(conn, (text_key if spans else record_key,))
    records = None if spans else decode_record_units(text)
    examples = []
    for here, there in positions:
        if records is None:
            start, end = struct.unpack_from('>II', spans, 8 * here)
            sample = text[start:min(end, start+160)]
        else:
            sample = records[here][:160]
        examples.append({'unit': here+1, 'other_unit': there+1, 'text': sample})
    return examples


def workspace_review(conn, workspace_id, *, cap=UNIT_FILE_CAP, visibility=None):
    """Return each flagged file once, with its strongest example of each reason."""
    flagged = dict(_content(conn, workspace_id, visibility))
    incomplete, matches = copy_matches(conn, workspace_id, cap=cap, visibility=visibility)
    for path, signal, facts in matches:
        reasons = flagged.setdefault(path, {})
        old = reasons.get(signal)
        if old and old.get('identical_file'):
            continue
        if old is None or (-facts['share'], facts['path']) < (-old['share'], old['path']):
            reasons[signal] = facts
    groups = defaultdict(list)
    for path, reasons in sorted(flagged.items()):
        lane = conn.execute('SELECT source_name FROM ledger_files WHERE workspace_id=? AND source_path=?',
                            (workspace_id, path)).fetchone()
        declaration = lane[0] if lane else None
        groups[path.rpartition('/')[0], declaration].append({'path': path, 'signals': reasons})
    # One literal folder rule also matches its descendants. Attribute all affected flagged
    # descendants to the same group and count each file once in the proposed action.
    group_folders = {key for key, files in groups.items() if len(files) > 1}
    combined = defaultdict(list)
    for (folder, declaration), files in groups.items():
        parts = folder.split('/') if folder else []
        matched = next((prefix for i in range(len(parts) + 1)
                        if ((prefix := '/'.join(parts[:i])), declaration) in group_folders), None)
        for file in files:
            combined[matched if matched is not None else file['path'], declaration, matched is not None].append(file)
    rendered = []
    for (path, declaration, group), files in combined.items():
        line = (literal_ignore_line(path, folder=group) if path else '/*') if not declaration else None
        rendered.append({'path': path or '.', 'files': sorted(files, key=lambda file: file['path']),
                         'folder': group, 'declaration': declaration, 'ignore_line': line, 'flagged_count': len(files),
                         'signal_counts': dict(Counter(k for f in files for k in f['signals']))})
    return {'flagged_count': len(flagged), 'unit_file_cap': cap,
            'not_fully_compared': list(incomplete), 'groups': rendered}
