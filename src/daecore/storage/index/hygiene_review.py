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
    # The visibility list filters each posting reached by its fingerprint. Do
    # not turn it into a separate B-tree seek for every visible file per seed.
    all_visible = '' if not params else 'AND +file_id IN (SELECT file_id FROM members)'
    # Reserve ?1 and ?2 before the visibility predicate's anonymous parameters.
    members = f"""
        WITH bounds(workspace, cap) AS (VALUES (?1, ?2)), members AS NOT MATERIALIZED (
          SELECT h.file_id, d.source_path AS path, length(h.units)/32 AS n,
                 d.input_sha256_bytes AS whole
          FROM document_hygiene h JOIN documents d ON d.id=h.document_id
          WHERE d.workspace_id=?1 AND d.origin='corpus' AND ({admission})
        ), dated AS NOT MATERIALIZED (
          SELECT m.*, l.verdict_mtime_ns AS mtime FROM members m
          LEFT JOIN ledger_files l ON l.workspace_id=?1 AND l.source_path=m.path
        ), postings AS NOT MATERIALIZED (
          SELECT fingerprint, file_id, occurrences FROM document_unit_postings WHERE workspace_id=?1 {all_visible}
        ) """
    return _comparisons(conn, members, (workspace, cap, *params))


def _comparisons(conn, members, parameters):
    unexamined = (row[0] for row in conn.execute(members + """
        , common AS MATERIALIZED (SELECT fingerprint FROM postings GROUP BY fingerprint HAVING count(*)>?2)
        , totals AS (
          SELECT p.file_id, sum(p.occurrences) AS shared FROM common f
          CROSS JOIN postings p ON p.fingerprint=f.fingerprint GROUP BY p.file_id
        )
        SELECT m.path FROM totals t CROSS JOIN members m ON m.file_id=t.file_id
        WHERE 5*t.shared>=3*m.n ORDER BY m.path
    """, parameters))
    # Drive the join by rare fingerprints. Joining the postings first expands a
    # single popular unit to billions of pairs before the cap can discard it.
    # Only the least shared seed emits its pair. Seek backwards from each seed to the preceding
    # shared in-cap posting: the gaps scanned for one pair are disjoint in the smaller file.
    pairs = conn.execute(members + """
        , rare AS (SELECT fingerprint FROM postings GROUP BY fingerprint HAVING count(*) BETWEEN 2 AND ?2),
        seeds AS (
          SELECT f.fingerprint AS seed, a.path AS a_path, a.n AS a_n, a.mtime AS a_time,
                 b.path AS b_path, b.n AS b_n, b.mtime AS b_time,
                 CASE WHEN a.n<=b.n THEN p.file_id ELSE q.file_id END AS smaller,
                 CASE WHEN a.n<=b.n THEN q.file_id ELSE p.file_id END AS larger
          FROM rare f
          CROSS JOIN postings p ON p.fingerprint=f.fingerprint
          CROSS JOIN postings q ON q.fingerprint=f.fingerprint AND q.file_id>p.file_id
          JOIN dated a ON a.file_id=p.file_id JOIN dated b ON b.file_id=q.file_id
          WHERE a.whole<>b.whole
        )
        SELECT a_path, a_n, a_time, b_path, b_n, b_time,
               (SELECT sum(min(x.occurrences,y.occurrences)) FROM document_unit_postings x
                CROSS JOIN document_unit_postings y ON y.file_id=s.larger AND y.fingerprint=x.fingerprint
                WHERE x.file_id=s.smaller) AS overlap
        FROM seeds s WHERE (
            SELECT x.fingerprint FROM document_unit_postings x CROSS JOIN document_unit_postings y
              ON y.file_id=s.larger AND y.fingerprint=x.fingerprint
            WHERE x.file_id=s.smaller AND x.fingerprint<s.seed AND NOT EXISTS (
              SELECT 1 FROM postings z WHERE z.fingerprint=x.fingerprint LIMIT 1 OFFSET ?2
            )
            ORDER BY x.fingerprint DESC LIMIT 1
        ) IS NULL
    """, parameters)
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
    admission, params = visibility.sql(alias='d') if visibility else ('1', ())
    by_digest = conn.execute(f"""
        SELECT d.source_path, d.input_sha256_bytes, length(h.units)/32
        FROM documents d JOIN document_hygiene h ON h.document_id=d.id
        WHERE d.workspace_id=? AND d.origin='corpus' AND ({admission}) ORDER BY d.input_sha256_bytes, d.source_path
    """, (workspace_id, *params))
    return incomplete, _copy_matches(by_digest, pairs)


def _copy_matches(by_digest, pairs):
    previous_digest = representative = None
    for path, digest, units in by_digest:
        if digest == previous_digest:
            yield path, 'copy', {'path': representative, 'share': 1.0, 'shared_units': units, 'identical_file': True}
        else:
            previous_digest, representative = digest, path
    for row in pairs:
        left, right, shared = row[:3], row[3:6], row[6]
        if shared * 10 >= 9 * max(left[1], right[1]):
            if _older(left, right):
                a, b, signal = left, right, 'older_version'
            elif _older(right, left):
                a, b, signal = right, left, 'older_version'
            else:
                a, b = sorted((left, right), reverse=True)
                signal = 'copy'
            yield a[0], signal, {'path': b[0], 'share': shared / a[1], 'shared_units': shared}
            continue
        for a, b in ((left, right), (right, left)):
            if shared * 10 < 6 * a[1]:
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


def review_counts(conn, workspace_id, *, visibility=None):
    """Count distinct files once overall and once per signal, without reading passages or citations."""
    by_signal = defaultdict(set)
    flagged = set()
    for path, reasons in _content(conn, workspace_id, visibility):
        flagged.add(path)
        for reason in reasons:
            by_signal[reason].add(path)
    _, matches = copy_matches(conn, workspace_id, visibility=visibility)
    for path, signal, _ in matches:
        flagged.add(path)
        by_signal[signal].add(path)
    return len(flagged), {reason: len(paths) for reason, paths in by_signal.items()}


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
    text, = read_text_payloads(conn, (record_key if record_key is not None else text_key,))
    records = decode_record_units(text) if record_key is not None else None
    examples = []
    for here, there in positions:
        if records is None:
            start, end = struct.unpack_from('>II', spans, 8 * here)
            sample = text[start:min(end, start+160)]
        else:
            ordinal = struct.unpack_from('>II', spans, 8 * here)[0] if spans else here
            sample = records[ordinal][:160]
        examples.append({'unit': here+1, 'other_unit': there+1, 'text': sample})
    return examples


def _folders(path):
    while '/' in path:
        path = path.rpartition('/')[0]
        yield path


def group_selections(groups, survey, root, patterns):
    """Combine literal suggestions only when the current build listing proves the folder safe."""
    from daecore.ignore_policy import WorkspaceIgnore

    if not groups:
        return groups
    if not survey.complete:
        for group in groups:
            group.update(declaration=None, ignore_line=None, selected_count=None, selected_flagged_count=None)
        return groups
    # Rules affect discovery. A declaration can only be narrowed in its own selection.
    selected = set()
    folder_sizes = Counter()
    for i, group in enumerate(groups):
        path = group['path']
        seen = survey.files.get(path)
        owner = seen.source_name if seen is not None else None
        if owner != group['declaration']:
            group = groups[i] = _group(path, owner, group['files'], folder=False)
        cited = any(file.get('memory_cites') for file in group['files'])
        if seen is not None and not cited:
            selected.add((path, owner))
            folder_sizes.update((folder, owner) for folder in _folders(path))
        group['selected_count'] = group['selected_flagged_count'] = int(seen is not None)
        if not group['selected_count'] or cited:
            group['ignore_line'] = None

    candidates = {key for key, count in folder_sizes.items() if count >= 2}
    # The canonical path and the spelling used by the walk may differ. Look up
    # only candidate ancestors. For case variants ask the matcher, which knows
    # the comparison rules of nested repositories as well as the outer one.
    by_name = defaultdict(list)
    for path, owner in candidates | selected:
        by_name[path.casefold(), owner].append(path)
    unsafe = set()
    case_rules = {}
    for key, file in survey.files.items():
        owner = file.source_name
        if (key, owner) in selected:
            continue
        for spelling in {key, file.workspace_path(key, survey.anchors)}:
            for prefix in (spelling, *_folders(spelling)):
                for target in by_name.get((prefix.casefold(), owner), ()):
                    if target == prefix:
                        unsafe.add((target, owner))
                    elif owner is None:
                        if target not in case_rules:
                            line = literal_ignore_line(target, folder=(target, owner) in candidates)
                            case_rules[target] = WorkspaceIgnore(root, (*patterns, line))
                        if case_rules[target].is_ignored(spelling):
                            unsafe.add((target, owner))

    safe = candidates - unsafe
    # Prefer the deepest qualifying folder. Its ancestors cannot supply another
    # disjoint folder rule; their remaining flagged files keep their literals.
    ancestors = {(parent, owner) for folder, owner in safe for parent in _folders(folder)}
    folders = safe - ancestors
    combined = defaultdict(list)
    result = []
    for group in groups:
        path, owner = group['path'], group['declaration']
        folder = next((p for p in _folders(path) if (p, owner) in folders), None)
        if folder and (path, owner) in selected:
            combined[folder, owner].extend(group['files'])
        else:
            if (path, owner) in unsafe:
                group['ignore_line'] = None
            result.append(group)
    for (folder, owner), files in combined.items():
        group = _group(folder, owner, files, folder=True)
        group['selected_count'] = group['selected_flagged_count'] = len(files)
        result.append(group)
    return sorted(result, key=lambda g: (g['path'], g['declaration'] or ''))


def workspace_review(conn, workspace_id, *, cap=UNIT_FILE_CAP, visibility=None):
    """Return each flagged file once, with its strongest example of each reason."""
    flagged = dict(_content(conn, workspace_id, visibility))
    incomplete, matches = copy_matches(conn, workspace_id, cap=cap, visibility=visibility)

    def owner(path):
        lane = conn.execute('SELECT source_name FROM ledger_files WHERE workspace_id=? AND source_path=?',
                            (workspace_id, path)).fetchone()
        return lane[0] if lane else None

    return _groups(flagged, incomplete, matches, owner, cap)


def preview_review(files):
    """Compare an approved roster's measurements in RAM. Only the postings and file facts survive a read."""
    import sqlite3
    from contextlib import closing

    owners, flagged = {}, {}
    with closing(sqlite3.connect(':memory:')) as conn:
        conn.executescript("""
            PRAGMA temp_store=MEMORY;
            CREATE TABLE members(file_id INTEGER PRIMARY KEY, path TEXT, whole BLOB, mtime INTEGER, n INTEGER);
            CREATE TABLE document_unit_postings(file_id INTEGER, fingerprint BLOB, occurrences INTEGER,
                                               PRIMARY KEY(file_id,fingerprint)) WITHOUT ROWID;
            CREATE INDEX unit_files ON document_unit_postings(fingerprint,file_id,occurrences);
        """)
        for i, (path, owner, digest, mtime, evidence) in enumerate(files):
            if owner is not None:
                owners[path] = owner
            units = evidence.units if evidence else ()
            if evidence and (signals := content_signals(evidence.features)):
                flagged[path] = signals
            conn.execute('INSERT INTO members VALUES (?,?,?,?,?)', (i, path, digest, mtime, len(units)))
            conn.executemany('INSERT INTO document_unit_postings VALUES (?,?,?)',
                             ((i, unit, n) for unit, n in Counter(units).items()))
        # The serving query uses parameter 1 for its workspace. This database holds only one.
        incomplete, pairs = _comparisons(conn, """
            WITH postings AS NOT MATERIALIZED (SELECT * FROM document_unit_postings),
                 dated AS NOT MATERIALIZED (SELECT * FROM members)
        """, (None, UNIT_FILE_CAP))
        by_digest = conn.execute('SELECT path,whole,n FROM members ORDER BY whole,path')
        return _groups(flagged, incomplete, _copy_matches(by_digest, pairs), owners.get, UNIT_FILE_CAP)


def _groups(flagged, incomplete, matches, owner, cap):
    for path, signal, facts in matches:
        reasons = flagged.setdefault(path, {})
        old = reasons.get(signal)
        if old and old.get('identical_file'):
            continue
        if old is None or (-facts['share'], facts['path']) < (-old['share'], old['path']):
            reasons[signal] = facts
    rendered = [_group(path, owner(path), [{'path': path, 'signals': reasons}], folder=False)
                for path, reasons in sorted(flagged.items())]
    return {'flagged_count': len(flagged), 'unit_file_cap': cap,
            'not_fully_compared': list(incomplete), 'groups': rendered}


def _group(path, declaration, files, *, folder):
    from daecore.ignore_policy import pattern_problem

    line = None if declaration else literal_ignore_line(path, folder=folder)
    # A POSIX filename may contain a newline. An ignore rule must fit on one line.
    if line and pattern_problem(line):
        line = None
    return {'path': path, 'files': files, 'folder': folder, 'declaration': declaration,
            'ignore_line': line,
            'flagged_count': len(files), 'signal_counts': dict(Counter(k for f in files for k in f['signals']))}
