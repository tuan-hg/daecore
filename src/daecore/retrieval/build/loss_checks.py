"""Refuse a candidate that would lose served content without proof that it is gone."""
from __future__ import annotations

import json
import sys
from itertools import zip_longest

from daecore import term
from daecore.retrieval import sweep
from daecore.retrieval.build.settling import Look
from daecore.retrieval.build.workspaces import CandidateWorkspace
from daecore.storage.index import file_ledger


class EmptyRebuildError(RuntimeError):
    """A build would remove indexed content without permission."""


class LossNotProven(ValueError):
    """A candidate that started empty would drop content the generation before it serves, without proof that it is
    gone. ``DAECORE_ALLOW_EMPTY_REBUILD=1`` lets the build drop it."""


def unproven_losses(conn, serving, workspaces: tuple[CandidateWorkspace, ...], looks: dict[str, Look],
                     partial_policies, recorded, *, copied: bool) -> list[str]:
    """A copy must keep an undecided predecessor file intact. An empty start must also prove every omission."""
    if serving is None:
        return []
    lost = []
    for workspace in workspaces:
        look = looks.get(workspace.workspace_id)
        if look is None:
            continue
        workspace_id = workspace.workspace_id
        # A rule change can interrupt the very first settling sweep. The policy pass already applied its holds.
        survey = look.survey if look.survey is not None else partial_policies.get(workspace_id)
        if copied and (survey is None or survey.complete):
            continue
        previous = recorded(workspace_id)
        uncertain = {}
        if survey is not None and not survey.complete:
            for key in previous.rows:
                if why := survey.ownership(key, previous).undecided:
                    uncertain[key] = why
        if copied:
            for key, why in uncertain.items():
                if (file_ledger.read_file(conn, workspace_id, key) != previous.rows[key]
                        or not _same_passages(conn, serving, workspace_id, key)):
                    lost.append(f'{workspace_id}: {key} ({why})')
            continue
        held = {str(row[0]) for row in conn.execute(
            'SELECT DISTINCT source_path FROM chunks WHERE memory_id IS NULL AND workspace_id = ?', (workspace_id,))}
        # A file the build read and left out, such as one now empty, is proven to have no passages.
        served = previous.rows
        held.update(key for key, row in file_ledger.read_files(conn, workspace_id).items()
                    if row.verdict == 'left_out' or (key in served and served[key].passage_count is None))
        if look.survey is None:
            # No look under the rules the build applied was written, so nothing it does not hold is proven gone.
            for key in sorted(served.keys() - held | uncertain.keys()):
                why = uncertain.get(key, 'not seen under the rules the build applied')
                lost.append(f'{workspace_id}: {key} ({why})')
            continue
        # A private turn before the last look may already have written this key. That is no proof of a carry.
        held.difference_update(uncertain)
        found = sweep.unproven_losses(serving, workspace_id, workspace.root, look.survey, previous, held,
                                      anchors=json.loads(file_ledger.read_workspace(conn, workspace_id).declared_anchors))
        lost += [f'{workspace_id}: {key} ({why})' for key, why in sorted(found.items())]
    return lost


def _same_passages(conn, serving, workspace_id: str, key: str) -> bool:
    """Compare the file's indexed passages, including their immutable payload references, while it is held."""
    query = 'SELECT * FROM chunks WHERE workspace_id=? AND source_path=? AND memory_id IS NULL ORDER BY id'
    before = serving.execute(query, (workspace_id, key))
    after = conn.execute(query, (workspace_id, key))
    return not any(old != new for old, new in zip_longest(before, after))


def guard_declarations(conn, serving, workspace_id, survey, *, allow_loss):
    record = file_ledger.read_workspace(conn, workspace_id)
    anchors = json.loads(record.declared_anchors) if record else {}
    unmatched = {name for name, count in survey.declared_matches.items()
                 if not count and name not in survey.unlisted_declarations
                 and not survey.missing_file_anchor(name, anchors)}
    if unmatched:
        counts = dict(serving.execute(
            "SELECT source, count(*) FROM chunks WHERE workspace_id=? AND origin='declared' "
            "AND memory_id IS NULL GROUP BY source", (workspace_id,))) if serving is not None else {}
        # A warm build can publish the other files while carrying every passage of an emptied
        # declaration on held rows. The refusal still protects a build that would actually lose one.
        for name in unmatched & counts.keys():
            carried = conn.execute(
                """SELECT c.id FROM chunks c JOIN ledger_files f USING (workspace_id, source_path)
                   WHERE c.workspace_id=? AND c.source=? AND c.origin='declared' AND c.memory_id IS NULL
                   AND f.pending='held' ORDER BY c.id""", (workspace_id, name))
            previous = serving.execute("SELECT id FROM chunks WHERE workspace_id=? AND source=? AND origin='declared' "
                                       "AND memory_id IS NULL ORDER BY id", (workspace_id, name))
            if all(old == new for old, new in zip_longest(previous, carried)):
                del counts[name]  # Still report the unmatched declaration. None of its passages would be lost.
        by_owner = conn.execute('SELECT origin, source, count(*) FROM chunks WHERE workspace_id=? '
                                'AND memory_id IS NULL GROUP BY origin, source', (workspace_id,))
        total = sum(n for lane, name, n in by_owner if lane != 'declared' or name not in unmatched)
        collapsed = _guard_unmatched_sources(unmatched, counts, workspace_id=workspace_id,
                                                       allow_empty=allow_loss, other_chunk_count=total)
        return [f'No files matched declaration {name!r} in {workspace_id}' for name in collapsed]
    return []


def _guard_unmatched_sources(zero_names, prev_counts_by_source, *, workspace_id, allow_empty, other_chunk_count):
    """Warn on every unmatched declaration and refuse the loss of its published passages without authorization."""
    if not zero_names:
        return ()
    collapsed = sorted(
        (name, prev_counts_by_source.get(name, 0))
        for name in zero_names
        if prev_counts_by_source.get(name, 0) > 0
    )
    for name in sorted(zero_names):
        prev = prev_counts_by_source.get(name, 0)
        prev_note = (
            f' (previously contributed {term.count(prev, "indexed passage")})' if prev else ''
        )
        term.step(
            'warn',
            'Declared source matched no files',
            detail=(
                f'{name!r} in workspace {workspace_id!r}{prev_note}; '
                f'other sources still provide {term.count(other_chunk_count, "passage")}'
            ),
            stream=sys.stderr,
        )
    if not collapsed:
        return ()
    names = ", ".join(f"{n!r} ({term.count(c, 'passage')})" for n, c in collapsed)
    if allow_empty:
        term.step(
            'warn',
            'Source removal explicitly allowed',
            detail=(
                'DAECORE_ALLOW_EMPTY_REBUILD is set; dropping previously indexed '
                f'content for zero-matching source(s): {names}'
            ),
            stream=sys.stderr,
        )
        return tuple(name for name, _ in collapsed)
    raise EmptyRebuildError(
        f"declared source(s) in workspace {workspace_id!r} now match 0 files "
        f"but previously contributed indexed rows: {names}. Refusing to "
        f"silently drop that content — the discovery lane cannot re-admit "
        f"non-markdown suffixes, so the whole-index empty guard does not catch "
        f"this. Check the source path and files for a moved directory or a typo. "
        f"Set DAECORE_ALLOW_EMPTY_REBUILD=1 to force the drop."
    )


def emptied_workspaces(conn, serving, looks: dict[str, Look]):
    """Bind an empty workspace only when every file it formerly served has evidence of its own."""
    if serving is None:
        return
    for workspace_id, look in looks.items():
        if look.survey is None or conn.execute(
                'SELECT 1 FROM chunks WHERE workspace_id = ? AND memory_id IS NULL LIMIT 1', (workspace_id,)).fetchone():
            continue
        previous = serving.execute('SELECT DISTINCT source_path FROM chunks WHERE memory_id IS NULL '
                                   'AND workspace_id = ?', (workspace_id,))
        saw_file = False
        for (key,) in previous:
            saw_file = True
            if key not in look.survey.empty_declared and not conn.execute(
                    "SELECT 1 FROM ledger_files WHERE workspace_id = ? AND source_path = ? AND verdict = 'left_out'",
                    (workspace_id, key)).fetchone():
                break
        else:
            if saw_file:
                yield workspace_id
