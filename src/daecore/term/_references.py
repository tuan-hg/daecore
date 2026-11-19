"""Reference refusals as the command line shows them, including one-shot HTTP inspection."""
from __future__ import annotations

from daecore.evidence_identity import (
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    EvidenceKindMismatch,
    UnknownEvidenceReference,
)

# What one ID names, and the choices the command accepts.
_NAMES = {
    EvidenceKind.MEMORY: ('a saved memory', 'saved memories'),
    EvidenceKind.IMPORTED: ('agent memory from Claude Code or Codex', 'agent memories'),
    EvidenceKind.CORPUS: ('a passage from a workspace file', 'workspace passages'),
    EvidenceKind.DOCUMENT: ('a workspace file or one of its headings', 'workspace files and headings'),
    EvidenceKind.EVENT: ('a memory history entry', 'memory history entries'),
    EvidenceKind.CORRECTION: ('a correction', 'corrections'),
    EvidenceKind.EDGE: ('a link between records', 'links between records'),
}

_COMMANDS = {
    'permanent erasure': 'daecore forget',
    'memory correct': 'daecore memory correct',
    'correction reversion': 'daecore memory revert',
    'evidence inspection': 'daecore search --inspect',
}


def reference_reason(error: EvidenceIdentityError, *, revert_hint=None) -> str:
    """Explain the refusal, including the correction found by a revert lookup when available."""
    if revert_hint is not None:
        ref = revert_hint.memory_id
        if revert_hint.readopted_id:
            return (f'{ref} is a saved memory ID. The latest change made {revert_hint.readopted_id} current again. '
                    'Use `daecore memory correct` to change or retire it.')
        if revert_hint.correction_id:
            return (f'{ref} is a saved memory ID. Correction {revert_hint.correction_id} {revert_hint.effect}. '
                    f'To undo it, run `daecore memory revert {revert_hint.correction_id}`.')
        return (f'{ref} is a saved memory ID. No correction in force was found for it. '
                f'To see its history, run `daecore search --inspect {ref}`.')
    if isinstance(error, EvidenceKindMismatch):
        ref = error.reference
        detail = f'{ref} is {_NAMES[ref.kind][0]}.'
        if ref.kind is EvidenceKind.IMPORTED:
            detail += ' Change it in the agent app it came from.'
        elif ref.kind in (EvidenceKind.CORPUS, EvidenceKind.DOCUMENT):
            detail += ' Change it in the source file.'
        command = _COMMANDS.get(error.operation)
        subject = f'`{command}`' if command else 'This command'
        choices = [f'{_NAMES[kind][1]} ({kind.prefix} IDs)' for kind in EvidenceKind if kind in error.accepted]
        return f'{detail} {subject} takes {" or ".join(choices)}.'
    if isinstance(error, AmbiguousEvidenceReference):
        ids = ', '.join(error.matches[:5])
        more = ' Other IDs also match.' if len(error.matches) > 5 else ''
        return f'{error.reference} matches several IDs. Use one of these in full: {ids}.{more}'
    if isinstance(error, UnknownEvidenceReference):
        ref = error.reference
        if error.reason == 'store_unavailable':
            return f'The memory store is unavailable. Daecore could not look up {ref}.'
        if error.reason == 'index_unavailable':
            return f'Workspace search is unavailable. Daecore could not look up {ref}.'
        if error.reason == 'selection_required':
            return f'Daecore needs the visible workspace files to look up {ref}.'
        if error.reason == 'uninspectable':
            return f'{ref} is {_NAMES[ref.kind][0]}. This ID cannot be inspected.'
        return f'No match for {ref} among {_NAMES[ref.kind][1]}. Check the ID.'
    return str(error)
