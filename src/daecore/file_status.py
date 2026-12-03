"""File-status policy shared by the workspace report and the diagnostic checks."""
from datetime import timedelta

FIXABLE_REFUSAL_REASONS = {
    'unsupported': 'Convert the file to a supported format.',
    'malformed': 'Repair the file or export a fresh copy.',
    'file_limit': 'Split the file into smaller files.',
    'not_local': 'Download the file to this device.',
    'decoder_crash': 'Export a fresh copy of the document.',
}
FILE_WARNING_AGE = timedelta(hours=24)

# Stored causes and reasons are codes. People read these phrases, written in Simplified Technical English style.
_CODE_TEXT = {
    'time_limit': 'read stopped at the time limit',
    'memory_limit': 'read stopped at the memory limit',
    'input_changed': 'file changed during the read',
    'input_unreadable': 'cannot open the file',
    'decoder_crash': 'document reader stopped unexpectedly',
    'decoder_reply': 'document reader gave an incorrect result',
    'decoder_start': 'document reader did not start',
    'decoder_failure': 'document reader did not complete the read',
    'embedding_input': 'embedding stopped with an input error',
    'unsupported': 'format not supported',
    'malformed': 'file is damaged',
    'file_limit': 'file is larger than the size limit',
    'not_local': 'file is not on this device',
    'empty': 'file has no text',
    'unreadable_tokens': 'almost entirely unreadable tokens',
}


# Damaged parts a document reader kept, by reason: the words for one and for more, and what happened to them.
_RECOVERED_TEXT = {
    'wrong width': ('row', 'rows', 'kept with the wrong number of columns'),
    'duplicate key': ('repeated key', 'repeated keys', 'kept'),
    'nesting limit': ('block', 'blocks', 'past the nesting limit kept as text'),
}


def recovered_text(counts: dict[str, int]) -> str:
    """What a reader kept from the damaged parts of one file, as one phrase."""
    parts = []
    for reason, count in counts.items():
        if reason in _RECOVERED_TEXT:
            one, more, outcome = _RECOVERED_TEXT[reason]
            parts.append(f'{count} {one if count == 1 else more} {outcome}')
        else:
            parts.append(f'{reason} ({count})')
    return '; '.join(parts)


def describe(code: str) -> str:
    """A stored cause or reason code as a phrase; text that is not a known code passes through."""
    if code in _CODE_TEXT:
        return _CODE_TEXT[code]
    kind, separator, detail = code.partition(':')
    if separator and kind == 'unknown':
        return f'unexpected error ({detail})' if detail else 'unexpected error'
    return code.replace('_', ' ') if code.isidentifier() else code


def warning_parameters(now, *, paused_suffixes=()):
    return {'overdue_before': (now - FILE_WARNING_AGE).isoformat(), 'fixable_reasons': tuple(FIXABLE_REFUSAL_REASONS),
            'paused_suffixes': paused_suffixes}
