"""Public presentation vocabulary. It never changes retrieval or selection."""
# Focus is caller-declared PRESENTATION intent. It selects headings and cue
# emphasis only: it never changes the query, candidates, scores, order,
# delivered identities, or evidence excerpts. Omitted focus becomes `general`.
FOCUS_PROFILES: dict[str, dict[str, str]] = {
    'general': {
        'heading': 'Relevant evidence',
        'question': 'What relevant evidence was returned?',
    },
    'decision': {
        'heading': 'Choices and rationale',
        'question': (
            'What choice was made, why, against what alternatives, and with '
            'what current implications?'
        ),
    },
    'constraint': {
        'heading': 'Applicable requirements',
        'question': 'What applies, to what scope, with what exceptions and provenance?',
    },
    'mechanism': {
        'heading': 'Mechanism and behavior',
        'question': 'How does it work, interact, and fail under relevant conditions?',
    },
    'procedure': {
        'heading': 'Procedure and steps',
        'question': (
            'What prerequisites, ordered actions, checks, rollback, or gaps '
            'are present?'
        ),
    },
    'trap': {
        'heading': 'Failures and mitigations',
        'question': (
            'What triggered the failure, what symptoms appeared, what caused '
            'it, and what corrected or mitigated it?'
        ),
    },
}
DEFAULT_FOCUS = 'general'
FOCUS_VALUES: tuple[str, ...] = tuple(FOCUS_PROFILES)
