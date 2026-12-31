"""A package's ``__init__`` holds only its purpose sentence.

Modules are grouped by mechanism and import direction, so a package's own
module says what the package groups and nothing more: no imports, names or
re-exports, which would make importing any of its modules pay for them. A
package built as one deep module keeps its interface in ``__init__`` instead
and is not listed. A package joins the list when its layout is settled.
"""
from __future__ import annotations

import ast

import pytest

from tests.architecture import _census

PURPOSE_ONLY = (
    'agent_use',
    'assurance',
    'assurance_runtime',
    'backup',
    'backup/checkpoint',
    'chunking',
    'cli/commands/retrieval',
    'cli/commands/status',
    'cli/commands/update',
    'daemon',
    'daemon/assurance_provider',
    'daemon/maintenance',
    'daemon/relocation',
    'daemon_process',
    'document_extraction/readers',
    'documents',
    'documents/native',
    'doctor',
    'eligibility',
    'inference',
    'inference/model',
    'inference/roles',
    'inference/sessions',
    'memory',
    'memory/canonical',
    'memory/records',
    'observability',
    'reader_sandbox',
    'relay_support',
    'retrieval/assurance_provider',
    'sentinel',
    'server',
    'server/health_report',
    'server/http',
    'server/reads',
    'server/tools',
    'server/watch',
    'setup/merge',
    'storage',
    'storage/index',
    'storage/index/generations',
    'transfer',
    'workspace',
)


def _problem(text: str) -> str | None:
    """Why an ``__init__`` source is more than one purpose sentence, or None."""
    body = ast.parse(text).body
    if len(body) != 1 or not isinstance(body[0], ast.Expr) or not isinstance(body[0].value, ast.Constant) \
            or not isinstance(body[0].value.value, str):
        return 'holds more than its purpose sentence'
    purpose = body[0].value.value.strip()
    if not purpose or '\n\n' in purpose:
        return 'needs one purpose sentence as its whole docstring'
    return None


def test_listed_package_inits_hold_only_their_purpose():
    problems = []
    for package in PURPOSE_ONLY:
        path = _census.SRC / package / '__init__.py'
        problem = _problem(path.read_text(encoding='utf-8'))
        if problem:
            problems.append(f'{path.relative_to(_census.REPO).as_posix()} {problem}')
    assert problems == [], '\n'.join(problems)


@pytest.mark.parametrize(
    'text',
    [
        '"""Memory records."""\nfrom daecore.memory.records.schema import MemoryRecord\n',
        '"""Memory records."""\n__all__ = []\n',
        'from __future__ import annotations\n',
        '',
        '""""""\n',
        '"""Memory records.\n\nThe record types and their validation."""\n',
    ],
)
def test_more_than_a_purpose_sentence_is_refused(text):
    assert _problem(text)
