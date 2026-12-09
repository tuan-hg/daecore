"""Reviewed plans ask for approval through one owner, so the steps around the question cannot drift apart.

``daecore.approval.ask`` writes the blank line after a review, starts the approval row, asks, and settles
that row with what was accepted or names a refusal. A command, or the gallery and README art that show the
commands' screens, that settled an approval row or started an approval stage itself would bring back the
copies that drifted before: one dropped the blank line under ``--yes``, and two ended a no as a failure. The
lifecycle flow, which defines those steps, is the only other place that names them.
"""
import ast

from tests.architecture import _census

_OWNERS = {'src/daecore/approval.py', 'src/daecore/term/lifecycle.py'}


def _offenders(files, root):
    for path in files:
        name = path.relative_to(root).as_posix()
        if name in _OWNERS:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            first = node.args[0] if node.args else None
            starts = (node.func.attr == 'stage' and isinstance(first, ast.Constant) and first.value == 'approval')
            if node.func.attr == 'approval_granted' or starts:
                yield f'{name}:{node.lineno}'


def test_only_the_approval_owner_asks():
    files = [*_census.source_python_files(), *sorted((_census.REPO / 'tools').glob('*.py'))]
    assert list(_offenders(files, _census.REPO)) == []


def test_guard_finds_an_approval_settled_or_started_outside_the_owner(tmp_path):
    stray = tmp_path / 'command.py'
    stray.write_text("flow.stage('approval', 'Approve')\n"
                     "flow.approval_granted(detail='you answered yes')\n"
                     "flow.stage('apply', 'Removing')\n", encoding='utf-8')
    assert list(_offenders([stray], tmp_path)) == ['command.py:1', 'command.py:2']
