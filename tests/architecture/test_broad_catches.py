"""Broad catches that predate the blind-except rule may only decrease.

Ruff's BLE rule fails every ``except Exception`` / ``except BaseException``
without a suppression, and a suppression states its reason:
``# noqa: BLE001 - <reason>`` (an em dash or ``--`` also separates it). The
catches that existed when the rule was switched on carry
``# noqa: BLE001 untriaged`` instead. This guard reads every comment in src,
tests, and scripts:

- a BLE001 suppression sits on an ``except`` clause and states a reason or is
  marked untriaged. A blanket ``# noqa`` on an ``except`` clause, a file-wide
  ``# ruff: noqa``, and ruff configuration that ignores BLE would each hide a
  new catch, so each fails.
- every untriaged catch is recorded on its own in
  ``_baselines/untriaged_broad_catches.json``, by file, enclosing function, and
  clause (``Reader.close: except Exception as exc``). A new untriaged catch
  fails even in a file where another was triaged, and a catch that was triaged
  (fixed, or given its reason) must leave the baseline in the same change.

Regenerate with

    python -m tests.architecture.test_broad_catches --write [--rename MAP]

which refuses to grow the baseline; MAP carries moved files
(``tests/architecture/_renames.py``). A catch whose function is renamed counts
as touched: give it its reason.
"""
from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
import tomllib
from collections import Counter
from functools import cache
from pathlib import Path

import pytest

from tests.architecture import _census, _renames

BASELINE_PATH = Path(__file__).parent / '_baselines' / 'untriaged_broad_catches.json'
_ROOTS = ('src', 'tests', 'scripts')
_LINT_ROOTS = (*_ROOTS, 'core', 'sdk')
_USAGE = 'usage: python -m tests.architecture.test_broad_catches --write [--rename MAP]'

_SUPPRESSION = re.compile(
    r'#\s*noqa(?::\s*(?P<codes>[A-Z]+[0-9]*(?:[\s,]+[A-Z]+[0-9]+)*))?(?P<rest>.*)$',
)
_FILE_WIDE = re.compile(
    r'#\s*(?:ruff|flake8)\s*:\s*noqa(?::\s*(?P<codes>[A-Z]+[0-9]*(?:[\s,]+[A-Z]+[0-9]+)*))?',
    re.IGNORECASE,
)
_REASON = re.compile(r'\s*(?:--|-|—)\s*\S')
_UNTRIAGED = 'untriaged'

Catches = dict[str, dict[str, int]]
"""``{file: {"qualified.name: except clause": count}}``."""


class _Clauses(ast.NodeVisitor):
    """Every ``except`` clause: its lines, enclosing name, and spelling."""

    def __init__(self) -> None:
        self.clauses: list[tuple[range, str]] = []
        self._scope: list[str] = []

    def _visit_scope(self, node) -> None:
        self._scope.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._scope.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _visit_scope

    def _record(self, node: ast.Try | ast.TryStar, keyword: str) -> None:
        for handler in node.handlers:
            last = handler.type.end_lineno if handler.type is not None else handler.lineno
            spelled = keyword
            if handler.type is not None:
                spelled += f' {ast.unparse(handler.type)}'
            if handler.name:
                spelled += f' as {handler.name}'
            where = '.'.join(self._scope) or '<module>'
            self.clauses.append((range(handler.lineno, last + 1), f'{where}: {spelled}'))
        self.generic_visit(node)

    def visit_Try(self, node: ast.Try) -> None:
        self._record(node, 'except')

    def visit_TryStar(self, node: ast.TryStar) -> None:
        self._record(node, 'except*')


def _file_census(relative: str, source: str) -> tuple[Counter, list[str]]:
    """``(untriaged catches, suppression problems)`` in one file."""
    finder = _Clauses()
    finder.visit(ast.parse(source))
    clause_at = {line: clause for lines, clause in finder.clauses for line in lines}
    untriaged: Counter = Counter()
    problems: list[str] = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        line = token.start[0]
        where = f'{relative}:{line}'
        file_wide = _FILE_WIDE.search(token.string)
        if file_wide is not None:
            if file_wide['codes'] is None or 'BLE' in file_wide['codes'].upper():
                problems.append(f'{where}: a file-wide noqa hides every broad catch in the file')
            continue
        match = _SUPPRESSION.search(token.string)
        if match is None:
            continue
        codes = match['codes']
        clause = clause_at.get(line)
        if codes is None:
            if clause is not None:
                problems.append(f'{where}: a blanket noqa on an except clause hides BLE001')
            continue
        if not any(code.startswith('BLE') for code in re.split(r'[\s,]+', codes)):
            continue
        if clause is None:
            problems.append(f'{where}: a BLE001 suppression outside an except clause')
        elif match['rest'].lstrip().startswith(_UNTRIAGED):
            untriaged[clause] += 1
        elif not _REASON.match(match['rest']):
            problems.append(f'{where}: a BLE001 suppression must state its reason')
    return untriaged, problems


@cache
def census() -> tuple[Catches, list[str]]:
    """``(untriaged catches per file, suppression problems)`` across src, tests, scripts."""
    catches: Catches = {}
    problems: list[str] = []
    for root in _ROOTS:
        for path in sorted((_census.REPO / root).rglob('*.py')):
            relative = path.relative_to(_census.REPO)
            if (_census._EXCLUDED_PARTS.intersection(relative.parts)
                    or relative.as_posix() in _census.GENERATED_SOURCES):
                continue
            untriaged, found = _file_census(
                relative.as_posix(), path.read_text(encoding='utf-8'),
            )
            problems += found
            if untriaged:
                catches[relative.as_posix()] = dict(sorted(untriaged.items()))
    return catches, problems


def _configuration_problems() -> list[str]:
    """Ruff settings that would switch BLE off for some files."""
    lint = tomllib.loads(
        (_census.REPO / 'pyproject.toml').read_text(encoding='utf-8'),
    )['tool']['ruff']['lint']
    problems = []
    selected = [*lint.get('select', ()), *lint.get('extend-select', ())]
    if not any(code in {'BLE', 'BLE001'} for code in selected):
        problems.append('pyproject.toml: ruff no longer selects BLE')
    for key in ('ignore', 'extend-ignore'):
        if any(code.startswith('BLE') for code in lint.get(key, ())):
            problems.append(f'pyproject.toml: ruff {key} names BLE')
    for key in ('per-file-ignores', 'extend-per-file-ignores'):
        for pattern, codes in lint.get(key, {}).items():
            if any(code.startswith('BLE') for code in codes):
                problems.append(f'pyproject.toml: ruff {key} {pattern!r} names BLE')
    for root in _LINT_ROOTS:
        for path in (_census.REPO / root).rglob('*.toml'):
            relative = path.relative_to(_census.REPO)
            if _census._EXCLUDED_PARTS.intersection(relative.parts):
                continue
            if path.name in {'ruff.toml', '.ruff.toml'} or (
                path.name == 'pyproject.toml'
                and '[tool.ruff' in path.read_text(encoding='utf-8')
            ):
                problems.append(f'{relative.as_posix()}: a nested ruff configuration')
    return problems


def _baseline() -> Catches:
    return json.loads(BASELINE_PATH.read_text(encoding='utf-8'))


def _entries(catches: Catches) -> list[tuple[str, str]]:
    return [
        (path, clause)
        for path, clauses in catches.items()
        for clause, count in clauses.items()
        for _ in range(count)
    ]


def _diff(current: Catches, baseline: Catches) -> list[str]:
    problems = []
    for path in sorted(set(current) | set(baseline)):
        now, recorded = current.get(path, {}), baseline.get(path, {})
        for clause in sorted(set(now) | set(recorded)):
            found, expected = now.get(clause, 0), recorded.get(clause, 0)
            if found > expected:
                problems.append(f'{path}: new untriaged catch {clause} ({found}, baseline {expected})')
            elif found < expected:
                problems.append(
                    f'{path}: {clause} was triaged ({found}, baseline {expected}); shrink the baseline'
                )
    return problems


def test_every_broad_catch_suppression_states_its_reason():
    _catches, problems = census()
    problems = [*problems, *_configuration_problems()]
    assert not problems, (
        'state the reason as `# noqa: BLE001 - <reason>`, or narrow the catch:\n'
        + '\n'.join(problems)
    )


def test_untriaged_broad_catches_only_decrease():
    catches, _problems = census()
    problems = _diff(catches, _baseline())
    assert not problems, (
        f'untriaged broad catches drifted from {BASELINE_PATH.name}:\n' + '\n'.join(problems)
    )


_READ = (
    'def read(path):\n'
    '    try:\n'
    '        return open(path).read()\n'
    '    except Exception:  # noqa: BLE001{comment}\n'
    '        return None\n'
)


@pytest.mark.parametrize(('comment', 'untriaged', 'problem'), [
    (' untriaged', {'read: except Exception': 1}, None),
    (' untriaged  # pragma: no cover', {'read: except Exception': 1}, None),
    (' - a missing file reads as absent', {}, None),
    (' — a missing file reads as absent', {}, None),
    ('', {}, 'must state its reason'),
    (' see below', {}, 'must state its reason'),
])
def test_suppressions_are_read_per_catch(comment, untriaged, problem):
    found, problems = _file_census('m.py', _READ.format(comment=comment))

    assert dict(found) == untriaged
    if problem is None:
        assert problems == []
    else:
        assert len(problems) == 1 and problem in problems[0]


@pytest.mark.parametrize(('source', 'problem'), [
    ('try:\n    pass\nexcept Exception:  # noqa\n    pass\n', 'blanket noqa'),
    ('# ruff: noqa: BLE001\n', 'file-wide noqa'),
    ('value = 1  # noqa: BLE001 untriaged\n', 'outside an except clause'),
])
def test_suppressions_that_hide_a_catch_fail(source, problem):
    _found, problems = _file_census('m.py', source)

    assert len(problems) == 1 and problem in problems[0]


def test_catches_are_told_apart_by_function_and_clause():
    source = (
        'class Reader:\n'
        '    def close(self):\n'
        '        try:\n            pass\n'
        '        except Exception as exc:  # noqa: BLE001 untriaged\n            pass\n'
        '        try:\n            pass\n'
        '        except (OSError,\n'
        '                Exception):  # noqa: BLE001 untriaged\n            pass\n'
        'try:\n    pass\n'
        'except* Exception:  # noqa: BLE001 untriaged\n    pass\n'
    )

    found, problems = _file_census('m.py', source)

    assert problems == []
    assert dict(found) == {
        'Reader.close: except Exception as exc': 1,
        'Reader.close: except (OSError, Exception)': 1,
        '<module>: except* Exception': 1,
    }


def test_a_split_file_shares_its_untriaged_catches(tmp_path, monkeypatch):
    this = sys.modules[__name__]
    clause = 'read: except Exception'
    baseline = tmp_path / 'baseline.json'
    baseline.write_text(json.dumps({'tests/test_io.py': {clause: 1}}), encoding='utf-8')
    renames = tmp_path / 'renames.json'
    renames.write_text(json.dumps({'files': {
        'tests/test_io.py': ['tests/io/test_read.py', 'tests/io/test_write.py'],
    }}), encoding='utf-8')
    monkeypatch.setattr(this, 'BASELINE_PATH', baseline)

    monkeypatch.setattr(this, 'census', lambda: (
        {'tests/io/test_read.py': {clause: 1}, 'tests/io/test_write.py': {clause: 1}}, [],
    ))
    assert write_baseline(_renames.load(renames)) == 1

    monkeypatch.setattr(this, 'census', lambda: ({'tests/io/test_write.py': {clause: 1}}, []))
    assert write_baseline(_renames.load(renames)) == 0
    assert json.loads(baseline.read_text(encoding='utf-8')) == {'tests/io/test_write.py': {clause: 1}}


def test_a_new_catch_fails_even_where_another_was_triaged():
    baseline = {'m.py': {'read: except Exception': 1}}
    current = {'m.py': {'write: except Exception': 1}}

    assert _diff(current, baseline) == [
        'm.py: read: except Exception was triaged (0, baseline 1); shrink the baseline',
        'm.py: new untriaged catch write: except Exception (1, baseline 0)',
    ]


def write_baseline(renames: _renames.RenameMap = _renames.EMPTY) -> int:
    current, problems = census()
    if problems:
        print('fix the suppressions first:\n' + '\n'.join(problems), file=sys.stderr)
        return 1
    if BASELINE_PATH.exists():
        growth = _renames.unaccounted(
            _entries(_baseline()), _entries(current),
            lambda entry: ((path, entry[1]) for path in renames.file(entry[0])),
        )
        if growth:
            print(
                'refusing to grow the baseline; new untriaged catches:\n'
                + '\n'.join(f'{path}: {clause}' for path, clause in growth),
                file=sys.stderr,
            )
            return 1
    BASELINE_PATH.write_text(json.dumps(current, indent=1) + '\n', encoding='utf-8')
    total = sum(sum(clauses.values()) for clauses in current.values())
    print(f'wrote {BASELINE_PATH} ({total} catches in {len(current)} files)')
    return 0


if __name__ == '__main__':
    raise SystemExit(write_baseline(_renames.writer_arguments(sys.argv[1:], _USAGE)))
