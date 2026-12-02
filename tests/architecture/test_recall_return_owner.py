"""Reads derive recall facts in one place and never consult retired record fields."""
import ast
import re

from tests.architecture import _census

_FIELDS = re.compile(r'\b(?:tier_mode|dormant_at|auto_long_until|dormancy_basis_event_(?:id|type|at)|'
                     r'lifecycle_policy_id|lifecycle_credit|include_dormant|restored_attention|lifecycle_details)\b')
_TABLES = re.compile(r'\b(?:query_result_links|query_occurrences)\b', re.I)
_HISTORY = re.compile(r'\.(?:delivery_page|query_occurrence(?:_count_for_record)?|delivered_query)\s*\('
                      r"""|(?:\[|\.get\()\s*['"]counted['"]""")
# Schema inventory, integrity checks, and actual delivery storage are the other raw-table owners.
_TABLE_OWNERS = {
    'memory/canonical/store_schema.py': {'', 'query_result_links_ddl', 'validate_encrypted_structure'},
    'memory/canonical/_returns.py': {'remove_links', 'record', '_distinct_returns', 'delivery_page',
                                     'query_occurrence_count_for_record', 'query_occurrence'},
    'memory/assurance_provider.py': {'inspect_memory_connection'},
    'memory/assurance.py': {'assurance_declarations'},
    'assurance/census.py': {''},
}
_HISTORY_OWNERS = {
    'cli/commands/retrieval/inspection.py': {'render_inspection_markdown'},
    'memory/canonical/_returns.py': {'delivery_page', 'query_occurrence'},
    'memory/store.py': {'delivered_query'},
    'memory/canonical/_record_reads.py': {'delivery_page', 'query_occurrence_count_for_record', 'query_occurrence'},
    'memory/_memory_inspection.py': {'_delivered_queries_payload'},
}


def _offenders(files, root):
    for path in files:
        name = path.relative_to(root).as_posix()
        source = path.read_text(encoding='utf-8')
        if not any(pattern.search(source) for pattern in (_FIELDS, _TABLES, _HISTORY)):
            continue
        scopes = [node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.FunctionDef)]
        for number, line in enumerate(source.splitlines(), 1):
            scope = next((node.name for node in reversed(scopes) if node.lineno <= number <= node.end_lineno), '')
            raw = (_TABLES.search(line) and name != 'memory/canonical/recall_returns.py'
                   and scope not in _TABLE_OWNERS.get(name, ()))
            history = _HISTORY.search(line) and scope not in _HISTORY_OWNERS.get(name, ())
            if _FIELDS.search(line) or raw or history:
                yield f'{name}:{number}'


def test_only_the_canonical_reader_derives_recall_facts():
    assert list(_offenders(_census.source_python_files(), _census.SRC)) == []


def test_guard_detects_a_second_derivation_and_a_retired_field(tmp_path):
    stray = tmp_path / 'summary.py'
    stray.write_text("db.execute('SELECT COUNT(*) FROM query_result_links WHERE memory_id=?')\n"
                     "deadline = record.metadata.get('dormant_at')\n"
                     "distinct = sum(link['counted'] for link in deliveries)\n", encoding='utf-8')
    assert list(_offenders([stray], tmp_path)) == ['summary.py:1', 'summary.py:2', 'summary.py:3']
