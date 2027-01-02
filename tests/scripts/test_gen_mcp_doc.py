from __future__ import annotations

import copy
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

ROOT = Path(__file__).resolve().parents[2]


def _load_generator():
    spec = importlib.util.spec_from_file_location('gen_mcp_doc', ROOT / 'scripts/gen_mcp_doc.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_preserves_the_registered_inventory_descriptions_and_complete_schemas():
    generator = _load_generator()
    assert generator.main(['--check']) == 0
    content = generator.render()
    entries = re.findall(
        r'^## `([^`]+)`\n\n(.*?)\n\n(?:\*\*Example\.\*\* .*?\n\n)?'
        r'<details>\n<summary>Input schema \(Click to expand\)</summary>\n\n```json\n(.*?)\n```\n\n</details>',
        content, re.MULTILINE | re.DOTALL,
    )
    tools = generator.registered_tools()
    assert [entry[0] for entry in entries] == sorted(PUBLIC_MCP_TOOL_NAMES)
    listed = next(line for line in content.splitlines() if line.startswith('**Tools:**'))
    assert re.findall(r'\[`([^`]+)`\]\(#\1\)', listed) == sorted(PUBLIC_MCP_TOOL_NAMES)
    assert {name: (description, json.loads(schema)) for name, description, schema in entries} == {
        tool.name: (tool.description, tool.input_schema) for tool in tools
    }
    assert 'outputSchema' not in content


def test_reference_gives_every_refusal_code_its_next_step():
    from daecore.server.refusals import failure_codes, next_step

    section = _load_generator().render().split('## Refusal codes')[1]
    rows = [row.strip('| ').split(' | ') for row in section.splitlines() if row.startswith('| `')]
    listed = {code.strip('`'): (action, by, {'yes': True, 'no': False}[retry])
              for codes, action, by, retry in rows for code in codes.split(', ')}
    steps = {code: next_step(code) for code in failure_codes()}
    assert listed == {code: (step.action, step.by, step.retryable) for code, step in steps.items()}
    unsure = section.split('always carry `unconfirmed`')[0].splitlines()[-1]
    assert set(re.findall(r'`([a-z_]+)`', unsure)) == {code for code, step in steps.items() if step.unconfirmed}


# What Markdown would act on outside a code span, beyond the dash lists the
# descriptions use: emphasis, HTML, links, escapes, tables, headings, quotes,
# numbered lists and fences. A bracket alone stays literal.
_MARKUP = re.compile(r'[*<\\|]|\]\(|(?<!\w)_(?=\S)|^(?:#|>|\d+[.)] |```)', re.MULTILINE)


def _markup(text: str) -> list[str]:
    return _MARKUP.findall(re.sub(r'`[^`\n]+`', '', text))


def test_every_description_reads_the_same_as_markdown():
    """The reference renders each description as Markdown, which would silently change text that uses its syntax."""
    for tool in _load_generator().registered_tools():
        assert _markup(tool.description) == [], tool.name


def test_the_markup_check_finds_what_markdown_would_change():
    found = [_markup(text) for text in (
        'a *b*', 'a <b>', 'see [b](c)', 'a\\b', 'a | b', '_b_', '# b', '> b', '1. b', '```',
        'a `*b*` c', 'id_prefix and doc_)', '- a list item', 'include ["lineage"]')]
    assert [bool(match) for match in found] == [True] * 10 + [False] * 4


@pytest.mark.parametrize('field', ['description', 'schema'])
def test_registered_description_or_schema_changes_the_reference(field):
    generator = _load_generator()
    tools = generator.registered_tools()
    original = generator.render(tools)
    changed = copy.deepcopy(tools)
    if field == 'description':
        changed[0].description += '\n```text\nA changed tool contract.\n```'
    else:
        changed[0].input_schema['properties']['example'] = {
            'anyOf': [
                {'type': 'null'},
                {'type': 'array', 'minItems': 2,
                 'items': {'type': 'integer', 'minimum': 3, 'maximum': 9}},
            ],
            'default': None,
        }
    assert generator.render(changed) != original


def test_check_refuses_a_stale_page_without_writing_then_refreshes_it(tmp_path, monkeypatch, capsys):
    generator = _load_generator()
    page = tmp_path / 'mcp-tools.md'
    page.write_bytes(b'stale\n')
    monkeypatch.setattr(generator, 'PAGE', page)
    assert generator.main(['--check']) == 1
    assert 'is stale' in capsys.readouterr().err
    assert page.read_bytes() == b'stale\n'
    assert generator.main([]) == 0
    assert page.read_bytes() == generator.render().encode('utf-8')
    assert b'\r' not in page.read_bytes()
    assert generator.main(['--check']) == 0


def test_generation_in_a_fresh_process_never_opens_state_models_or_network(tmp_path):
    # Audit before importing the application; a warmed import would hide startup side effects.
    program = r'''
import os
import runpy
import socket
import sys
from pathlib import Path

# Windows asyncio uses a loopback socket pair to wake its event loop. Prepare
# that stdlib plumbing before the audit so every later network attempt fails.
wakeups = [socket.socketpair()]
socket.socketpair = lambda *args, **kwargs: wakeups.pop()
blocked = [Path(os.environ[name]).resolve() for name in
           ('DAECORE_HOME', 'DAECORE_MODELS_HOME', 'LOCALAPPDATA', 'XDG_STATE_HOME')]
denied = []

def refuse(reason):
    denied.append(reason)
    raise AssertionError(reason)

def audit(event, args):
    if event in {'socket.connect', 'socket.bind', 'subprocess.Popen', 'sqlite3.connect'}:
        refuse('Offline reference attempted ' + event)
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = Path(os.fsdecode(args[0])).resolve()
        if any(path.is_relative_to(root) for root in blocked):
            refuse('State or model access: ' + str(path))
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            refuse('File write: ' + str(path))

sys.addaudithook(audit)
sys.argv = ['gen_mcp_doc.py', '--check']
try:
    runpy.run_path('scripts/gen_mcp_doc.py', run_name='__main__')
except SystemExit as exc:
    assert exc.code == 0, exc.code
assert not denied, denied
assert not any(name in sys.modules for name in ('torch', 'onnxruntime', 'sentence_transformers'))
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(ROOT / 'src'))
    for name in ('DAECORE_HOME', 'DAECORE_MODELS_HOME', 'LOCALAPPDATA', 'XDG_STATE_HOME'):
        env[name] = str(tmp_path / name.lower())
    result = subprocess.run(
        [sys.executable, '-B', '-c', program], cwd=ROOT, env=env,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_result_export_is_explicit_and_matches_the_registered_tools(tmp_path):
    from daecore.server.application import create_application
    from daecore.server.result_catalog import result_catalog

    generator = _load_generator()
    with pytest.raises(SystemExit) as error:
        generator.main(['--results'])
    assert error.value.code == 2
    target = tmp_path / 'results.json'
    assert generator.main(['--results', '--output', str(target)]) == 0
    assert generator.main(['--results', '--output', str(target), '--check']) == 0
    exported = json.loads(target.read_text(encoding='utf-8'))
    assert 'tool_contract_version' not in exported
    app = create_application()
    assert exported == result_catalog({tool.name: tool.fn for tool in app._tool_manager.list_tools()},
                                      include_schemas=True)
    target.write_text('{}', encoding='utf-8')
    assert generator.main(['--results', '--output', str(target), '--check']) == 1
    assert target.read_text(encoding='utf-8') == '{}'
