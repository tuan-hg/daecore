"""The standalone relay is exactly what its source modules generate, and the generator refuses what it cannot flatten."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

_BOOTSTRAP = '"""Error mode."""\nimport os\n\n\ndef suppress_windows_error_dialogs() -> None:\n    return None\n'
_PATH_RULE = 'def relay_artifact_path() -> Path:\n    return Path(__file__).resolve().parent.parent / "relay.py"\n'
_SOURCES = {
    'environment': 'def child_environment():\n    return {}\n',
    'custody': 'def read_identity_bytes(path):\n    return path.read_bytes()\n',
    'diagnostics': 'def note(message):\n    return message\n\n\ndef exception_reason(exc):\n    return str(exc)\n',
    'protocol': 'ROUTE = "/mcp"\n',
    'uninstall_record': 'def read_uninstall():\n    return None\n',
    'refusals': 'def explain_refusal():\n    return None\n',
    'home_location': '',
    'runtime_selection': 'def venv_base_python(runtime_root):\n    return None\n',
    'pinned_http': 'class HttpAttempt: pass\n',
    'windows_images': 'WINDOWS_SERVICE = "Daecore"\n',
    'processes': 'def pid_is_alive(pid):\n    return False\n',
    'identity': 'from daecore.relay_support import protocol\n\n\ndef url():\n    return protocol.ROUTE\n',
    'startup_files': 'from daecore.relay_support import home_location\n',
    'spawn_process': 'def process_status():\n    return None\n',
    'spawn_records': 'def record_spawn():\n    return None\n',
    'spawn_tracking': 'def start_tracking():\n    return None\n',
    'spawn_broker': f'from pathlib import Path\n\n{_PATH_RULE}\n',
    'start_barriers': 'def barred():\n    return False\n',
    'spawn_launch': 'def launch():\n    return True\n',
    'startup': (
        'from daecore.relay_support import identity\n\n\ndef start():\n    return identity.url()\n'
    ),
    'broker_entry': (
        'from daecore.relay_support import startup\n\n\ndef main():\n    return startup.start()\n\n\n'
        'if __name__ == "__main__":\n    main()\n'
    ),
}


def _tree(tmp_path: Path, bundle, **overrides: str) -> Path:
    """A minimal source tree: the error-mode bootstrap and the source modules, any of them replaced.

    The real definitions the seed launcher embeds are appended, so the seed generates from this tree.
    """
    package = tmp_path / 'src' / 'daecore'
    (package / 'relay_support').mkdir(parents=True)
    (package / '_error_mode.py').write_bytes(_BOOTSTRAP.encode())
    (package / 'file_probe.py').write_bytes(
        (Path(__file__).resolve().parents[2] / 'src/daecore/file_probe.py').read_bytes())
    (package / 'runtime_use.py').write_bytes(
        (Path(__file__).resolve().parents[2] / 'src/daecore/runtime_use.py').read_bytes())
    for name, body in {**_SOURCES, **overrides}.items():
        text = f'"""{name.title()}."""\nfrom __future__ import annotations\n\n{body}'
        (package / 'relay_support' / f'{name}.py').write_bytes(text.encode())
    for source, names in (*((source, names) for source, names, _prefix in bundle.RUNTIME_CONTROL_SOURCES),
                          *bundle.HOME_RENAME_SOURCES):
        path = tmp_path / source
        with path.open('a', encoding='utf-8', newline='\n') as stream:
            stream.write('\n\n' + bundle._entry_definitions(bundle.ROOT, source, names) + '\n')
    return tmp_path


def test_the_committed_relay_is_what_its_sources_generate(relay_bundle):
    assert not relay_bundle.stale(), 'regenerate the relay: python scripts/relay_bundle.py'


def test_the_sources_flatten_into_one_module_that_runs_without_daecore(relay_bundle, tmp_path):
    text = relay_bundle.generate(_tree(tmp_path, relay_bundle)).decode('utf-8')
    tree = ast.parse(text)
    imported = [node for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)]
    assert all('daecore' not in ast.dump(node) for node in imported)
    namespace = {'__name__': 'relay_under_test', '__file__': str(tmp_path / 'mcp_relay.py')}
    exec(compile(text, 'mcp_relay.py', 'exec'), namespace)
    assert namespace['main']() == '/mcp'
    assert namespace['relay_artifact_path']() == (tmp_path / 'mcp_relay.py').resolve()


@pytest.mark.parametrize(('module', 'body', 'refusal'), [
    ('identity', 'from daecore.relay_support import protocol\n\nROUTE = 1\n', 'already bound'),
    ('identity', _SOURCES['identity'] + '\n\ndef f():\n    global ROUTE\n    ROUTE = 2\n', 'already bound'),
    ('identity', _SOURCES['identity'] + '\nVALUES = [(ROUTE := item) for item in (1, 2)]\n', 'already bound'),
    ('identity', _SOURCES['identity'] + '\nf = lambda x=(ROUTE := "changed"): x\n', 'already bound'),
    ('identity', _SOURCES['identity'] + '\n\nclass C((ROUTE := int)):\n    pass\n', 'already bound'),
    ('identity', _SOURCES['identity'] + '\nVALUES = [protocol.ROUTE for ROUTE in (1, 2)]\n', 'would capture'),
    ('protocol', 'ROUTE = "/mcp"\n\n\ndef len(value):\n    return 99\n', 'shadows a builtin'),
    ('protocol', 'ROUTE = "/mcp"\nif "__main__" == __name__:\n    pass\n', '__name__ differs'),
    ('protocol', 'from math import pow\n\nROUTE = "/mcp"\n', 'shadows a builtin'),
    ('protocol', 'from math import __name__\n\nROUTE = "/mcp"\n', 'shadows a builtin'),
    ('broker_entry', _SOURCES['broker_entry'].replace('    main()\n', '    len = 99\n    main()\n'), 'shadows a builtin'),
    ('broker_entry', _SOURCES['broker_entry'].replace('    main()\n', '    main()\nelse:\n    IMPORTED_AS = __name__\n'),
     '__name__ differs'),
    ('broker_entry', _SOURCES['broker_entry'].replace('    main()\n', '    f = lambda x=(ROUTE := 1): x\n    main()\n'),
     'already bound'),
    ('identity', 'from daecore.relay_support import startup\n', 'not an earlier source'),
    ('protocol', 'from os import *\n', 'wildcard import'),
    ('protocol', 'import json as codec\n', 'aliased or dotted import'),
    ('protocol', 'import yaml\n', 'not in the standard library'),
    ('protocol', 'def f():\n    from daecore import paths\n', 'not in the standard library'),
    ('identity', 'from daecore.relay_support import protocol\n\n\ndef f():\n    return protocol\n',
     'used other than as'),
    ('identity', 'from daecore.relay_support import protocol\n\n\ndef f():\n    protocol.ROUTE = 1\n',
     'assigned or deleted'),
    ('identity', 'from daecore.relay_support import protocol\n\n\ndef f():\n    return protocol.MISSING\n',
     'defines no top-level'),
    ('identity', _SOURCES['identity'] + '\n\ndef f(ROUTE):\n    return protocol.ROUTE\n', 'would capture'),
    ('protocol', 'if __name__ == "__main__":\n    pass\n', '__main__ block'),
    ('spawn_broker', _SOURCES['spawn_broker'].replace('.parent.parent / "relay.py"', ''), 'relay_artifact_path must'),
])
def test_the_generator_refuses_what_it_cannot_flatten(relay_bundle, tmp_path, module, body, refusal):
    with pytest.raises(relay_bundle.BundleError, match=refusal):
        relay_bundle.generate(_tree(tmp_path, relay_bundle, **{module: body}))


def test_seed_environment_copy_is_checked_with_the_relay(relay_bundle, tmp_path):
    root = _tree(tmp_path, relay_bundle)
    seed = root / relay_bundle.ENTRY_ARTIFACT
    seed.write_bytes((relay_bundle.ROOT / relay_bundle.ENTRY_ARTIFACT).read_bytes())
    seed.write_bytes(relay_bundle.generate_entry(root))
    (root / relay_bundle.ARTIFACT).write_bytes(relay_bundle.generate(root))
    assert not relay_bundle.stale(root)
    seed.write_bytes(seed.read_bytes().replace(b'return {}', b'return {"stale": "value"}', 1))
    assert relay_bundle.stale(root)
    with pytest.raises(relay_bundle.BundleError, match='_daecore_entry'):
        relay_bundle.require_fresh(root)
