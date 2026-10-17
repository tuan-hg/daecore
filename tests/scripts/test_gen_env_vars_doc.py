from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from daecore import envconf

ROOT = Path(__file__).resolve().parents[2]


pytestmark = pytest.mark.ci

def _load_generator():
    spec = importlib.util.spec_from_file_location('gen_env_vars_doc', ROOT / 'scripts' / 'gen_env_vars_doc.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_environment_reference_matches_the_registry():
    generator = _load_generator()
    assert generator.main(['--check']) == 0
    rendered = generator.render()
    everyday, troubleshooting = rendered.split('## Everyday\n')[1].split('## Troubleshooting\n')
    assert {line.split('`')[1] for line in everyday.splitlines() if line.startswith('| `')} == {
        'DAECORE_HOME', 'DAECORE_MODELS_HOME',
    }
    for name in ('DAECORE_RAM_RESERVE_MB', 'DAECORE_SEARCH_CACHE_MB', 'DAECORE_RERANK_MODE',
                 'DAECORE_PROFILE_RECALL', 'DAECORE_ORT_INTRA_OP_THREADS', 'DAECORE_EMBED_BATCH_SIZE',
                 'DAECORE_QUERY_LOG_PATH', 'DAECORE_REINDEX_LOG_PATH'):
        assert f'`{name}`' in troubleshooting
    for name, entry in envconf.REGISTRY.items():
        if entry.category in (envconf.EnvCategory.INTERNAL, envconf.EnvCategory.TEST):
            assert f'`{name}`' not in rendered
    assert 'Override reindex_events.jsonl path' in rendered
    assert 'before the daemon exits' in rendered
    assert 'including an empty value' in rendered


def test_an_entry_category_controls_its_section(monkeypatch):
    generator = _load_generator()
    name = 'DAECORE_REFERENCE_EXAMPLE'
    for category in envconf.EnvCategory:
        entry = envconf.EnvVar(name, bool, False, 'Example.', envconf.OwnerCategory.PATHS, category)
        monkeypatch.setattr(envconf, 'REGISTRY', {name: entry})
        rendered = generator.render()
        if category in (envconf.EnvCategory.INTERNAL, envconf.EnvCategory.TEST):
            assert name not in rendered
        else:
            section = rendered.split(f'## {category.value}\n')[1].split('## ')[0]
            assert f'| `{name}` | bool | `false` | Example. |' in section


def test_check_refuses_stale_content_then_generation_writes_utf8_lf(tmp_path, capsys):
    generator = _load_generator()
    generator.ROOT = tmp_path
    page = tmp_path / 'docs' / 'reference' / 'environment.md'
    page.parent.mkdir(parents=True)
    page.write_bytes(b'stale\n')
    assert generator.main(['--check']) == 1
    assert 'OUT OF SYNC' in capsys.readouterr().err
    assert page.read_bytes() == b'stale\n'
    assert generator.main([]) == 0
    assert page.read_bytes() == generator.render().encode('utf-8')
    assert b'\r' not in page.read_bytes()
    assert generator.main(['--check']) == 0
