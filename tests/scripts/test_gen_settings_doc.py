from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_generator():
    spec = importlib.util.spec_from_file_location('gen_settings_doc', ROOT / 'scripts' / 'gen_settings_doc.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_settings_page_matches_the_catalogue() -> None:
    generator = _load_generator()
    assert generator.main(['--check']) == 0
    rendered = generator.render()
    assert '`[daemon]` `keep_running`' in rendered
    lines = rendered.splitlines()
    assert '| `[search]` `results` | string or integer | `"auto"`, or 3 to 20 | `"auto"` |' in rendered
    assert '| `[setup.codex]` `approval_mode` | string | `"approve"` or `"auto"` | `"approve"` |' in rendered
    for table, key in (('query_log', 'enabled'), ('search', 'results'), ('daemon', 'keep_running')):
        row = next(line for line in lines if f'`[{table}]` `{key}`' in line)
        assert '| next service start (`daecore restart`) |' in row
    for table, key in (('updates', 'check'), ('resources', 'gpu_reserve_mb')):
        row = next(line for line in lines if f'`[{table}]` `{key}`' in line)
        assert '| service: next start (`daecore restart`); commands run without it: when they start |' in row
    assert 'in MiB beyond memory other programs are measured to use' in rendered
    assert 'trusted_principals' not in rendered
    assert '`[setup.daemon]`' not in rendered


def test_check_refuses_stale_content_without_writing_then_generation_repairs_only_the_block(tmp_path, capsys) -> None:
    generator = _load_generator()
    generator.PAGE = tmp_path / 'configuring.md'
    before = f'Keep this introduction.\n{generator.BEGIN}\nstale\n{generator.END}\nKeep this ending.\n'
    generator.PAGE.write_bytes(before.encode())

    assert generator.main(['--check']) == 1
    assert 'out of sync' in capsys.readouterr().err
    assert generator.PAGE.read_bytes() == before.encode()
    assert generator.main([]) == 0
    expected = before.replace('\nstale\n', '\n' + generator.render() + '\n')
    assert generator.PAGE.read_bytes() == expected.encode()
    assert generator.main(['--check']) == 0


@pytest.mark.parametrize('shape', ['missing', 'duplicate', 'reversed'])
def test_invalid_markers_refuse_a_rewrite(tmp_path, shape) -> None:
    generator = _load_generator()
    generator.PAGE = tmp_path / 'configuring.md'
    pages = {
        'missing': 'ordinary page',
        'duplicate': generator.BEGIN + generator.BEGIN + generator.END,
        'reversed': generator.END + generator.BEGIN,
    }
    original = pages[shape].encode()
    generator.PAGE.write_bytes(original)
    assert generator.main([]) == 1
    assert generator.PAGE.read_bytes() == original
