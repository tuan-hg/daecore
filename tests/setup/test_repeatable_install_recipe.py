"""First-use instructions and examples follow the public command and file contracts."""
import re
import shlex
import tomllib
from pathlib import Path

import pytest

from daecore.cli.parser.builder import build_parser
from daecore.config import AUTHORITY_SCHEMA_VERSION, parse_authority_document
from daecore.setup.cli import parse_args as parse_setup_args

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.ci


@pytest.mark.parametrize(('relative', 'install'), [
    ('README.md', 'pipx install --python 3.14 --fetch-python=missing daecore'),
    ('docs/quickstart.md', 'pipx install --python 3.14 --fetch-python=missing daecore'),
    ('README.md', 'uv tool install --python 3.14 daecore'),
    ('docs/quickstart.md', 'uv tool install --python 3.14 daecore'),
])
def test_first_use_recipe_is_package_then_setup(relative, install):
    text = (ROOT / relative).read_text(encoding='utf-8')
    assert f'{install}\ndaecore setup\n' in text
    assert 'daecore update --accelerator' not in text
    assert 'daecore setup --accelerator' not in text
    assert 'pipx upgrade --install' not in text


def test_quickstart_retains_unattended_setup_and_update_guidance():
    text = (ROOT / 'docs/quickstart.md').read_text(encoding='utf-8')
    assert 'daecore setup --host detected --yes' in text
    assert 'daecore update' in text


def test_quickstart_python_range_matches_both_packages():
    text = (ROOT / 'docs/quickstart.md').read_text(encoding='utf-8')
    for name in ('pyproject.toml', 'core/pyproject.toml'):
        metadata = tomllib.loads((ROOT / name).read_text(encoding='utf-8'))
        assert f"`{metadata['project']['requires-python']}`" in text


@pytest.mark.parametrize('relative', ['docs/quickstart.md', 'docs/privacy-and-security.md'])
def test_guides_state_processing_and_sharing_boundaries(relative):
    text = ' '.join((ROOT / relative).read_text(encoding='utf-8').split())
    assert ('Retrieval and model inference run on your machine. Connected agents receive the evidence '
            'Daecore returns and handle it under their own settings and provider policies.') in text
    assert ('Saved and imported memories are shared across your installation; '
            'workspaces scope documents, not memory.') in text


@pytest.mark.parametrize('relative', [
    'README.md',
    'docs/quickstart.md', 'docs/usage.md', 'docs/reference/approvals.md',
    'docs/integrations/README.md', 'docs/integrations/claude-code.md',
    'docs/integrations/codex.md', 'docs/integrations/copilot.md', 'docs/integrations/cursor.md',
    'docs/integrations/opencode.md', 'docs/integrations/antigravity.md',
    'docs/integrations/devin.md', 'docs/integrations/hermes.md',
    'docs/troubleshooting.md', 'docs/erasure.md',
])
def test_documented_command_examples_parse_without_running_them(relative):
    text = (ROOT / relative).read_text(encoding='utf-8')
    examples = [line for block in re.findall(r'```(?:bash|text)\n(.*?)\n```', text, re.DOTALL)
                for line in block.splitlines() if line.startswith('daecore ')]
    assert examples, relative
    parser = build_parser()
    for example in examples:
        argv = shlex.split(example)[1:]
        if '>' in argv:
            argv = argv[:argv.index('>')]
        if argv[0] == 'setup':
            parse_setup_args(argv[1:])
        else:
            parser.parse_args(argv)


def test_settings_examples_are_accepted_without_ignored_keys():
    text = (ROOT / 'docs/configuring.md').read_text(encoding='utf-8')
    blocks = re.findall(r'```toml\n(.*?)\n```', text, re.DOTALL)
    assert blocks
    # The page tells readers to keep the existing format stamp, not copy a number.
    payload = f'schema_version = {AUTHORITY_SCHEMA_VERSION}\n' + '\n'.join(blocks)
    document = parse_authority_document(payload.encode('utf-8'), source=None)
    assert document.unknown_keys == ()
    assert document.stanzas['ws-example'].cascade is False
    assert {source.name for source in document.stanzas['ws-example'].sources} == {
        'site_notes', 'build_records', 'handbook',
    }
