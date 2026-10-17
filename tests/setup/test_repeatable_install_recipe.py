"""Public first use has one package installation and one setup command."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.ci


@pytest.mark.parametrize('relative', ['README.md', 'docs/quickstart.md', 'docs/setup.md'])
def test_first_use_recipe_is_package_then_setup(relative):
    text = (ROOT / relative).read_text(encoding='utf-8')
    assert 'pip install daecore\ndaecore setup\n' in text
    assert 'daecore setup --host detected --yes' in text
    assert 'daecore update --accelerator' not in text
    assert 'daecore setup --accelerator' not in text
    assert 'pipx upgrade --install' not in text
    assert 'daecore update' in text
