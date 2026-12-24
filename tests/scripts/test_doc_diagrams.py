"""The documentation's diagrams match their generator, and each page shows its own with the same alt text."""
import html
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

# `tools/` is not a package, so import the generator by its file.
_spec = importlib.util.spec_from_file_location('render_doc_diagrams', ROOT / 'tools/render_doc_diagrams.py')
render_doc_diagrams = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render_doc_diagrams)


def test_committed_diagrams_match_their_generator():
    assert render_doc_diagrams.main(['--check']) == 0


@pytest.mark.parametrize('diagram', render_doc_diagrams.diagrams(), ids=lambda diagram: diagram.key)
def test_each_page_shows_its_diagram_in_both_themes_with_the_generators_alt_text(diagram):
    page = (ROOT / diagram.page).read_text(encoding='utf-8')
    assert f'assets/diagrams/{diagram.key}-dark.svg"' in page
    assert f'assets/diagrams/{diagram.key}-light.svg"' in page
    assert f'alt="{html.escape(diagram.alt)}"' in page


@pytest.mark.parametrize('diagram', render_doc_diagrams.diagrams(), ids=lambda diagram: diagram.key)
def test_no_label_mixes_code_with_plain_text(diagram):
    # The renderer sets a whole line as code, so a backtick inside a line would show on the page.
    assert '`' not in diagram.svg('light')
