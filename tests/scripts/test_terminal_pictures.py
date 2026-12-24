"""The terminal pictures match the commands' screens, and each page shows its own with the same alt text."""
import html
from pathlib import Path

import pytest

from tools import render_terminal_assets
from tools.terminal_screens import STILLS

ROOT = Path(__file__).resolve().parents[2]


def test_committed_pictures_match_the_commands_screens():
    assert render_terminal_assets.main(['--check']) == 0


@pytest.mark.parametrize('still', STILLS, ids=lambda still: still.key)
def test_each_page_shows_its_picture_in_every_form_with_the_alt_text(still):
    page = (ROOT / still.page).read_text(encoding='utf-8')
    for form in ('dark', 'light', 'mobile-dark', 'mobile-light'):
        assert f'assets/terminal/{still.key}-{form}.svg"' in page
    assert f'alt="{html.escape(still.alt)}"' in page
