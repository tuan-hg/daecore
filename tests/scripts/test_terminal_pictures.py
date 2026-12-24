"""The terminal pictures match the commands' screens, and each page shows its own with the same alt text."""
import html
import io
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest

from daecore import time_utils
from tools import render_terminal_assets
from tools.terminal_screens import NOW, STILLS

ROOT = Path(__file__).resolve().parents[2]


def test_committed_pictures_match_the_commands_screens():
    assert render_terminal_assets.main(['--check']) == 0


def test_a_clock_kept_while_drawing_reads_the_real_time_afterwards():
    """A module first imported while a picture is drawn keeps the clock it imported. Fixed for good, that clock
    would date what later tests in this process save, and an import refuses memory from a clock ahead of its own."""
    kept = []

    def show() -> None:
        kept.append(time_utils.utc_now)
        assert kept[0]() == NOW

    replace(STILLS[0], show=show, blocks=()).text(80, io.StringIO())
    assert abs((kept[0]() - datetime.now(UTC)).total_seconds()) < 60


@pytest.mark.parametrize('still', STILLS, ids=lambda still: still.key)
def test_each_page_shows_its_picture_in_every_form_with_the_alt_text(still):
    page = (ROOT / still.page).read_text(encoding='utf-8')
    for form in ('dark', 'light', 'mobile-dark', 'mobile-light'):
        assert f'assets/terminal/{still.key}-{form}.svg"' in page
    assert f'alt="{html.escape(still.alt)}"' in page
