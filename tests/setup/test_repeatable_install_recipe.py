"""Public bootstrap guidance stays safe for first and repeated installs."""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REPEATABLE_SEED = "pipx upgrade --install daecore"
REPEATABLE_WORKSPACE = "daecore install --host detected --yes"
STALE_FIRST_INSTALL_ONLY = "pipx install daecore"


@pytest.mark.parametrize(
    "relative",
    (
        "README.md",
        "docs/quickstart.md",
        "docs/setup.md",
    ),
)
def test_public_install_guides_use_repeatable_pipx_seed_recipe(relative: str) -> None:
    text = (ROOT / relative).read_text(encoding="utf-8")

    assert REPEATABLE_SEED in text
    assert STALE_FIRST_INSTALL_ONLY not in text
    assert "daecore update" in text
    assert REPEATABLE_WORKSPACE in text
