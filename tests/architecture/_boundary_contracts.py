"""Reviewed exceptions to the repository's package-boundary rules."""
from __future__ import annotations

import json
from pathlib import Path

POLICY_PATH = Path(__file__).with_name('approved_boundaries.json')


def approved_boundaries(section: str) -> dict:
    return json.loads(POLICY_PATH.read_text(encoding='utf-8'))[section]
