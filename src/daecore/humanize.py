"""Human-facing formatting helpers."""
from __future__ import annotations

import math
from typing import Any


def format_duration_ms_with_seconds(raw: Any, *, placeholder: str = '?') -> str:
    """Render milliseconds with a seconds equivalent for non-technical readers."""
    if raw is None:
        return placeholder
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return placeholder
    if not math.isfinite(value) or value < 0:
        return placeholder
    return f'{value:.0f} ms ({value / 1000.0:.2f}s)'
