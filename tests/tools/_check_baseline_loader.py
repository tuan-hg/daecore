from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_MODULE_NAME = "_check_baseline_under_test"
_SPEC = importlib.util.spec_from_file_location(
    _MODULE_NAME,
    ROOT / "tools" / "test" / "check_baseline.py",
)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("coverage baseline tool could not be loaded")
check_baseline = importlib.util.module_from_spec(_SPEC)
# Slotted dataclasses resolve their defining module while the file executes.
sys.modules[_MODULE_NAME] = check_baseline
_SPEC.loader.exec_module(check_baseline)

__all__ = ["check_baseline"]
