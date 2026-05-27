"""Daecore setup — format-specific merge engines.

Each engine implements the `MergeEngine` protocol (see `types.py`)
so the CLI can iterate over heterogeneous targets uniformly. The
engines are intentionally side-effect-free at plan time — `apply`
is the only step that touches disk.

Merge engines implement the sentinel ownership contract used by setup.
"""
from __future__ import annotations

from daecore.sentinel.marker import VersionMarker, parse_marker, render_marker

from .json_patch import JsonPatchEngine
from .markdown_section import MarkdownSectionEngine
from .mdc import MdcEngine
from .toml_block import TomlBlockEngine
from .types import (
    DetectionResult,
    MergeAction,
    MergeEngine,
    MergePlan,
    SetupError,
)
from .whole_file_sentinel import SUFFIX_COMMENT_PREFIX, WholeFileSentinelEngine

__all__ = [
    'DetectionResult',
    'JsonPatchEngine',
    'MarkdownSectionEngine',
    'MdcEngine',
    'MergeAction',
    'MergeEngine',
    'MergePlan',
    'SetupError',
    'SUFFIX_COMMENT_PREFIX',
    'TomlBlockEngine',
    'VersionMarker',
    'WholeFileSentinelEngine',
    'parse_marker',
    'render_marker',
]
