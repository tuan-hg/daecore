"""Three-layer adaptive memory lifecycle for Daecore.

Store classes deliberately live at ``daecore.memory.store``. Keeping them
out of this package facade lets lightweight modules such as
``daecore.memory.forget`` load without importing SQLCipher, sqlite-vec, or
NumPy.

This package also does not import ``daecore.eval``: doing so creates a
cross-package cycle that can expose partially initialized modules. Evaluation
entry points live under ``daecore.eval`` and in the repository's ``eval/``
tooling.
"""
from __future__ import annotations

from daecore.memory.budget import memory_budget_report, memory_compaction_plan
from daecore.memory.coordinates import Attention, Origin
from daecore.memory.decay import apply_decay, current_strength
from daecore.memory.graph import memory_graph_report
from daecore.memory.schema import (
    MemoryEdge,
    MemoryEdgeType,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryTier,
)
from daecore.memory.search import MemorySearchHit, search_memory
from daecore.memory.synthesis import synthesize_coactivations
from daecore.memory.training import build_training_dataset, build_training_examples

__all__ = [
    'Attention',
    'MemoryEvent',
    'MemoryEdge',
    'MemoryEdgeType',
    'MemoryEventType',
    'MemoryRecord',
    'MemorySearchHit',
    'MemoryTier',
    'Origin',
    'apply_decay',
    'build_training_dataset',
    'build_training_examples',
    'current_strength',
    'memory_budget_report',
    'memory_compaction_plan',
    'memory_graph_report',
    'search_memory',
    'synthesize_coactivations',
]
