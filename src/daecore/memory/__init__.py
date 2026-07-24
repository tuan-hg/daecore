"""Three-layer adaptive memory lifecycle for Daecore.

Deliberately does NOT import ``daecore.eval`` — eval's golden-set harness
imports memory's submodules back, so an eager re-export here creates a
cross-package import cycle (latent partially-initialized ImportError) and
charges eval's import cost to every consumer of the core package. Eval-harness
entry points live at ``daecore.eval.memory``; import them from there.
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
from daecore.memory.store import MemoryStore, MemoryStoreLockTimeout, MemoryStoreWriteError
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
    'MemoryStore',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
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
