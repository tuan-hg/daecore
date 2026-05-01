"""Three-layer adaptive memory lifecycle for Daecore."""
from __future__ import annotations

from daecore.memory.budget import memory_budget_report, memory_compaction_plan
from daecore.memory.decay import apply_decay, current_strength
from daecore.memory.evaluation import (
    build_memory_eval_baseline,
    build_memory_golden_cases,
    evaluate_memory_cases,
    load_memory_golden_set,
    write_memory_golden_set,
)
from daecore.memory.graph import memory_graph_report
from daecore.memory.resolver import (
    MemoryResolution,
    ResolutionAction,
    apply_agent_resolution,
    build_conflict_packets,
    resolve_conflicts,
)
from daecore.memory.schema import (
    MemoryEdge,
    MemoryEdgeType,
    MemoryEvent,
    MemoryEventType,
    MemoryRecord,
    MemoryState,
    MemoryTier,
)
from daecore.memory.search import MemorySearchHit, search_memory
from daecore.memory.store import MemoryStore, MemoryStoreLockTimeout, MemoryStoreWriteError
from daecore.memory.synthesis import synthesize_coactivations
from daecore.memory.training import build_training_dataset, build_training_examples

__all__ = [
    'MemoryEvent',
    'MemoryEdge',
    'MemoryEdgeType',
    'MemoryEventType',
    'MemoryRecord',
    'MemoryResolution',
    'MemorySearchHit',
    'MemoryState',
    'MemoryStore',
    'MemoryStoreLockTimeout',
    'MemoryStoreWriteError',
    'MemoryTier',
    'ResolutionAction',
    'apply_decay',
    'apply_agent_resolution',
    'build_conflict_packets',
    'build_memory_eval_baseline',
    'build_memory_golden_cases',
    'build_training_dataset',
    'build_training_examples',
    'current_strength',
    'evaluate_memory_cases',
    'load_memory_golden_set',
    'memory_budget_report',
    'memory_compaction_plan',
    'memory_graph_report',
    'resolve_conflicts',
    'search_memory',
    'synthesize_coactivations',
    'write_memory_golden_set',
]
