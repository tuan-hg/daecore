"""Retained Salience implementation — not a shipped product surface.

The engine can build a situation vector, infer relevant durable
memory via hybrid retrieval plus the coordinate-bias scorer, gates it
pre-attentively
(pedigree floor + relevance + dedup + context-pressure + token budget +
corroboration), and surfaces it pedigree-tagged. When nothing fires it may emit
a generic, frequency-capped adoption NUDGE. Inference is the sole firing model —
there are no explicit operator rules. The firing hot path never invokes the
mini-model.

No production CLI, MCP, HTTP, hook, scheduler, startup, configuration, or
environment path imports or activates this package. It remains packaged only
for direct tests and governed evaluation ahead of a future redesign.
"""
from __future__ import annotations

from daecore.salience.candidate import SalienceCandidate
from daecore.salience.compose import ComposedReminder, render, render_nudge
from daecore.salience.engine import SalienceEngine, SalienceResult
from daecore.salience.gate import GateConfig, GateDrop, GateResult, apply_gate
from daecore.salience.infer import (
    DaemonRetrievalBackend,
    RetrievalBackend,
    infer_candidates,
)
from daecore.salience.situation import SituationVector, build_situation
from daecore.salience.stats import (
    SessionState,
    SessionStateRegistry,
)

__all__ = [
    'ComposedReminder',
    'DaemonRetrievalBackend',
    'GateConfig',
    'GateDrop',
    'GateResult',
    'RetrievalBackend',
    'SalienceCandidate',
    'SalienceEngine',
    'SalienceResult',
    'SessionState',
    'SessionStateRegistry',
    'SituationVector',
    'apply_gate',
    'build_situation',
    'infer_candidates',
    'render',
    'render_nudge',
]
