"""Salience — the efferent (proactive-output) engine.

At host events Salience builds a situation vector, infers relevant durable
memory via the existing hybrid + OCI retrieval, gates it pre-attentively
(pedigree floor + relevance + novelty/cooldown + context-pressure + token
budget + corroboration), and surfaces it pedigree-tagged. The firing hot path
never invokes the mini-model.

Public surface grows as the pipeline lands; this exports the stage-1/explicit
primitives. Engine + gate + compose arrive in later sub-batches.
"""
from __future__ import annotations

from daecore.salience.candidate import SalienceCandidate
from daecore.salience.compose import ComposedReminder, compose, render
from daecore.salience.engine import SalienceEngine, SalienceResult
from daecore.salience.gate import GateConfig, GateDrop, GateResult, apply_gate
from daecore.salience.infer import (
    DaemonRetrievalBackend,
    RetrievalBackend,
    infer_candidates,
)
from daecore.salience.matcher import match
from daecore.salience.rules import (
    SalienceRule,
    SalienceRuleRegistry,
    TriggerCondition,
)
from daecore.salience.situation import SituationVector, build_situation
from daecore.salience.stats import (
    RuleFireStats,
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
    'RuleFireStats',
    'SalienceCandidate',
    'SalienceEngine',
    'SalienceResult',
    'SalienceRule',
    'SalienceRuleRegistry',
    'SessionState',
    'SessionStateRegistry',
    'SituationVector',
    'TriggerCondition',
    'apply_gate',
    'build_situation',
    'compose',
    'infer_candidates',
    'match',
    'render',
]
