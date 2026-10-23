"""Installation capabilities resolved by the caller before building an agent surface."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AgentFeatures:
    """One immutable choice shared by tools, discovery and managed guidance.

    This value does not read installation state. The serving or setup lifetime
    resolves it once; constructing a contract never provisions an installation.
    """

    classifier_installed: bool

    def __post_init__(self) -> None:
        if type(self.classifier_installed) is not bool:
            raise TypeError('classifier_installed must be a boolean')


INSTALLED_FEATURES = AgentFeatures(classifier_installed=True)

_CURRENT: ContextVar[AgentFeatures | None] = ContextVar('agent_features', default=None)


def current_features() -> AgentFeatures | None:
    """The frozen contract bound by the current application request, if any."""
    return _CURRENT.get()


@contextmanager
def bind_features(features: AgentFeatures | None):
    token = _CURRENT.set(features)
    try:
        yield
    finally:
        _CURRENT.reset(token)
