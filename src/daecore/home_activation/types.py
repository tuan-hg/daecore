"""Activation settings, frozen predecessor bytes and the approved plan."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ENV_VAR = 'DAECORE_HOME'


MODELS_ENV_VAR = 'DAECORE_MODELS_HOME'


BLOCK_BEGIN = '# >>> daecore home >>>'


BLOCK_END = '# <<< daecore home <<<'


PROFILES = ('.bashrc', '.zshrc')


class ActivationError(RuntimeError):
    """The persistent home authority could not be read or written."""


@dataclass(frozen=True)
class ActivationPreimage:
    """Exact shell-profile bytes captured before relocation approval."""

    path: Path
    existed: bool
    sha256: str | None
    body: bytes = field(repr=False)


@dataclass(frozen=True)
class ModelHomeActivation:
    """An explicit model directory that moves with its containing home."""

    predecessor: str | None
    predecessor_kind: int | None
    process_predecessor: str | None
    intended: str


@dataclass(frozen=True)
class ActivationPlan:
    """What relocation intends to do to the persistent home authority."""

    supported: bool
    writable: bool
    predecessor: str | None
    intended: str
    targets: tuple[str, ...]
    detail: str
    preimages: tuple[ActivationPreimage, ...] = field(default=(), repr=False)
    predecessor_kind: int | None = None
    model_home: ModelHomeActivation | None = None

    @property
    def blocked(self) -> bool:
        return not (self.supported and self.writable)
