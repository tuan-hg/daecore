"""What a model session says about itself: the description its process sends, and the service's reading of it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_FIELDS = {'providers', 'provider_options', 'inputs', 'outputs'}


@dataclass(frozen=True, slots=True)
class _NodeArg:
    name: str
    shape: list[int | str | None]
    type: str


def _plain_shape(shape: Any) -> list[int | str | None]:
    values = list(shape) if isinstance(shape, list | tuple) else []
    return [value if value is None or isinstance(value, int | str) else str(value) for value in values]


def _nodes(values) -> list[dict[str, Any]]:
    return [{'name': str(node.name), 'shape': _plain_shape(node.shape), 'type': str(node.type)} for node in values]


def describe(session: Any, scorer: str | None) -> dict[str, Any]:
    """The description of a native session, in plain values that travel between processes."""
    description = {
        'providers': [str(value) for value in session.get_providers()],
        'provider_options': session.get_provider_options(),
        'inputs': _nodes(session.get_inputs()),
        'outputs': _nodes(session.get_outputs()),
    }
    return description if scorer is None else description | {'scorer': scorer}


def _provider_of(scorer: str) -> str:
    from daecore.inference import cuda_scorer, vulkan_scorer

    return {cuda_scorer.SCORER: 'CUDAExecutionProvider', vulkan_scorer.SCORER: 'WebGpuExecutionProvider'}[scorer]


@dataclass(frozen=True)
class SessionInterface:
    """A description the service has read and found whole."""

    providers: tuple[str, ...]
    provider_options: dict[str, dict[str, str]]
    inputs: tuple[_NodeArg, ...]
    outputs: tuple[_NodeArg, ...]
    scorer: str | None

    @classmethod
    def read(cls, description: Any) -> SessionInterface:
        if not isinstance(description, dict) or set(description) - {'scorer'} != _FIELDS:
            raise ValueError('unexpected fields')
        interface = cls(
            providers=tuple(str(value) for value in description['providers']),
            provider_options={name: dict(value) for name, value in description['provider_options'].items()},
            inputs=tuple(_NodeArg(**value) for value in description['inputs']),
            outputs=tuple(_NodeArg(**value) for value in description['outputs']),
            scorer=description.get('scorer'),
        )
        if 'scorer' in description and interface.providers[:1] != (_provider_of(description['scorer']),):
            raise ValueError('unexpected scoring implementation')
        return interface

    def used_like(self, other: SessionInterface) -> bool:
        """Whether a role that was built for ``other`` can use this session too."""
        return (self.inputs, self.outputs, self.scorer) == (other.inputs, other.outputs, other.scorer)
