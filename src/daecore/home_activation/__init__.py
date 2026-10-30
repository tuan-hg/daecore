"""Persistent user-level home activation, planned and proved with the move.

Moving the data is only half of a relocation. If the next shell still resolves
the old path, the installation is stranded: the data is at the destination and
every future process looks somewhere else. So activation is preflighted before
anything moves, bound into the same sealed plan as the move, and revalidated
immediately before the first write.

Two platforms, two real authorities:

Windows
    The per-user environment block under ``HKCU\\Environment``. It is written
    through the registry rather than ``setx`` because ``setx`` silently
    truncates values past 1024 characters and reports success either way.

POSIX
    ``~/.bashrc`` and ``~/.zshrc``, edited only inside a Daecore-owned block so
    an operator's unrelated shell configuration is never rewritten.
"""

from __future__ import annotations

import os
from dataclasses import replace
from os import environ
from os.path import expandvars
from pathlib import Path

from . import posix, records, windows
from .types import (
    ENV_VAR,
    MODELS_ENV_VAR,
    ActivationError,
    ActivationPlan,
    ActivationPreimage,
    ModelHomeActivation,
)


def activation_plan_payload(plan: ActivationPlan) -> dict:
    """Capture the exact original settings in the relocation's existing backup."""
    return records.encode(plan, platform=os.name)


def activation_plan_from_payload(value: object, *, target: Path) -> ActivationPlan:
    """Read captured settings, confined to this user's actual activation paths."""
    return records.decode(value, target=target, platform=os.name)


def read_activation() -> str | None:
    """Read the durable home authority, not this process's inherited value."""
    if os.name == 'nt':
        return windows.read_setting()[0]

    return posix.read_setting(Path.home())


def plan_activation(target: Path) -> ActivationPlan:
    """Preflight the persistent authority without changing anything."""
    intended = str(target)
    predecessor_kind = None
    try:
        if os.name == 'nt':
            predecessor, predecessor_kind = windows.read_setting()
        else:
            predecessor = read_activation()
    except ActivationError as exc:
        return ActivationPlan(
            supported=True, writable=False, predecessor=None,
            intended=intended, targets=(), detail=str(exc),
        )
    if os.name == 'nt':
        return windows.plan(target, predecessor, predecessor_kind)
    return posix.plan(target, predecessor)


def plan_relocation_activation(source: Path, target: Path) -> ActivationPlan:
    """Plan home activation and any explicit model directory contained in it."""
    plan = plan_activation(target)
    if plan.blocked:
        return plan
    try:
        if os.name == 'nt':
            previous, kind = windows.read_setting(MODELS_ENV_VAR)
        else:
            previous, kind = posix.read_setting(Path.home(), MODELS_ENV_VAR), None
        process = environ.get(MODELS_ENV_VAR)
        durable = expandvars(previous) if previous and os.name == 'nt' and kind == 2 else previous
        paths = [Path(value.strip()).expanduser().resolve() for value in (process, durable) if value and value.strip()]
        inside = [path for path in paths if path.is_relative_to(source)]
        if not inside:
            return plan
        effective = Path(process.strip()).expanduser().resolve() if process and process.strip() else (source / 'models').resolve()
        if any(path != effective for path in paths):
            raise ActivationError('process and persistent model-home settings disagree; select one model directory before relocation')
        moved = str(target / inside[0].relative_to(source))
        return replace(plan, model_home=ModelHomeActivation(previous, kind, process, moved),
                       detail=plan.detail + f'; rebind {MODELS_ENV_VAR} to {moved}')
    except (OSError, ValueError, ActivationError) as exc:
        return replace(plan, writable=False, detail=str(exc))


def bind_process_home(plan: ActivationPlan, *, restore: bool = False, source: Path | None = None) -> None:
    """Use the same model-home mapping for verification, children and recovery."""
    if restore and source is None:
        raise ActivationError('restoring the process home requires the recorded source')
    environ[ENV_VAR] = str(source) if restore else plan.intended
    model = plan.model_home
    if model is not None:
        value = model.process_predecessor
        if not restore and value is not None and value.strip():
            value = model.intended
        if value is None:
            environ.pop(MODELS_ENV_VAR, None)
        else:
            environ[MODELS_ENV_VAR] = value


def apply_activation(plan: ActivationPlan) -> None:
    """Persist the planned home, after revalidating the plan's predecessor.

    Raises :class:`ActivationError` if the authority changed since planning, so
    an approved plan can never write over a value someone else just set.
    """
    if plan.blocked:
        raise ActivationError(plan.detail)
    if os.name == 'nt':
        windows.apply(plan)
        return
    current = read_activation()
    if current != plan.predecessor:
        raise ActivationError(f'the persistent {ENV_VAR} setting changed after the plan was approved')
    posix.apply(plan)


def restore_activation(plan: ActivationPlan) -> None:
    """Restore the captured predecessor only where our published value remains."""
    if os.name == 'nt':
        windows.restore(plan)
        return
    posix.restore(plan.preimages, intended=plan.intended, model_home=plan.model_home)


__all__ = [
    'ENV_VAR',
    'MODELS_ENV_VAR',
    'ActivationError',
    'ActivationPlan',
    'ActivationPreimage',
    'ModelHomeActivation',
    'apply_activation',
    'activation_plan_payload',
    'activation_plan_from_payload',
    'plan_activation',
    'plan_relocation_activation',
    'bind_process_home',
    'read_activation',
    'restore_activation',
]
