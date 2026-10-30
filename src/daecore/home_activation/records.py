"""Encode and validate frozen activation evidence without writing settings."""
from __future__ import annotations

import base64
import hashlib
from dataclasses import asdict
from pathlib import Path

from .types import (
    PROFILES,
    ActivationError,
    ActivationPlan,
    ActivationPreimage,
    ModelHomeActivation,
)


def encode(plan: ActivationPlan, *, platform: str) -> dict:
    """Capture the exact original settings in the relocation's existing backup."""
    if plan.blocked:
        raise ActivationError('a blocked activation plan cannot authorize recovery')
    return {
        'platform': platform,
        'predecessor': plan.predecessor,
        'predecessor_kind': plan.predecessor_kind,
        'intended': plan.intended,
        'model_home': asdict(plan.model_home) if plan.model_home is not None else None,
        'profiles': [
            {
                'path': str(item.path), 'existed': item.existed,
                'sha256': item.sha256,
                'body': base64.b64encode(item.body).decode('ascii'),
            }
            for item in plan.preimages
        ],
    }


def decode(value: object, *, target: Path, platform: str) -> ActivationPlan:
    fields = {'platform', 'predecessor', 'predecessor_kind', 'intended', 'profiles', 'model_home'}
    if (
        not isinstance(value, dict) or set(value) != fields
        or value['platform'] != platform or value['intended'] != str(target)
        or not (value['predecessor'] is None or isinstance(value['predecessor'], str))
        or not isinstance(value['profiles'], list)
    ):
        raise ActivationError('relocation activation evidence is invalid or belongs to another target')
    if platform == 'nt':
        targets, preimages = _windows_preimages(value)
    else:
        targets, preimages = _posix_preimages(value)
    model = _model_home(value['model_home'], target, platform)
    return ActivationPlan(
        True, True, value['predecessor'], str(target), targets,
        'restore the relocation-owned original settings', preimages,
        predecessor_kind=value['predecessor_kind'],
        model_home=model,
    )


def _windows_preimages(value):
    import winreg

    kind = value['predecessor_kind']
    valid_kind = (
        kind is None if value['predecessor'] is None
        else type(kind) is int and kind in {winreg.REG_SZ, winreg.REG_EXPAND_SZ}
    )
    if value['profiles'] or not valid_kind:
        raise ActivationError('Windows activation evidence is invalid')
    targets = ('HKCU\\Environment',)
    preimages = ()
    return targets, preimages


def _posix_preimages(value):
    targets = tuple(str(Path.home() / name) for name in PROFILES)
    if value['predecessor_kind'] is not None or len(value['profiles']) != len(targets):
        raise ActivationError('shell-profile activation evidence is incomplete')
    captured = []
    for item, path in zip(value['profiles'], targets, strict=True):
        captured.append(_preimage(item, path))
    preimages = tuple(captured)
    return targets, preimages


def _preimage(item, path):
    if (
        not isinstance(item, dict) or set(item) != {'path', 'existed', 'sha256', 'body'}
        or item['path'] != path or type(item['existed']) is not bool
        or not isinstance(item['body'], str)
    ):
        raise ActivationError('shell-profile activation evidence names an unowned path')
    try:
        body = base64.b64decode(item['body'], validate=True)
        body.decode('utf-8')
    except (ValueError, UnicodeError) as exc:
        raise ActivationError('shell-profile activation preimage is invalid') from exc
    expected = hashlib.sha256(body).hexdigest() if item['existed'] else None
    if item['sha256'] != expected or (not item['existed'] and body):
        raise ActivationError('shell-profile activation preimage does not match its digest')
    return ActivationPreimage(Path(path), item['existed'], expected, body)


def _model_home(model, target: Path, platform: str):
    if model is not None:
        if (not isinstance(model, dict)
                or set(model) != {'predecessor', 'predecessor_kind', 'process_predecessor', 'intended'}
                or any(model[key] is not None and not isinstance(model[key], str)
                       for key in ('predecessor', 'process_predecessor'))
                or not isinstance(model['intended'], str)
                or not Path(model['intended']).is_absolute()
                or not Path(model['intended']).is_relative_to(target)):
            raise ActivationError('relocated model-home evidence is invalid')
        kind = model['predecessor_kind']
        if platform == 'nt':
            import winreg

            valid = kind is None if model['predecessor'] is None else type(kind) is int and kind in {winreg.REG_SZ, winreg.REG_EXPAND_SZ}
        else:
            valid = kind is None
        if not valid:
            raise ActivationError('relocated model-home setting type is invalid')
        model = ModelHomeActivation(**model)
    return model
