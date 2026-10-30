"""Compare, apply and restore only owned POSIX shell-profile settings."""
from __future__ import annotations

import hashlib
import os
import shlex
from pathlib import Path

from daecore import file_probe

from .types import (
    BLOCK_BEGIN,
    BLOCK_END,
    ENV_VAR,
    MODELS_ENV_VAR,
    PROFILES,
    ActivationError,
    ActivationPlan,
    ActivationPreimage,
    ModelHomeActivation,
)


def owned_values(body: str, *, profile: Path) -> dict[str, str]:
    lines = body.splitlines()
    begins = [index for index, line in enumerate(lines) if line.strip() == BLOCK_BEGIN]
    ends = [index for index, line in enumerate(lines) if line.strip() == BLOCK_END]
    if not begins and not ends:
        return {}
    if len(begins) != 1 or len(ends) != 1 or begins[0] >= ends[0]:
        raise ActivationError(
            f'the Daecore-owned home block in {profile} is malformed'
        )
    block = [line.strip() for line in lines[begins[0] + 1:ends[0]] if line.strip()]
    if not 1 <= len(block) <= 2:
        raise ActivationError(
            f'the Daecore-owned home block in {profile} has unexpected content'
        )
    values = {}
    for line in block:
        try:
            tokens = shlex.split(line, posix=True)
        except ValueError as exc:
            raise ActivationError(f'the Daecore-owned home block in {profile} is not valid shell syntax') from exc
        if len(tokens) != 2 or tokens[0] != 'export' or '=' not in tokens[1]:
            raise ActivationError(f'the Daecore-owned home block in {profile} is not authoritative')
        variable, value = tokens[1].split('=', 1)
        if variable not in {ENV_VAR, MODELS_ENV_VAR} or variable in values:
            raise ActivationError(f'the Daecore-owned home block in {profile} has unexpected content')
        values[variable] = value
    if ENV_VAR not in values:
        raise ActivationError(f'the Daecore-owned home block in {profile} lacks its home')
    return values


def read_setting(profile_home: Path, variable: str = ENV_VAR) -> str | None:
    values: set[str] = set()
    for name in PROFILES:
        profile = profile_home / name
        try:
            body = profile.read_text(encoding='utf-8')
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError) as exc:
            raise ActivationError(f'cannot read shell profile {profile} ({exc})') from exc
        value = owned_values(body, profile=profile).get(variable) or None
        if value is not None:
            values.add(value)
    if len(values) > 1:
        raise ActivationError(
            f'the Daecore-owned {variable} blocks disagree across shell profiles'
        )
    return next(iter(values), None)


def _shell_literal(value: str) -> str:
    """One POSIX single-quoted literal with embedded quotes escaped."""
    return "'" + value.replace("'", "'\"'\"'") + "'"


def rewrite_block(body: str, intended: str, model_home: ModelHomeActivation | None = None) -> str:
    """Replace the Daecore-owned block, preserving every other line.

    Only the owned block is changed. A user's unowned export is left exactly as
    written; the owned block is appended later and therefore wins in the shell.
    """
    settings = owned_values(body, profile=Path('<profile>'))
    settings[ENV_VAR] = intended
    if model_home is not None:
        settings[MODELS_ENV_VAR] = model_home.intended
    lines = body.splitlines()
    kept: list[str] = []
    inside = False
    for line in lines:
        stripped = line.strip()
        if stripped == BLOCK_BEGIN:
            inside = True
            continue
        if stripped == BLOCK_END:
            inside = False
            continue
        if inside:
            continue
        kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    kept.extend([
        '',
        BLOCK_BEGIN,
        *(f'export {key}={_shell_literal(value)}' for key, value in settings.items()),
        BLOCK_END,
    ])
    return '\n'.join(kept) + '\n'


def preimage_matches(preimage: ActivationPreimage) -> bool:
    try:
        if file_probe.path_is_symlink(preimage.path):
            return False
        if not file_probe.path_exists(preimage.path):
            return not preimage.existed
        if not preimage.existed:
            return False
        body = preimage.path.read_bytes()
    except OSError:
        return False
    return (
        preimage.sha256 is not None
        and hashlib.sha256(body).hexdigest() == preimage.sha256
        and body == preimage.body
    )


def restore(
    preimages: tuple[ActivationPreimage, ...],
    *,
    intended: str,
    model_home: ModelHomeActivation | None = None,
) -> None:
    from daecore._atomic_file import atomic_write_bytes

    failures: list[str] = []
    for preimage in preimages:
        try:
            if preimage_matches(preimage):
                continue
            expected = rewrite_block(
                preimage.body.decode('utf-8'), intended, model_home,
            ).encode('utf-8')
            if file_probe.path_is_symlink(preimage.path) or preimage.path.read_bytes() != expected:
                failures.append(f'{preimage.path} (changed since activation)')
                continue
            if preimage.existed:
                if not atomic_write_bytes(preimage.path, preimage.body):
                    failures.append(str(preimage.path))
            else:
                preimage.path.unlink(missing_ok=True)
        except OSError:
            failures.append(str(preimage.path))
    if failures:
        raise ActivationError(
            'could not restore shell profile preimages: ' + ', '.join(failures)
        )


def apply(plan: ActivationPlan) -> None:
    from daecore._atomic_file import atomic_write_bytes

    if len(plan.preimages) != len(plan.targets) or any(
        str(item.path) != target
        for item, target in zip(plan.preimages, plan.targets, strict=True)
    ):
        raise ActivationError('shell-profile activation plan is incomplete')
    if not all(preimage_matches(item) for item in plan.preimages):
        raise ActivationError(
            'a shell profile changed after the relocation plan was approved'
        )
    postimages = tuple(
        rewrite_block(item.body.decode('utf-8'), plan.intended, plan.model_home).encode('utf-8')
        for item in plan.preimages
    )
    attempted: list[ActivationPreimage] = []
    try:
        for preimage, body in zip(plan.preimages, postimages, strict=True):
            if not preimage_matches(preimage):
                raise ActivationError('a shell profile changed after the relocation plan was approved')
            # A write can finish before interruption reaches its caller.
            # Restoration checks the actual postimage, including this attempt.
            attempted.append(preimage)
            if not atomic_write_bytes(preimage.path, body):
                raise ActivationError(f'cannot update shell profile {preimage.path}')
    except BaseException as exc:
        try:
            restore(tuple(attempted), intended=plan.intended, model_home=plan.model_home)
        except ActivationError as rollback_exc:
            exc.add_note(f'activation rollback also failed: {rollback_exc}')
            raise exc from rollback_exc
        if isinstance(exc, ActivationError):
            raise ActivationError(f'{exc}; earlier profiles were restored exactly') from exc
        raise


def plan(target: Path, predecessor: str | None):
    intended = str(target)
    writable: list[str] = []
    preimages: list[ActivationPreimage] = []
    for name in PROFILES:
        profile = Path.home() / name
        try:
            exists = file_probe.path_exists(profile)
            if exists and (file_probe.path_is_symlink(profile) or not file_probe.path_is_file(profile)):
                raise ActivationError(
                    f'shell profile {profile} is not a trusted regular file'
                )
            if exists and not os.access(profile, os.W_OK):
                raise ActivationError(f'shell profile {profile} is not writable')
            if not exists and not os.access(Path.home(), os.W_OK):
                raise ActivationError(
                    f'shell profile directory {Path.home()} is not writable'
                )
            body = profile.read_bytes() if exists else b''
            body.decode('utf-8')
        except (OSError, UnicodeError, ActivationError) as exc:
            return ActivationPlan(
                True, False, predecessor, intended, (), str(exc),
            )
        writable.append(str(profile))
        preimages.append(ActivationPreimage(
            path=profile,
            existed=exists,
            sha256=hashlib.sha256(body).hexdigest() if exists else None,
            body=body,
        ))
    if not writable:
        return ActivationPlan(
            True, False, predecessor, intended, (),
            'no writable shell profile was found for the current user',
        )
    return ActivationPlan(
        True, True, predecessor, intended, tuple(writable),
        f'set {ENV_VAR} in a Daecore-owned block', tuple(preimages),
    )
