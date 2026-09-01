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

import hashlib
import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

ENV_VAR = 'DAECORE_HOME'

_BLOCK_BEGIN = '# >>> daecore home >>>'
_BLOCK_END = '# <<< daecore home <<<'

_POSIX_PROFILES = ('.bashrc', '.zshrc')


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
class ActivationPlan:
    """What relocation intends to do to the persistent home authority."""

    supported: bool
    writable: bool
    predecessor: str | None
    intended: str
    targets: tuple[str, ...]
    detail: str
    preimages: tuple[ActivationPreimage, ...] = field(default=(), repr=False)

    @property
    def blocked(self) -> bool:
        return not (self.supported and self.writable)


def _windows_key():
    import winreg  # type: ignore

    return winreg.OpenKey(
        winreg.HKEY_CURRENT_USER, 'Environment', 0,
        winreg.KEY_READ | winreg.KEY_WRITE,
    )


def _owned_block_value(body: str, *, profile: Path) -> str | None:
    lines = body.splitlines()
    begins = [index for index, line in enumerate(lines) if line.strip() == _BLOCK_BEGIN]
    ends = [index for index, line in enumerate(lines) if line.strip() == _BLOCK_END]
    if not begins and not ends:
        return None
    if len(begins) != 1 or len(ends) != 1 or begins[0] >= ends[0]:
        raise ActivationError(
            f'the Daecore-owned home block in {profile} is malformed'
        )
    block = [line.strip() for line in lines[begins[0] + 1:ends[0]] if line.strip()]
    if len(block) != 1:
        raise ActivationError(
            f'the Daecore-owned home block in {profile} has unexpected content'
        )
    try:
        tokens = shlex.split(block[0], posix=True)
    except ValueError as exc:
        raise ActivationError(
            f'the Daecore-owned home block in {profile} is not valid shell syntax'
        ) from exc
    prefix = f'{ENV_VAR}='
    if len(tokens) != 2 or tokens[0] != 'export' or not tokens[1].startswith(prefix):
        raise ActivationError(
            f'the Daecore-owned home block in {profile} is not authoritative'
        )
    value = tokens[1][len(prefix):]
    return value or None


def _read_posix_activation(profile_home: Path) -> str | None:
    values: set[str] = set()
    for name in _POSIX_PROFILES:
        profile = profile_home / name
        try:
            body = profile.read_text(encoding='utf-8')
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError) as exc:
            raise ActivationError(f'cannot read shell profile {profile} ({exc})') from exc
        value = _owned_block_value(body, profile=profile)
        if value is not None:
            values.add(value)
    if len(values) > 1:
        raise ActivationError(
            f'the Daecore-owned {ENV_VAR} blocks disagree across shell profiles'
        )
    return next(iter(values), None)


def read_activation() -> str | None:
    """The value future processes would resolve, or None when none is set.

    This reads the durable authority, never this process's inherited
    environment: an exported variable in the current shell says nothing about
    what the next one will see.
    """
    if os.name == 'nt':
        import winreg  # type: ignore

        try:
            with winreg.OpenKey(
                winreg.HKEY_CURRENT_USER, 'Environment', 0, winreg.KEY_READ,
            ) as key:
                value, _kind = winreg.QueryValueEx(key, ENV_VAR)
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise ActivationError(
                f'cannot read the persistent {ENV_VAR} setting ({exc})'
            ) from exc
        return str(value) if value else None

    return _read_posix_activation(Path.home())


def plan_activation(target: Path) -> ActivationPlan:
    """Preflight the persistent authority without changing anything."""
    intended = str(target)
    try:
        predecessor = read_activation()
    except ActivationError as exc:
        return ActivationPlan(
            supported=True, writable=False, predecessor=None,
            intended=intended, targets=(), detail=str(exc),
        )

    if os.name == 'nt':
        try:
            with _windows_key():
                pass
        except ImportError:
            return ActivationPlan(
                False, False, predecessor, intended, (),
                'this platform exposes no supported persistent home authority',
            )
        except OSError as exc:
            return ActivationPlan(
                True, False, predecessor, intended, (),
                f'the per-user environment block is not writable ({exc})',
            )
        return ActivationPlan(
            True, True, predecessor, intended, ('HKCU\\Environment',),
            f'set {ENV_VAR} in the per-user environment block',
        )

    writable: list[str] = []
    preimages: list[ActivationPreimage] = []
    for name in _POSIX_PROFILES:
        profile = Path.home() / name
        try:
            exists = profile.exists()
            if exists and (profile.is_symlink() or not profile.is_file()):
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


def _shell_literal(value: str) -> str:
    """One POSIX single-quoted literal with embedded quotes escaped."""
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _rewrite_posix_block(body: str, intended: str) -> str:
    """Replace the Daecore-owned block, preserving every other line.

    Only the owned block is changed. A user's unowned export is left exactly as
    written; the owned block is appended later and therefore wins in the shell.
    """
    _owned_block_value(body, profile=Path('<profile>'))
    lines = body.splitlines()
    kept: list[str] = []
    inside = False
    for line in lines:
        stripped = line.strip()
        if stripped == _BLOCK_BEGIN:
            inside = True
            continue
        if stripped == _BLOCK_END:
            inside = False
            continue
        if inside:
            continue
        kept.append(line)
    while kept and not kept[-1].strip():
        kept.pop()
    kept.extend([
        '',
        _BLOCK_BEGIN,
        f'export {ENV_VAR}={_shell_literal(intended)}',
        _BLOCK_END,
    ])
    return '\n'.join(kept) + '\n'


def _preimage_matches(preimage: ActivationPreimage) -> bool:
    try:
        if preimage.path.is_symlink():
            return False
        if not preimage.path.exists():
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


def _restore_posix_preimages(
    preimages: tuple[ActivationPreimage, ...],
) -> None:
    from daecore._atomic_file import atomic_write_bytes

    failures: list[str] = []
    for preimage in preimages:
        try:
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


def _apply_posix_activation(plan: ActivationPlan) -> None:
    from daecore._atomic_file import atomic_write_bytes

    if len(plan.preimages) != len(plan.targets) or any(
        str(item.path) != target
        for item, target in zip(plan.preimages, plan.targets, strict=True)
    ):
        raise ActivationError('shell-profile activation plan is incomplete')
    if not all(_preimage_matches(item) for item in plan.preimages):
        raise ActivationError(
            'a shell profile changed after the relocation plan was approved'
        )
    postimages = tuple(
        _rewrite_posix_block(item.body.decode('utf-8'), plan.intended).encode('utf-8')
        for item in plan.preimages
    )
    written: list[ActivationPreimage] = []
    for preimage, body in zip(plan.preimages, postimages, strict=True):
        if atomic_write_bytes(preimage.path, body):
            written.append(preimage)
            continue
        try:
            _restore_posix_preimages(tuple(written))
        except ActivationError as rollback_exc:
            raise ActivationError(
                f'cannot update shell profile {preimage.path}; rollback also '
                f'failed ({rollback_exc})'
            ) from rollback_exc
        raise ActivationError(
            f'cannot update shell profile {preimage.path}; earlier profiles '
            'were restored exactly'
        )


def apply_activation(plan: ActivationPlan) -> None:
    """Persist the planned home, after revalidating the plan's predecessor.

    Raises :class:`ActivationError` if the authority changed since planning, so
    an approved plan can never write over a value someone else just set.
    """
    if plan.blocked:
        raise ActivationError(plan.detail)
    current = read_activation()
    if current != plan.predecessor:
        raise ActivationError(
            f'the persistent {ENV_VAR} setting changed after the plan was '
            f'approved (expected {plan.predecessor!r}, found {current!r})'
        )

    if os.name == 'nt':
        import winreg  # type: ignore

        try:
            with _windows_key() as key:
                winreg.SetValueEx(key, ENV_VAR, 0, winreg.REG_SZ, plan.intended)
        except OSError as exc:
            raise ActivationError(
                f'cannot write the persistent {ENV_VAR} setting ({exc})'
            ) from exc
        _broadcast_environment_change()
        return

    _apply_posix_activation(plan)


def restore_activation(plan: ActivationPlan) -> None:
    """Put the persistent authority back to the plan's predecessor value.

    Used when a POSIX activation reached some shell profiles but not all: the
    ones that took the new home are put back, so a refused activation leaves
    every profile agreeing rather than half the shells pointed somewhere new.
    """
    if os.name == 'nt':
        import winreg  # type: ignore

        try:
            with _windows_key() as key:
                if plan.predecessor is None:
                    try:
                        winreg.DeleteValue(key, ENV_VAR)
                    except FileNotFoundError:
                        pass
                else:
                    winreg.SetValueEx(
                        key, ENV_VAR, 0, winreg.REG_SZ, plan.predecessor,
                    )
        except OSError as exc:
            raise ActivationError(
                f'cannot restore the persistent {ENV_VAR} setting ({exc})'
            ) from exc
        _broadcast_environment_change()
        return

    _restore_posix_preimages(plan.preimages)


def _broadcast_environment_change() -> None:
    """Tell already-running shells that the user environment changed.

    Best-effort: a new process reads the registry either way, so a failed
    broadcast never makes the activation itself untrue.
    """
    try:
        import ctypes

        ctypes.windll.user32.SendMessageTimeoutW(  # type: ignore[attr-defined]
            0xFFFF, 0x001A, 0, 'Environment', 0x0002, 1000, None,
        )
    except Exception:  # noqa: BLE001 — cosmetic notification only
        pass


__all__ = [
    'ENV_VAR',
    'ActivationError',
    'ActivationPlan',
    'ActivationPreimage',
    'apply_activation',
    'plan_activation',
    'read_activation',
    'restore_activation',
]
