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

import base64
import hashlib
import os
import shlex
from dataclasses import asdict, dataclass, field, replace
from os import environ
from os.path import expandvars
from pathlib import Path

from daecore import file_probe

ENV_VAR = 'DAECORE_HOME'
MODELS_ENV_VAR = 'DAECORE_MODELS_HOME'
ACTIVATION_SCHEMA_VERSION = 2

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


def activation_plan_payload(plan: ActivationPlan) -> dict:
    """Capture the exact original settings in the relocation's existing backup."""
    if plan.blocked:
        raise ActivationError('a blocked activation plan cannot authorize recovery')
    return {
        'version': ACTIVATION_SCHEMA_VERSION,
        'platform': os.name,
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


def activation_plan_from_payload(value: object, *, target: Path) -> ActivationPlan:
    """Read captured settings, confined to this user's actual activation paths."""
    fields = {'version', 'platform', 'predecessor', 'predecessor_kind', 'intended', 'profiles', 'model_home'}
    if (
        not isinstance(value, dict) or set(value) != fields
        or type(value['version']) is not int or value['version'] != ACTIVATION_SCHEMA_VERSION
        or value['platform'] != os.name or value['intended'] != str(target)
        or not (value['predecessor'] is None or isinstance(value['predecessor'], str))
        or not isinstance(value['profiles'], list)
    ):
        raise ActivationError('relocation activation evidence is invalid or belongs to another target')
    if os.name == 'nt':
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
    else:
        targets = tuple(str(Path.home() / name) for name in _POSIX_PROFILES)
        if value['predecessor_kind'] is not None or len(value['profiles']) != len(targets):
            raise ActivationError('shell-profile activation evidence is incomplete')
        captured = []
        for item, path in zip(value['profiles'], targets, strict=True):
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
            captured.append(ActivationPreimage(Path(path), item['existed'], expected, body))
        preimages = tuple(captured)
    model = value['model_home']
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
        if os.name == 'nt':
            valid = kind is None if model['predecessor'] is None else type(kind) is int and kind in {winreg.REG_SZ, winreg.REG_EXPAND_SZ}
        else:
            valid = kind is None
        if not valid:
            raise ActivationError('relocated model-home setting type is invalid')
        model = ModelHomeActivation(**model)
    return ActivationPlan(
        True, True, value['predecessor'], str(target), targets,
        'restore the relocation-owned original settings', preimages,
        predecessor_kind=value['predecessor_kind'],
        model_home=model,
    )


def _windows_key():
    import winreg  # type: ignore

    return winreg.OpenKey(
        winreg.HKEY_CURRENT_USER, 'Environment', 0,
        winreg.KEY_READ | winreg.KEY_WRITE,
    )


def _owned_block_values(body: str, *, profile: Path) -> dict[str, str]:
    lines = body.splitlines()
    begins = [index for index, line in enumerate(lines) if line.strip() == _BLOCK_BEGIN]
    ends = [index for index, line in enumerate(lines) if line.strip() == _BLOCK_END]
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


def _owned_block_value(body: str, *, profile: Path) -> str | None:
    return _owned_block_values(body, profile=profile).get(ENV_VAR) or None


def _read_posix_activation(profile_home: Path, variable: str = ENV_VAR) -> str | None:
    values: set[str] = set()
    for name in _POSIX_PROFILES:
        profile = profile_home / name
        try:
            body = profile.read_text(encoding='utf-8')
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError) as exc:
            raise ActivationError(f'cannot read shell profile {profile} ({exc})') from exc
        value = _owned_block_values(body, profile=profile).get(variable) or None
        if value is not None:
            values.add(value)
    if len(values) > 1:
        raise ActivationError(
            f'the Daecore-owned {variable} blocks disagree across shell profiles'
        )
    return next(iter(values), None)


def _read_windows_activation(variable: str = ENV_VAR) -> tuple[str | None, int | None]:
    import winreg  # type: ignore

    try:
        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER, 'Environment', 0, winreg.KEY_READ,
        ) as key:
            value, kind = winreg.QueryValueEx(key, variable)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        raise ActivationError(
            f'cannot read the persistent {variable} setting ({exc})'
        ) from exc
    if not isinstance(value, str) or kind not in {winreg.REG_SZ, winreg.REG_EXPAND_SZ}:
        raise ActivationError(f'the persistent {variable} setting is not a string value')
    return value, kind


def read_activation() -> str | None:
    """Read the durable home authority, not this process's inherited value."""
    if os.name == 'nt':
        return _read_windows_activation()[0]

    return _read_posix_activation(Path.home())


def plan_activation(target: Path) -> ActivationPlan:
    """Preflight the persistent authority without changing anything."""
    intended = str(target)
    predecessor_kind = None
    try:
        if os.name == 'nt':
            predecessor, predecessor_kind = _read_windows_activation()
        else:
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
            predecessor_kind=predecessor_kind,
        )

    writable: list[str] = []
    preimages: list[ActivationPreimage] = []
    for name in _POSIX_PROFILES:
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


def plan_relocation_activation(source: Path, target: Path) -> ActivationPlan:
    """Plan home activation and any explicit model directory contained in it."""
    plan = plan_activation(target)
    if plan.blocked:
        return plan
    try:
        if os.name == 'nt':
            previous, kind = _read_windows_activation(MODELS_ENV_VAR)
        else:
            previous, kind = _read_posix_activation(Path.home(), MODELS_ENV_VAR), None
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


def _shell_literal(value: str) -> str:
    """One POSIX single-quoted literal with embedded quotes escaped."""
    return "'" + value.replace("'", "'\"'\"'") + "'"


def _rewrite_posix_block(body: str, intended: str, model_home: ModelHomeActivation | None = None) -> str:
    """Replace the Daecore-owned block, preserving every other line.

    Only the owned block is changed. A user's unowned export is left exactly as
    written; the owned block is appended later and therefore wins in the shell.
    """
    settings = _owned_block_values(body, profile=Path('<profile>'))
    settings[ENV_VAR] = intended
    if model_home is not None:
        settings[MODELS_ENV_VAR] = model_home.intended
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
        *(f'export {key}={_shell_literal(value)}' for key, value in settings.items()),
        _BLOCK_END,
    ])
    return '\n'.join(kept) + '\n'


def _preimage_matches(preimage: ActivationPreimage) -> bool:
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


def _restore_posix_preimages(
    preimages: tuple[ActivationPreimage, ...],
    *,
    intended: str,
    model_home: ModelHomeActivation | None = None,
) -> None:
    from daecore._atomic_file import atomic_write_bytes

    failures: list[str] = []
    for preimage in preimages:
        try:
            if _preimage_matches(preimage):
                continue
            expected = _rewrite_posix_block(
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
        _rewrite_posix_block(item.body.decode('utf-8'), plan.intended, plan.model_home).encode('utf-8')
        for item in plan.preimages
    )
    attempted: list[ActivationPreimage] = []
    try:
        for preimage, body in zip(plan.preimages, postimages, strict=True):
            if not _preimage_matches(preimage):
                raise ActivationError('a shell profile changed after the relocation plan was approved')
            # A write can finish before interruption reaches its caller.
            # Restoration checks the actual postimage, including this attempt.
            attempted.append(preimage)
            if not atomic_write_bytes(preimage.path, body):
                raise ActivationError(f'cannot update shell profile {preimage.path}')
    except BaseException as exc:
        try:
            _restore_posix_preimages(tuple(attempted), intended=plan.intended, model_home=plan.model_home)
        except ActivationError as rollback_exc:
            exc.add_note(f'activation rollback also failed: {rollback_exc}')
            raise exc from rollback_exc
        if isinstance(exc, ActivationError):
            raise ActivationError(f'{exc}; earlier profiles were restored exactly') from exc
        raise


def _windows_settings(plan: ActivationPlan) -> tuple:
    settings = [(ENV_VAR, plan.predecessor, plan.predecessor_kind, plan.intended)]
    if plan.model_home is not None:
        model = plan.model_home
        settings.append((MODELS_ENV_VAR, model.predecessor, model.predecessor_kind, model.intended))
    return tuple(settings)


def apply_activation(plan: ActivationPlan) -> None:
    """Persist the planned home, after revalidating the plan's predecessor.

    Raises :class:`ActivationError` if the authority changed since planning, so
    an approved plan can never write over a value someone else just set.
    """
    if plan.blocked:
        raise ActivationError(plan.detail)
    if os.name == 'nt':
        settings = _windows_settings(plan)
        for variable, previous, kind, _intended in settings:
            if _read_windows_activation(variable) != (previous, kind):
                raise ActivationError(f'the persistent {variable} setting changed after the plan was approved')
    else:
        current = read_activation()
        if current != plan.predecessor:
            raise ActivationError(f'the persistent {ENV_VAR} setting changed after the plan was approved')

    if os.name == 'nt':
        import winreg  # type: ignore

        try:
            with _windows_key() as key:
                for variable, previous, kind, intended in settings:
                    if _read_windows_activation(variable) != (previous, kind):
                        raise ActivationError(f'the persistent {variable} setting changed after the plan was approved')
                    winreg.SetValueEx(key, variable, 0, winreg.REG_SZ, intended)
        except OSError as exc:
            raise ActivationError(
                f'cannot write the persistent {ENV_VAR} setting ({exc})'
            ) from exc
        _broadcast_environment_change()
        return

    _apply_posix_activation(plan)


def restore_activation(plan: ActivationPlan) -> None:
    """Restore the captured predecessor only where our published value remains."""
    if os.name == 'nt':
        import winreg  # type: ignore

        settings = _windows_settings(plan)
        # Inspect all values before restoring any; a later owner is never lost.
        for variable, previous, kind, intended in settings:
            current = _read_windows_activation(variable)
            if current not in {(previous, kind), (intended, winreg.REG_SZ)}:
                raise ActivationError(f'the persistent {variable} setting changed since activation')
        try:
            with _windows_key() as key:
                for variable, previous, kind, intended in settings:
                    current = _read_windows_activation(variable)
                    if current == (previous, kind):
                        continue
                    if current != (intended, winreg.REG_SZ):
                        raise ActivationError(f'the persistent {variable} setting changed since activation')
                    if previous is None:
                        try:
                            winreg.DeleteValue(key, variable)
                        except FileNotFoundError:
                            pass
                    else:
                        winreg.SetValueEx(key, variable, 0, kind, previous)
        except OSError as exc:
            raise ActivationError(
                f'cannot restore the persistent {ENV_VAR} setting ({exc})'
            ) from exc
        _broadcast_environment_change()
        return

    _restore_posix_preimages(plan.preimages, intended=plan.intended, model_home=plan.model_home)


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
