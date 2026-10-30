"""Compare, apply and restore per-user Windows environment settings."""
from __future__ import annotations

from pathlib import Path

from .types import (
    ENV_VAR,
    MODELS_ENV_VAR,
    ActivationError,
    ActivationPlan,
)


def _key():
    import winreg  # type: ignore

    return winreg.OpenKey(
        winreg.HKEY_CURRENT_USER, 'Environment', 0,
        winreg.KEY_READ | winreg.KEY_WRITE,
    )


def read_setting(variable: str = ENV_VAR) -> tuple[str | None, int | None]:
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


def _settings(plan: ActivationPlan) -> tuple:
    settings = [(ENV_VAR, plan.predecessor, plan.predecessor_kind, plan.intended)]
    if plan.model_home is not None:
        model = plan.model_home
        settings.append((MODELS_ENV_VAR, model.predecessor, model.predecessor_kind, model.intended))
    return tuple(settings)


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


def plan(target: Path, predecessor: str | None, predecessor_kind: int | None):
    intended = str(target)
    try:
        with _key():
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


def apply(plan: ActivationPlan):
    settings = _settings(plan)
    for variable, previous, kind, _intended in settings:
        if read_setting(variable) != (previous, kind):
            raise ActivationError(f'the persistent {variable} setting changed after the plan was approved')

    import winreg  # type: ignore

    try:
        with _key() as key:
            for variable, previous, kind, intended in settings:
                if read_setting(variable) != (previous, kind):
                    raise ActivationError(f'the persistent {variable} setting changed after the plan was approved')
                winreg.SetValueEx(key, variable, 0, winreg.REG_SZ, intended)
    except OSError as exc:
        raise ActivationError(
            f'cannot write the persistent {ENV_VAR} setting ({exc})'
        ) from exc
    _broadcast_environment_change()
    return


def restore(plan: ActivationPlan):
    import winreg  # type: ignore

    settings = _settings(plan)
    # Inspect all values before restoring any; a later owner is never lost.
    for variable, previous, kind, intended in settings:
        current = read_setting(variable)
        if current not in {(previous, kind), (intended, winreg.REG_SZ)}:
            raise ActivationError(f'the persistent {variable} setting changed since activation')
    try:
        with _key() as key:
            for variable, previous, kind, intended in settings:
                current = read_setting(variable)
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
