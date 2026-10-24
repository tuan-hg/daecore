"""Package startup policy and metadata; runtime APIs live in their owners."""

from daecore._error_mode import suppress_windows_error_dialogs as _suppress_windows_error_dialogs

# Covers CLI, daemon, module tools and spawned workers before their imports.
_suppress_windows_error_dialogs()

from daecore.runtime_use import hold_current_runtime as _hold_current_runtime  # noqa: E402

_hold_current_runtime()

from daecore._version import __version__  # noqa: E402 - the policy precedes every other import

__all__ = ["__version__"]
