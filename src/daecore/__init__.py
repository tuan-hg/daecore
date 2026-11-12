"""Package startup policy and metadata; runtime APIs live in their owners."""

import os as _os

from daecore._error_mode import suppress_windows_error_dialogs as _suppress_windows_error_dialogs

# Covers CLI, daemon, module tools and spawned workers before their imports.
_suppress_windows_error_dialogs()

# numpy's OpenBLAS reserves memory for every CPU thread in each process that
# imports it, hundreds of megabytes that are never used: retrieval scoring
# bypasses it and ONNX Runtime keeps its own threads. Only admission's prototype
# scoring multiplies through it, and one thread costs that milliseconds on large
# batches. Set before any import can load numpy, and inherited by spawned
# workers; a value the user chose wins.
_os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

from daecore.runtime_use import hold_current_runtime as _hold_current_runtime  # noqa: E402

_hold_current_runtime()

from daecore._version import __version__  # noqa: E402 - the policy precedes every other import

__all__ = ["__version__"]
