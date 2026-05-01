"""daecore — long-term agentic memory via MCP.

Public surface kept narrow on purpose; most consumers go through the CLI
(`daecore ...`) or the MCP server (`daecore-mcp` console-script). Programmatic
embedders import a small set of names directly.

`Daecore` is the agent-facing alias for `MemoryStore` — the orchestrator that
holds the records / events / edges JSONL files and exposes lifecycle-managed
write methods (`remember`, `activate`, `validate`, `decay`, etc.). Internal
modules continue to import `MemoryStore` directly; agent docs reference the
shorter `Daecore` name on the public surface.
"""
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

from daecore.memory.store import MemoryStore as Daecore

try:
    __version__ = _pkg_version("daecore")
except PackageNotFoundError:
    # Source-tree run without an editable install. Fall back to the pinned
    # string so `python -c "import daecore; print(daecore.__version__)"` works
    # even before `pip install -e .`.
    from ._version import __version__

__all__ = ["Daecore", "__version__"]
