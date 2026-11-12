"""What each host's memory store holds: which of its files are memory, and what else belongs there."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore.memory.native_providers import SOURCE_CLAUDE, SOURCE_CODEX, provider_for_kind

_ALWAYS_SKIPPED_DIRS = frozenset({'.git', '__pycache__'})


@dataclass(frozen=True)
class StoreFiles:
    """What one native store holds; scanning, routing and reporting all ask here.

    ``memory`` names the memory a file holds, from its path inside the store, or
    returns None. ``known_files`` and ``known_dirs`` are the host's other
    contents. Anything else is unrecognized, which is the first sign that a
    host changed where it keeps memory.
    """

    memory: Callable[[tuple[str, ...]], str | None]
    known_files: frozenset[str] = frozenset()
    known_dirs: frozenset[str] = frozenset()

    @property
    def skipped_dirs(self) -> frozenset[str]:
        return _ALWAYS_SKIPPED_DIRS | self.known_dirs


def _claude_memory(relative: tuple[str, ...]) -> str | None:
    """Claude names topic files freely, so every Markdown file but its index is memory."""
    name = relative[-1]
    if name == 'MEMORY.md' or not name.lower().endswith('.md'):
        return None
    prefix = name.partition('_')[0]
    return prefix if prefix in ('feedback', 'user', 'reference', 'project') else 'topic'


def _codex_memory(relative: tuple[str, ...]) -> str | None:
    """The first store's consolidated output: its summary and its handbook."""
    if relative in (('memory_summary.md',), ('MEMORY.md',)):
        return relative[0].removesuffix('.md')
    return None


def _codex_v2_memory(relative: tuple[str, ...]) -> str | None:
    """The second store has no handbook: its summary points into per-session recaps."""
    if relative == ('memory_summary.md',):
        return 'memory_summary'
    if len(relative) == 2 and relative[0] == 'rollout_summaries' and relative[1].endswith('.md'):
        return 'rollout_summary'
    return None


_CLAUDE_STORE = StoreFiles(
    _claude_memory,
    known_files=frozenset({'.consolidate-lock', 'MEMORY.md'}),
)


CODEX_STORES = {
    # ``raw_memories.md`` is only the input to consolidation, and Codex prunes it.
    'memories': StoreFiles(
        _codex_memory,
        known_files=frozenset({'phase2_workspace_diff.md', 'raw_memories.md'}),
        known_dirs=frozenset({'.codex-baseline', 'extensions', 'rollout_summaries', 'skills'}),
    ),
    'memories_v2': StoreFiles(
        _codex_v2_memory,
        known_files=frozenset({'phase2_workspace_diff.md'}),
        known_dirs=frozenset({'.codex-baseline', 'extensions', 'skills'}),
    ),
}


_NO_MEMORY_RULES = StoreFiles(lambda _relative: None)


def _claude_store(_root: Path) -> StoreFiles:
    return _CLAUDE_STORE


def _codex_store(root: Path) -> StoreFiles:
    return CODEX_STORES.get(root.name, _NO_MEMORY_RULES)


# The store a provider keeps in one folder.
_StoreResolver = Callable[[Path], StoreFiles]

# Discovery checks, as the package loads, that these cover exactly the catalog's providers.
STORE_RESOLVERS: dict[str, _StoreResolver] = {
    SOURCE_CLAUDE: _claude_store,
    SOURCE_CODEX: _codex_store,
}


def store_files(kind: str, root: Path) -> StoreFiles:
    return STORE_RESOLVERS[provider_for_kind(kind).kind](root)
