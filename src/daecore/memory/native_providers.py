"""Closed catalog of native-memory providers supported by Daecore.

The catalog is the extension boundary. Common discovery, consent, status, and
sync code iterate :data:`NATIVE_MEMORY_PROVIDERS`; provider-specific storage
knowledge stays behind each descriptor. Supporting another agent means adding
its detector, file classifier, and one catalog entry. Unknown agents are never
guessed from arbitrary directories.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from daecore.workspace.identity import qualified_name, short_suffix

SOURCE_CLAUDE = 'claude-code'
SOURCE_CODEX = 'codex'

if TYPE_CHECKING:
    from daecore.memory.native_import import NativeMemorySource


class _Discoverer(Protocol):
    def __call__(
        self,
        root: Path,
        *,
        project_root: Path | None,
        include_empty: bool,
        registry: object | None,
    ) -> list[NativeMemorySource]: ...


_FileClassifier = Callable[[str], tuple[str, str] | None]


class UnsupportedNativeProviderError(ValueError):
    """A persisted or requested native source has no supported provider."""


@dataclass(frozen=True, slots=True)
class NativeMemoryProvider:
    """One supported agent's native-memory storage contract."""

    kind: str
    family: str
    display_name: str
    consent_key_base: str
    workspace_scoped: bool
    discover: _Discoverer
    classify_file: _FileClassifier

    def owns_consent_key(self, consent_key: str) -> bool:
        if self.workspace_scoped:
            prefix = f'{self.consent_key_base}:'
            return consent_key.startswith(prefix) and len(consent_key) > len(prefix)
        return consent_key == self.consent_key_base

    def valid_source_ref(
        self,
        source_ref: str,
        *,
        source_id: str,
        workspace_id: str | None,
    ) -> bool:
        if not self.workspace_scoped:
            return source_ref == self.family
        prefix = f'{self.family}:'
        if not source_ref.startswith(prefix):
            return False
        selector = source_ref.removeprefix(prefix)
        source_suffix = source_id.removeprefix('src_')[:8]
        if source_suffix and selector == f'unregistered@{source_suffix}':
            # Binding a previously unregistered source to a workspace changes
            # attribution, not the selector minted with its source identity.
            return True
        if workspace_id:
            name, separator, suffix = selector.rpartition('@')
            return bool(
                separator
                and name
                and suffix == short_suffix(workspace_id)
            )
        return False

    def source_ref(
        self,
        *,
        consent_key: str,
        source_id: str,
        workspace_display: str | None,
        workspace_id: str | None,
    ) -> str:
        """Mint the provider's copyable human selector."""
        if not self.owns_consent_key(consent_key):
            raise UnsupportedNativeProviderError(
                f'{consent_key!r} is not a {self.kind} consent key'
            )
        if not self.workspace_scoped:
            return self.family
        if workspace_id and workspace_display:
            return f'{self.family}:{qualified_name(workspace_display, workspace_id)}'
        source_suffix = source_id.removeprefix('src_')[:8]
        if not source_suffix:
            raise UnsupportedNativeProviderError(
                f'{self.kind} consent key has no source identity'
            )
        return f'{self.family}:unregistered@{source_suffix}'


def _discover_claude(
    root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
    registry: object | None = None,
) -> list[NativeMemorySource]:
    from daecore.memory.native_import.discovery import _discover_claude_sources

    return _discover_claude_sources(
        root,
        project_root=project_root,
        include_empty=include_empty,
        registry=registry,
    )


def _discover_codex(
    root: Path,
    *,
    project_root: Path | None,
    include_empty: bool,
    registry: object | None = None,
) -> list[NativeMemorySource]:
    del project_root, registry
    from daecore.memory.native_import.discovery import _discover_codex_source

    source = _discover_codex_source(root, include_empty=include_empty)
    return [] if source is None else [source]


def _classify_claude_file(filename: str) -> tuple[str, str] | None:
    for prefix in ('feedback', 'user', 'reference', 'project'):
        if filename.startswith(f'{prefix}_') and filename.endswith('.md'):
            return prefix, 'constraint' if prefix != 'project' else 'observation'
    return None


def _classify_codex_file(filename: str) -> tuple[str, str] | None:
    if filename == 'memory_summary.md':
        return 'memory_summary', 'constraint'
    if filename == 'raw_memories.md':
        return 'raw_memories', 'observation'
    return None


# This is the complete supported-provider surface. Common product paths must
# iterate it rather than growing their own provider conditionals.
NATIVE_MEMORY_PROVIDERS: tuple[NativeMemoryProvider, ...] = (
    NativeMemoryProvider(
        kind=SOURCE_CLAUDE,
        family='claude',
        display_name='Claude Code',
        consent_key_base=f'imported:{SOURCE_CLAUDE}',
        workspace_scoped=True,
        discover=_discover_claude,
        classify_file=_classify_claude_file,
    ),
    NativeMemoryProvider(
        kind=SOURCE_CODEX,
        family='codex',
        display_name='Codex',
        consent_key_base=f'imported:{SOURCE_CODEX}',
        workspace_scoped=False,
        discover=_discover_codex,
        classify_file=_classify_codex_file,
    ),
)

_PROVIDERS_BY_KIND = {provider.kind: provider for provider in NATIVE_MEMORY_PROVIDERS}
if not NATIVE_MEMORY_PROVIDERS:
    raise RuntimeError('native-memory provider catalog must not be empty')
if len(_PROVIDERS_BY_KIND) != len(NATIVE_MEMORY_PROVIDERS):
    raise RuntimeError('native-memory provider kinds must be unique')
if len({provider.family for provider in NATIVE_MEMORY_PROVIDERS}) != len(
    NATIVE_MEMORY_PROVIDERS
):
    raise RuntimeError('native-memory provider families must be unique')
if len({provider.consent_key_base for provider in NATIVE_MEMORY_PROVIDERS}) != len(
    NATIVE_MEMORY_PROVIDERS
):
    raise RuntimeError('native-memory provider consent-key bases must be unique')
for provider in NATIVE_MEMORY_PROVIDERS:
    sample_key = (
        f'{provider.consent_key_base}:catalog-check'
        if provider.workspace_scoped
        else provider.consent_key_base
    )
    if sum(
        candidate.owns_consent_key(sample_key)
        for candidate in NATIVE_MEMORY_PROVIDERS
    ) != 1:
        raise RuntimeError('native-memory provider consent-key domains must be disjoint')
if any(
    not provider.kind
    or not provider.family
    or not provider.display_name
    or not provider.consent_key_base
    for provider in NATIVE_MEMORY_PROVIDERS
):
    raise RuntimeError('native-memory provider fields must not be empty')


def provider_for_kind(kind: str) -> NativeMemoryProvider:
    try:
        return _PROVIDERS_BY_KIND[kind]
    except KeyError as exc:
        raise UnsupportedNativeProviderError(
            f'native-memory provider {kind!r} is not supported'
        ) from exc


def provider_for_consent_key(consent_key: str) -> NativeMemoryProvider:
    matches = [
        provider
        for provider in NATIVE_MEMORY_PROVIDERS
        if provider.owns_consent_key(consent_key)
    ]
    if len(matches) != 1:
        raise UnsupportedNativeProviderError(
            f'native-memory consent key {consent_key!r} has no unique provider'
        )
    return matches[0]


def validate_provider_identity(kind: str, consent_key: str) -> NativeMemoryProvider:
    provider = provider_for_kind(kind)
    if not provider.owns_consent_key(consent_key):
        raise UnsupportedNativeProviderError(
            f'native-memory kind {kind!r} does not own {consent_key!r}'
        )
    return provider


__all__ = [
    'NATIVE_MEMORY_PROVIDERS',
    'SOURCE_CLAUDE',
    'SOURCE_CODEX',
    'NativeMemoryProvider',
    'UnsupportedNativeProviderError',
    'provider_for_consent_key',
    'provider_for_kind',
    'validate_provider_identity',
]
