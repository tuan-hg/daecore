"""Pure file eligibility, code tokens and exact written-name matching."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import PurePosixPath

from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES
from daecore.named_references import LONG_FLAG_PATTERN
from daecore.text_decoding import BOM_ENCODINGS, decode_text

MAX_CODE_BYTES = 1024 * 1024
CODE_SUFFIXES = frozenset({
    '.py', '.pyi', '.pyx', '.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts',
    '.c', '.h', '.cc', '.cpp', '.cxx', '.hpp', '.hxx', '.cs', '.fs', '.fsx', '.vb',
    '.go', '.rs', '.java', '.kt', '.kts', '.scala', '.sc', '.swift', '.m', '.mm',
    '.rb', '.php', '.pl', '.pm', '.lua', '.r', '.jl', '.ex', '.exs', '.erl', '.hrl',
    '.hs', '.lhs', '.clj', '.cljs', '.cljc', '.edn', '.dart', '.vue', '.svelte',
    '.sh', '.bash', '.zsh', '.fish', '.ps1', '.psm1', '.psd1', '.bat', '.cmd',
    '.toml', '.yaml', '.yml', '.ini', '.cfg', '.conf', '.properties', '.env',
    '.xml', '.xsd', '.css', '.scss', '.sass', '.less', '.graphql', '.gql',
    '.proto', '.hcl', '.tf', '.tfvars', '.nix', '.cmake', '.gradle', '.sbt',
    '.csproj', '.fsproj', '.vbproj', '.vcxproj', '.sln',
})
CODE_FILENAMES = frozenset({'Makefile', 'makefile', 'Dockerfile', 'Containerfile', 'Justfile',
                           'Rakefile', 'Gemfile', 'Procfile', 'Vagrantfile', 'Jenkinsfile'})
_WORD = re.compile(r'\w+(?:\.\w+)*')
_FLAG = re.compile(LONG_FLAG_PATTERN)
# A string escape such as \n or \t ends the word before a name, though its letter is a word character.
_ESCAPE = re.compile(r'\\[abfnrtv]')
_TEXT_CONTROLS = frozenset({9, 10, 12, 13})


def code_file(path: str) -> bool:
    """Code/configuration content may supply tokens; documents and data may not."""
    name = PurePosixPath(path).name
    suffix = PurePosixPath(name).suffix.lower()
    if suffix in PARSER_DOCUMENT_SUFFIXES or suffix == '.sql':
        return False
    return name in CODE_FILENAMES or name.startswith('.env.') or suffix in CODE_SUFFIXES or name == '.env'


def code_tokens(data: bytes) -> tuple[str, ...] | None:
    """Whole-word tokens from UTF-8 or BOM-marked Unicode, else unknown bytes."""
    if len(data) > MAX_CODE_BYTES:
        raise ValueError('code input exceeds its byte limit')
    decoded = decode_text(data)
    # A damaged word cannot witness a missing name. Keep the whole file unknown.
    if decoded.replaced_count:
        return None
    text = decoded.text
    if any(ord(character) < 32 and ord(character) not in _TEXT_CONTROLS for character in text):
        return None
    tokens = set(_WORD.findall(text)) | set(_FLAG.findall(text))
    # The words an escape joins are kept too, so a name that matched before still does.
    unescaped = _ESCAPE.sub(' ', text)
    if unescaped != text:
        tokens |= set(_WORD.findall(unescaped)) | set(_FLAG.findall(unescaped))
    return tuple(sorted(tokens))


def matching_policy_digest() -> str:
    """Content identity for the actual eligibility/tokenization recipe."""
    material = (sorted(CODE_SUFFIXES), sorted(CODE_FILENAMES), sorted(PARSER_DOCUMENT_SUFFIXES), MAX_CODE_BYTES,
                tuple((bom.hex(), encoding) for bom, encoding in BOM_ENCODINGS), 'utf-8', 'unknown-on-replacement',
                sorted(_TEXT_CONTROLS), '.env.', '.sql',
                _WORD.pattern, _FLAG.pattern, _ESCAPE.pattern)
    return hashlib.sha256(json.dumps(material, separators=(',', ':')).encode()).hexdigest()


# Every published recipe, oldest first, with whether it finds every name the one before it found (None for the
# first, which has no recorded predecessor). A recipe change adds a row: name history compares the recipes its
# rows were checked under through this table, and a test fails while the current recipe is missing from it.
RECIPE_HISTORY = (
    # Before 2026-11-13.
    ('7d10894c2931b3b6f7e0757827ef71de4ead903fb64411fbcd1321a3bb37415c', None),
    # 2026-11-13: a name written right after a string escape such as \n is found too, and every earlier
    # token is kept.
    ('6d4210a28b7b24a596a230dc85fab147398dece374052e2c4f2a1ab70652fde0', True),
    # Shared text decoding still requires an exact observation and keeps every earlier token.
    ('0ecddf2dffc67b58ac2aaa6f65da9349dd7293bbba73bf18e6e77985851ebc75', True),
)


def recipe_expands(earlier: str, current: str) -> bool:
    """Whether ``current``'s rules find every code name and flag ``earlier``'s rules found.

    Equal recipes do. Otherwise both must be published, ``current`` later, and every step between them must
    only find more. An unknown recipe, such as one a newer release wrote before a rollback, may find less.
    """
    if earlier == current:
        return True
    order = [digest for digest, _expands in RECIPE_HISTORY]
    if earlier not in order or current not in order:
        return False
    start, end = order.index(earlier), order.index(current)
    return start < end and all(expands for _digest, expands in RECIPE_HISTORY[start + 1:end + 1])


def hidden_name_possible(reference, logical: str, physical: str, *, is_dir: bool) -> bool:
    """Whether an unvisited entry could contain a reference, without reading it.

    A pruned directory can contain any name regardless of its suffix. A
    relative inventory path cannot disprove an absolute reference's unknown
    root prefix, so compare only the overlapping trailing components.
    """
    if reference is None or is_dir:
        return True
    if reference.kinds & {'identifier', 'flag'} and code_file(physical):
        return True
    for path in (logical, physical):
        parts = PurePosixPath(path).parts
        if 'filename' in reference.kinds and parts and reference.value == parts[-1]:
            return True
        if 'path' in reference.kinds:
            named = PurePosixPath(reference.value).parts
            size = min(len(parts), len(named))
            if size and parts[-size:] == named[-size:]:
                return True
    return False


class NameMatcher:
    """Match a frozen set of candidates without rereading source bytes.

    Path components and identifier words retain case. Qualified code tokens
    supply only complete contiguous word sequences; `worker` cannot match
    `worker_count`, and flags retain their whole option spelling.
    """

    def __init__(self, references):
        self._references = {}
        self._filenames = set()
        self._paths: dict = {}
        self._identifiers: dict[int, set[str]] = {}
        self._flags = set()
        for reference in references:
            # Most spellings have just one interpretation across all memories.
            variants = self._references.get(reference.value, ())
            if reference not in variants:
                self._references[reference.value] = (*variants, reference)
            for kind in reference.kinds:
                if kind == 'filename':
                    self._filenames.add(reference.value)
                elif kind == 'path':
                    node = self._paths
                    for part in reversed(PurePosixPath(reference.value).parts):
                        node = node.setdefault(part, {})
                    node[None] = reference.value
                elif kind == 'identifier':
                    self._identifiers.setdefault(reference.value.count('.') + 1, set()).add(reference.value)
                elif kind == 'flag':
                    self._flags.add(reference.value)

    def in_file(self, path: str, tokens=()) -> frozenset[str]:
        """Names witnessed by one eligible absolute or workspace-relative path."""
        return frozenset(reference.value for reference in self.matching_references(path, tokens))

    def matching_references(self, path: str, tokens=()):
        """Keep distinct interpretations of the same spelling across memories.

        A filename-only mention must not inherit the proof of a code-only
        mention elsewhere. Within one memory extraction already groups the
        interpretations of each distinct spelling.
        """
        parts = PurePosixPath(path.replace('\\', '/')).parts
        found = {parts[-1]: {'filename'}} if parts and parts[-1] in self._filenames else {}
        node = self._paths
        for part in reversed(parts):
            node = node.get(part)
            if node is None:
                break
            if None in node:
                found.setdefault(node[None], set()).add('path')
        for token in tokens:
            if token.startswith('--'):
                if token in self._flags:
                    found.setdefault(token, set()).add('flag')
                continue
            words = token.split('.')
            for size, candidates in self._identifiers.items():
                for start in range(len(words) - size + 1):
                    value = '.'.join(words[start:start + size])
                    if value in candidates:
                        found.setdefault(value, set()).add('identifier')
        return frozenset(reference for value, kinds in found.items() for reference in self._references[value]
                         if kinds & reference.kinds)


__all__ = ['MAX_CODE_BYTES', 'CODE_SUFFIXES', 'CODE_FILENAMES', 'code_file', 'code_tokens',
           'matching_policy_digest', 'RECIPE_HISTORY', 'recipe_expands', 'hidden_name_possible', 'NameMatcher']
