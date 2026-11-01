"""Pure file eligibility, code tokens and exact written-name matching."""
from __future__ import annotations

import hashlib
import json
import re
from codecs import BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
from pathlib import PurePosixPath

from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES
from daecore.named_references import LONG_FLAG_PATTERN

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
_BOM_ENCODINGS = ((BOM_UTF32_BE, 'utf-32'), (BOM_UTF32_LE, 'utf-32'),
                  (BOM_UTF16_BE, 'utf-16'), (BOM_UTF16_LE, 'utf-16'))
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
    encoding = next((encoding for bom, encoding in _BOM_ENCODINGS if data.startswith(bom)), 'utf-8-sig')
    try:
        text = data.decode(encoding)
    except UnicodeError:
        return None
    if any(ord(character) < 32 and ord(character) not in _TEXT_CONTROLS for character in text):
        return None
    return tuple(sorted(set(_WORD.findall(text)) | set(_FLAG.findall(text))))


def matching_policy_digest() -> str:
    """Content identity for the actual eligibility/tokenization recipe."""
    material = (sorted(CODE_SUFFIXES), sorted(CODE_FILENAMES), sorted(PARSER_DOCUMENT_SUFFIXES), MAX_CODE_BYTES,
                tuple((bom.hex(), encoding) for bom, encoding in _BOM_ENCODINGS), 'utf-8-sig',
                sorted(_TEXT_CONTROLS), '.env.', '.sql',
                _WORD.pattern, _FLAG.pattern)
    return hashlib.sha256(json.dumps(material, separators=(',', ':')).encode()).hexdigest()


class NameMatcher:
    """Match a frozen set of candidates without rereading source bytes.

    Path components and identifier words retain case. Qualified code tokens
    supply only complete contiguous word sequences; `worker` cannot match
    `worker_count`, and flags retain their whole option spelling.
    """

    def __init__(self, references):
        self._filenames = set()
        self._paths: dict = {}
        self._identifiers: dict[int, set[str]] = {}
        self._flags = set()
        for reference in references:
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
        parts = PurePosixPath(path.replace('\\', '/')).parts
        found = {parts[-1]} & self._filenames if parts else set()
        node = self._paths
        for part in reversed(parts):
            node = node.get(part)
            if node is None:
                break
            if None in node:
                found.add(node[None])
        for token in tokens:
            if token.startswith('--'):
                if token in self._flags:
                    found.add(token)
                continue
            words = token.split('.')
            for size, candidates in self._identifiers.items():
                for start in range(len(words) - size + 1):
                    value = '.'.join(words[start:start + size])
                    if value in candidates:
                        found.add(value)
        return frozenset(found)


__all__ = ['MAX_CODE_BYTES', 'CODE_SUFFIXES', 'CODE_FILENAMES', 'code_file', 'code_tokens',
           'matching_policy_digest', 'NameMatcher']
