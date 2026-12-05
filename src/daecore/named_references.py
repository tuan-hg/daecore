"""Exact names written in memory, independent of whether they still exist.

Extraction supplies candidates only. A missing name is meaningful only after
workspace observations establish its presence and later comparable absence.
Paths and code names deliberately differ from navigable document links.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Literal

from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES
from daecore.evidence_identity import classify

NameKind = Literal['path', 'filename', 'identifier', 'flag']

# A recognized file suffix must not become "present" merely because code
# still mentions the removed file. Unknown dotted names stay ambiguous.
_FILE_SUFFIXES = frozenset(PARSER_DOCUMENT_SUFFIXES) | frozenset({
    '.py', '.pyi', '.pyx', '.js', '.jsx', '.mjs', '.cjs', '.ts', '.tsx', '.mts', '.cts',
    '.c', '.h', '.cc', '.cpp', '.cxx', '.hpp', '.hxx', '.cs', '.fs', '.fsx', '.vb',
    '.go', '.rs', '.java', '.kt', '.kts', '.scala', '.sc', '.swift', '.m', '.mm',
    '.rb', '.php', '.pl', '.pm', '.lua', '.r', '.jl', '.ex', '.exs', '.erl', '.hrl',
    '.hs', '.lhs', '.clj', '.cljs', '.cljc', '.edn', '.dart', '.vue', '.svelte',
    '.sh', '.bash', '.zsh', '.fish', '.ps1', '.psm1', '.psd1', '.bat', '.cmd',
    '.toml', '.yaml', '.yml', '.ini', '.cfg', '.conf', '.properties', '.env', '.lock',
    '.xml', '.xsd', '.css', '.scss', '.sass', '.less', '.sql', '.graphql', '.gql',
    '.proto', '.hcl', '.tf', '.tfvars', '.nix', '.cmake', '.gradle', '.sbt',
    '.csproj', '.fsproj', '.vbproj', '.vcxproj', '.sln', '.onnx', '.bin', '.dll',
    '.exe', '.so', '.dylib', '.lib', '.zip', '.7z', '.tar', '.gz', '.png', '.jpg', '.svg',
})
_FILE_NAMES = frozenset({'Makefile', 'makefile', 'Dockerfile', 'Containerfile', 'Justfile', 'Rakefile',
                        'Gemfile', 'Procfile', 'Vagrantfile', 'Jenkinsfile', 'LICENSE', 'README'})


@lru_cache(maxsize=16)
def _shared_kinds(kinds: frozenset[NameKind]) -> frozenset[NameKind]:
    """Four kinds allow only sixteen sets, shared by extracted and stored references."""
    return kinds


@dataclass(frozen=True, slots=True)
class NamedReference:
    """One distinct spelling and the interpretations under which it may exist."""

    value: str
    kinds: frozenset[NameKind]

    def __post_init__(self):
        object.__setattr__(self, 'kinds', _shared_kinds(self.kinds))


_IDENTIFIER_PART = r'(?:[^\W\d]|_)\w*'
_QUALIFIED = rf'{_IDENTIFIER_PART}(?:\.{_IDENTIFIER_PART})*'
_IDENTIFIER = re.compile(rf'{_QUALIFIED}\Z')
_CALL = re.compile(rf'(?<![\w/\\])({_QUALIFIED})\(')
_INDEX = re.compile(rf'(?<![\w/\\])({_QUALIFIED})\[')
_ATTRIBUTE = re.compile(rf'(?<=[)\]}}])\.({_QUALIFIED})')
_CODE_REFERENCES = (_CALL, _INDEX, _ATTRIBUTE)
_FILE = re.compile(r'(?:[^/\\\s]+\.[A-Za-z][A-Za-z0-9_]{0,15}|\.[A-Za-z][A-Za-z0-9_-]*)\Z')
LONG_FLAG_PATTERN = r'(?<![\w-])--[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_-])?(?![\w-]|\.[A-Za-z0-9_])'
_FLAG = re.compile(LONG_FLAG_PATTERN)
_WORD = re.compile(r'(?<![\w/\\@.-])\w[\w-]*(?:\.\w[\w-]*)*(?![\w/\\@-])')
_HIDDEN_FILE = re.compile(r'(?<![\w./\\])\.[A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z0-9_-]+)*(?![\w/\\])')
# Consume a whole path-bearing token before classifying it. A glob or a
# complex path must not turn into a different, shorter file name.
_PATH_TOKEN = re.compile(r'[^\s`<>"\',;=]+')
_INLINE = re.compile(r'(?<!`)(`+)([^`\n]+)\1(?!`)')
_STRING = re.compile(r'(["\'])([^"\'\n]+)\1')
_EXPLICIT_ADDRESS = re.compile(
    r'(?:[A-Za-z][A-Za-z0-9+.-]*://|www\.)[^\s<>\[\]"\'`]+'
    r'|(?<![\w/\\@.])[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', re.IGNORECASE,
)
_BARE_ADDRESS = re.compile(
    r'(?<![\w/\\@.])(?:[A-Za-z0-9-]+\.)+(?:com|org|net|io|dev|app|ai|co|edu|gov|test|invalid)'
    r'(?![\w.])(?:/[^\s<>\[\]"\'`]*)?', re.IGNORECASE,
)
_LINE = re.compile(r'(?::\d+(?::\d+)?(?:-\d+(?::\d+)?)?|#L?\d+(?:C\d+)?(?:-L?\d+)?)\Z')
_PATH_REJECT = re.compile(r'[\x00-\x1f*?<>|"\'`=,;]|://')
# Capitals with a plural s, such as WARNs or RFCs: prose, unless written as code.
_ACRONYM_PLURAL = re.compile(r'[A-Z]{2,}s\Z')
# A test selector such as tests/test_x.py::TestCase::test_case[param] points into the file before it.
_SELECTOR = re.compile(rf'(?P<file>[^\s`<>"\',;=:()\[\]]+)(?P<selector>(?:::{_IDENTIFIER_PART})+(?:\[[^\]\s]*\])?)'
                       r'(?![\w/\\:\[-]|\.\S)')
# A fenced code block, from its opening fence to its closing one or the end of the text. A backtick
# fence's opening line holds no other backtick, so a one-line ```code``` span is not one.
_FENCE = re.compile(r'^[ \t]*(?:>[ \t]?)*(?P<fence>`{3,}(?=[^`\n]*$)|~{3,}).*?'
                    r'(?:^[ \t]*(?:>[ \t]?)*(?P=fence)[`~]*[ \t]*$|\Z)', re.MULTILINE | re.DOTALL)


def _code_name(value: str) -> bool:
    """A standalone spelling Daecore's record-id grammar accepts is an evidence address, not code."""
    return classify(value) is None


def _code_shaped(value: str) -> bool:
    return (any(character.isalpha() for character in value) and ('_' in value or '.' in value or
            any(left.islower() and right.isupper() for left, right in zip(value, value[1:], strict=False)) or
            re.search(r'[A-Z]{2,}[A-Z][a-z]', value) is not None))


def _known_file(value: str) -> bool:
    return value in _FILE_NAMES or PurePosixPath(value).suffix.lower() in _FILE_SUFFIXES


def _selectors(value: str) -> list[tuple[int, int]]:
    """The spans of test selectors that follow a file name. The file is the reference; a selector's
    names and parameters are not, and text that cannot be a selector stays part of its path."""
    return [match.span('selector') for match in _SELECTOR.finditer(value)
            if _known_file(match.group('file').replace('\\', '/').rsplit('/', 1)[-1])]


def _literal_span(value: str, *, explicit: bool) -> bool:
    """Choose a literal only from original text, never from a masked expression.

    A single code token or quoted argument is literal. A path beginning
    before its first space may contain spaces in its unfinished filename;
    otherwise whitespace separates expression/command tokens. A complete
    first filename or an option/operator prevents swallowing later arguments.
    """
    if not value or value != value.strip() or _PATH_REJECT.search(value):
        return False
    # Code syntax wins over a suffix such as .env. Explicit string literals
    # and slash-qualified paths can still name files containing brackets.
    if not explicit and '/' not in value and '\\' not in value and any(pattern.search(value) for pattern in _CODE_REFERENCES):
        return False
    words = value.split()
    if explicit or len(words) == 1:
        return True
    first = words[0].replace('\\', '/')
    return ('/' in first and not _FLAG.search(value) and not _known_file(first)
            and not _FILE.fullmatch(first.rsplit('/', 1)[-1]))


def _path(value: str, *, quoted: bool, prose: bool = False) -> str | None:
    if not quoted:
        value = value.rstrip('.!')
        # In prose, one colon after a path introduces what follows: "see src/x.py: it...". Code and a link
        # target written in angle brackets keep it, since a file name can hold one, and a run of colons belongs
        # to a test selector. A colon before a line number goes with the number.
        if prose and value.endswith(':') and not value.endswith('::'):
            value = value[:-1]
        link = re.fullmatch(r'[^/\\]*\]\((.*)\)', value)
        if link is not None:
            value = link.group(1)
        while value.startswith('(') and value.endswith(')'):
            value = value[1:-1]
        while value.startswith('(') and value.count('(') > value.count(')'):
            value = value[1:]
        while value.endswith(')') and value.count(')') > value.count('('):
            value = value[:-1]
    value = _LINE.sub('', value).partition('#')[0].replace('\\', '/')
    selectors = _selectors(value)
    if selectors and selectors[-1][1] == len(value):
        value = value[:selectors[-1][0]]
    if '/' not in value or value.endswith('/') or _PATH_REJECT.search(value):
        return None
    # An unquoted slash list is prose, unless its final component names a
    # file or a drive/relative marker explicitly identifies a path.
    anchored = value.startswith(('./', '../', '/')) or re.match(r'[A-Za-z]:/', value) is not None
    basename = value.rsplit('/', 1)[-1]
    if not quoted and not anchored and not (_known_file(basename) or _FILE.fullmatch(basename)):
        return None
    return PurePosixPath(value).as_posix()


def _mask(text: str, spans) -> str:
    parts, start = [], 0
    for left, right in spans:
        parts.extend((text[start:left], ' ' * (right - left)))
        start = right
    parts.append(text[start:])
    return ''.join(parts)


def extract_names(text: str) -> tuple[NamedReference, ...]:
    """Extract case-sensitive candidates, deduplicated by normalized spelling.

    Plain identifiers require inline code. Unquoted code names need an
    underscore, dotted qualification or internal capital. Known filenames
    name files; other dotted spellings can name a file or code, with either
    interpretation counting as present.
    No workspace access, inference or truncation occurs here.
    """
    if not isinstance(text, str):
        raise TypeError('name extraction requires memory text')
    found: dict[str, set[NameKind]] = {}

    def add(value, *kinds):
        found.setdefault(value, set()).update(kinds)

    def code(name: str, *, prose: bool) -> bool:
        """Whether a code-shaped spelling names code: not a standalone record id, nor in plain prose a
        plural of capitals such as WARNs, unless the text calls or indexes it somewhere."""
        return name in code_uses or (_code_name(name) and not (prose and _ACRONYM_PLURAL.fullmatch(name)))

    def fragment(value: str, *, quoted=False, literal=False, fenced=False):
        if quoted and _literal_span(value, explicit=literal):
            path = _path(value, quoted=True)
            if path is not None:
                add(path, 'path')
                return
            identifier = value[:-2] if value.endswith('()') else value
            if _known_file(value) and not _PATH_REJECT.search(value):
                add(value, 'filename')
                return
            if _IDENTIFIER.fullmatch(identifier):
                if identifier != value or code(identifier, prose=False):
                    add(identifier, 'identifier')
                    if '.' in identifier and identifier == value:
                        add(identifier, 'filename')
                return
        # Everything below is expression parsing: only original token spans
        # can become names, so spaces inserted by masks are never stored.
        if quoted and not literal:
            strings = list(_STRING.finditer(value))
            for match in strings:
                fragment(match.group(2), quoted=True, literal=True)
            value = _mask(value, [match.span() for match in strings])
        tokens = list(_PATH_TOKEN.finditer(value))
        globs = [match.span() for match in tokens
                 if any(char in match.group() for char in '*?') and any(char in match.group() for char in './\\')]
        value = _mask(value, globs)
        value = _mask(value, _selectors(value))
        if quoted:
            for pattern in _CODE_REFERENCES:
                identifiers = list(pattern.finditer(value))
                for match in identifiers:
                    add(match.group(1), 'identifier')
                value = _mask(value, [match.span(1) for match in identifiers])
        spans = []
        for match in _PATH_TOKEN.finditer(value):
            if '/' not in match.group() and '\\' not in match.group():
                continue
            angled = value[match.start() - 1:match.start()] == '<' and value[match.end():match.end() + 1] == '>'
            path = _path(match.group(), quoted=False, prose=not (quoted or fenced or angled))
            if path is not None:
                add(path, 'path')
            # Do not turn a rejected slash list into a component name.
            spans.append(match.span())
        remaining = _mask(value, spans)
        flags = list(_FLAG.finditer(remaining))
        for match in flags:
            add(match.group(), 'flag')
        remaining = _mask(remaining, [match.span() for match in flags])
        hidden = list(_HIDDEN_FILE.finditer(remaining))
        for match in hidden:
            add(match.group(), 'filename')
        remaining = _mask(remaining, [match.span() for match in hidden])
        for match in _WORD.finditer(remaining):
            name = match.group()
            if _known_file(name):
                add(name, 'filename')
                continue
            if _FILE.fullmatch(name):
                add(name, 'filename')
            if _IDENTIFIER.fullmatch(name) and _code_shaped(name) and code(name, prose=not (quoted or fenced)):
                add(name, 'identifier')

    clean = _mask(text, [match.span() for match in _EXPLICIT_ADDRESS.finditer(text)])
    code_uses = {match.group(1) for pattern in (_CALL, _INDEX) for match in pattern.finditer(clean)}
    inline = list(_INLINE.finditer(clean))
    for match in inline:
        fragment(match.group(2), quoted=True)
    prose = _mask(clean, [match.span() for match in inline])
    prose = _mask(prose, [match.span() for match in _BARE_ADDRESS.finditer(prose)])
    fences = [match.span() for match in _FENCE.finditer(clean)]
    for left, right in fences:
        fragment(prose[left:right], fenced=True)
    fragment(_mask(prose, fences))
    return tuple(NamedReference(value, frozenset(kinds)) for value, kinds in sorted(found.items()))


__all__ = ['NameKind', 'NamedReference', 'LONG_FLAG_PATTERN', 'extract_names']
