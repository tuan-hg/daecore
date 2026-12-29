"""The files a memory's text names, whether or not they still exist.

A missing one means something only after a check has seen it. These names
deliberately differ from navigable document links.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import Literal

from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES

NameKind = Literal['path', 'filename']

# A bare dotted name is a file only with one of these endings: without one it is nearly always code, such as os.replace.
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
    '.enc', '.patch', '.sha256', '.tmpl', '.typed',
})
_FILE_NAMES = frozenset({'Makefile', 'makefile', 'Dockerfile', 'Containerfile', 'Justfile', 'Rakefile',
                        'Gemfile', 'Procfile', 'Vagrantfile', 'Jenkinsfile', 'LICENSE', 'README'})


@lru_cache(maxsize=4)
def _shared_kinds(kinds: frozenset[NameKind]) -> frozenset[NameKind]:
    """Shared by extracted and stored references."""
    return kinds


@dataclass(frozen=True, slots=True)
class NamedReference:
    """One distinct spelling and how it names a file: ./config.toml and config.toml are one name of both kinds."""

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
# Code that can look like a file: configs[0].env is an attribute, not a file named .env.
_CODE = (_CALL, _INDEX, _ATTRIBUTE)
_FILE = re.compile(r'(?:[^/\\\s]+\.[A-Za-z][A-Za-z0-9_]{0,15}|\.[A-Za-z][A-Za-z0-9_-]*)\Z')
_FLAG = re.compile(r'(?<![\w-])--[A-Za-z0-9_](?:[A-Za-z0-9_.-]*[A-Za-z0-9_-])?(?![\w-]|\.[A-Za-z0-9_])')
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
_LINK = re.compile(r'[^/\\]*\]\((.*)\)')
_LINE = re.compile(r'(?::\d+(?::\d+)?(?:-\d+(?::\d+)?)?|#L?\d+(?:C\d+)?(?:-L?\d+)?)\Z')
_PATH_REJECT = re.compile(r'[\x00-\x1f*?<>|"\'`=,;]|://')
# A test selector such as tests/test_x.py::TestCase::test_case[param] points into the file before it.
_SELECTOR = re.compile(rf'(?P<file>[^\s`<>"\',;=:()\[\]]+)(?P<selector>(?:::{_IDENTIFIER_PART})+(?:\[[^\]\s]*\])?)'
                       r'(?![\w/\\:\[-]|\.\S)')
# A fenced code block, from its opening fence to its closing one or the end of the text. A backtick
# fence's opening line holds no other backtick, so a one-line ```code``` span is not one.
_FENCE = re.compile(r'^[ \t]*(?:>[ \t]?)*(?P<fence>`{3,}(?=[^`\n]*$)|~{3,}).*?'
                    r'(?:^[ \t]*(?:>[ \t]?)*(?P=fence)[`~]*[ \t]*$|\Z)', re.MULTILINE | re.DOTALL)


def _known_file(value: str) -> bool:
    # Asked of every word: a path is taken apart only for one with a dot.
    return value in _FILE_NAMES or '.' in value and PurePosixPath(value).suffix.lower() in _FILE_SUFFIXES


def _selectors(value: str) -> list[tuple[int, int]]:
    """The spans of test selectors that follow a file name. The file is the reference; a selector's
    names and parameters are not, and text that cannot be a selector stays part of its path."""
    return [match.span('selector') for match in _SELECTOR.finditer(value)
            if _known_file(match.group('file').replace('\\', '/').rsplit('/', 1)[-1])]


def _is_code(value: str) -> bool:
    # Code syntax wins over a suffix such as .env, but a path can hold brackets.
    return '/' not in value and '\\' not in value and any(pattern.search(value) for pattern in _CODE)


def _starts_spaced_path(value: str) -> bool:
    """Whether a path begins before the first space, in a file name the space leaves unfinished. A complete
    first file name or an option means that separate arguments follow."""
    first = value.split()[0].replace('\\', '/')
    if '/' not in first or _FLAG.search(value):
        return False
    return not _known_file(first) and not _FILE.fullmatch(first.rsplit('/', 1)[-1])


def _literal_span(value: str, *, explicit: bool) -> bool:
    """Whether original text, never text a mask changed, is one literal: a single token, a quoted argument or
    a path with spaces. Other spaces separate the tokens of an expression or a command."""
    if not value or value != value.strip() or _PATH_REJECT.search(value):
        return False
    if explicit:
        return True
    return not _is_code(value) and (len(value.split()) == 1 or _starts_spaced_path(value))


def _balanced(value: str) -> str:
    """Drop brackets around the whole value, then any at either end that lack a partner."""
    while value.startswith('(') and value.endswith(')'):
        value = value[1:-1]
    while value.startswith('(') and value.count('(') > value.count(')'):
        value = value[1:]
    while value.endswith(')') and value.count(')') > value.count('('):
        value = value[:-1]
    return value


def _unwrapped(value: str, *, prose: bool) -> str:
    """Drop the punctuation, link syntax and brackets around an unquoted path."""
    value = value.rstrip('.!')
    # In prose, one colon after a path introduces what follows: "see src/x.py: it...". Code and a link
    # target written in angle brackets keep it, since a file name can hold one, and a run of colons belongs
    # to a test selector. A colon before a line number goes with the number.
    if prose and value.endswith(':') and not value.endswith('::'):
        value = value[:-1]
    link = _LINK.fullmatch(value)
    return _balanced(value if link is None else link.group(1))


def _whole_file(value: str) -> str:
    """Drop a line number, an anchor or a test selector, which point into the file."""
    value = _LINE.sub('', value).partition('#')[0].replace('\\', '/')
    selectors = _selectors(value)
    return value[:selectors[-1][0]] if selectors and selectors[-1][1] == len(value) else value


def _reads_as_path(value: str) -> bool:
    """Whether unquoted text with a slash is a path. A slash list is prose, unless its final component names a
    file or a drive or relative marker identifies a path."""
    if value.startswith(('./', '../', '/')) or re.match(r'[A-Za-z]:/', value):
        return True
    basename = value.rsplit('/', 1)[-1]
    return _known_file(basename) or _FILE.fullmatch(basename) is not None


def _path(value: str, *, quoted: bool, prose: bool = False) -> str | None:
    value = _whole_file(value if quoted else _unwrapped(value, prose=prose))
    if '/' not in value or value.endswith('/') or _PATH_REJECT.search(value):
        return None
    return PurePosixPath(value).as_posix() if quoted or _reads_as_path(value) else None


def _mask(text: str, spans) -> str:
    parts, start = [], 0
    for left, right in spans:
        parts.extend((text[start:left], ' ' * (right - left)))
        start = right
    parts.append(text[start:])
    return ''.join(parts)


def _blank(value: str, pattern, group: int = 0) -> str:
    return _mask(value, [match.span(group) for match in pattern.finditer(value)])


def _blank_globs_and_selectors(value: str) -> str:
    """Leave out patterns such as *.py, which name no one file, and what a test selector adds to its file."""
    if '*' in value or '?' in value:
        value = _mask(value, [match.span() for match in _PATH_TOKEN.finditer(value)
                              if any(char in match.group() for char in '*?') and any(char in match.group() for char in './\\')])
    return _mask(value, _selectors(value))


class _Files:
    """Collect the files one text names. Only spans of the original text become names, never spaces a mask put in."""

    def __init__(self) -> None:
        self.found: dict[str, set[NameKind]] = {}

    def _add(self, value: str, kind: NameKind) -> None:
        self.found.setdefault(value, set()).add(kind)

    def inline(self, value: str, *, explicit: bool = False) -> None:
        """Read inline code: one literal as a whole, otherwise an expression. ``explicit`` marks a quoted argument."""
        if _literal_span(value, explicit=explicit) and self._literal(value):
            return
        if not explicit:
            for match in _STRING.finditer(value):
                self.inline(match.group(2), explicit=True)
            value = _blank(value, _STRING)
        value = _blank_globs_and_selectors(value)
        for pattern in _CODE:
            value = _blank(value, pattern, 1)
        self._tokens(value, prose=False)

    def text(self, value: str, *, prose: bool) -> None:
        """Read text outside inline code: prose, or a fenced block."""
        self._tokens(_blank_globs_and_selectors(value), prose=prose)

    def _literal(self, value: str) -> bool:
        """Whether a literal is read whole: as a file, or as code, which names none."""
        path = _path(value, quoted=True)
        if path is not None:
            self._add(path, 'path')
            return True
        if _known_file(value):
            self._add(value, 'filename')
            return True
        return _IDENTIFIER.fullmatch(value.removesuffix('()')) is not None

    def _tokens(self, value: str, *, prose: bool) -> None:
        value = _blank(self._paths(value, prose=prose), _FLAG)
        for match in _HIDDEN_FILE.finditer(value):
            self._add(match.group(), 'filename')
        for match in _WORD.finditer(_blank(value, _HIDDEN_FILE)):
            name = match.group()
            if _known_file(name) or _FILE.fullmatch(name) and not _IDENTIFIER.fullmatch(name):
                self._add(name, 'filename')

    def _paths(self, value: str, *, prose: bool) -> str:
        """Read the paths and blank every token holding a slash, so a rejected slash list yields no shorter name."""
        spans = []
        for match in _PATH_TOKEN.finditer(value):
            if '/' not in match.group() and '\\' not in match.group():
                continue
            angled = value[match.start() - 1:match.start()] == '<' and value[match.end():match.end() + 1] == '>'
            path = _path(match.group(), quoted=False, prose=prose and not angled)
            if path is not None:
                self._add(path, 'path')
            spans.append(match.span())
        return _mask(value, spans)


def extract_names(text: str) -> tuple[NamedReference, ...]:
    """The files a text names, each once by its normalized spelling and in its case. No project is looked at."""
    if not isinstance(text, str):
        raise TypeError('name extraction requires memory text')
    files = _Files()
    clean = _blank(text, _EXPLICIT_ADDRESS)
    for match in _INLINE.finditer(clean):
        files.inline(match.group(2))
    prose = _blank(_blank(clean, _INLINE), _BARE_ADDRESS)
    fences = [match.span() for match in _FENCE.finditer(clean)]
    for left, right in fences:
        files.text(prose[left:right], prose=False)
    files.text(_mask(prose, fences), prose=True)
    return tuple(NamedReference(value, frozenset(kinds)) for value, kinds in sorted(files.found.items()))


__all__ = ['NameKind', 'NamedReference', 'extract_names']
