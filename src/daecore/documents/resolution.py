"""Where a written link lands, among the documents its reader may see.

Resolution runs when a link is read. It consults only a ``LinkView``: indexed
documents in the reader's selected workspaces, their outlines, and the
registered workspaces' roots. It never
touches a disk, so text cannot probe whether an
arbitrary path exists, and every ambiguity is judged among visible candidates
only. These rules are part of the resolver contract
(``RESOLVER_CONTRACT_VERSION``); changing them rebuilds derived links, never a
stored citation.

Targets:

- A relative path in a document is relative to that document's folder; a path
  starting with ``/`` is relative to its workspace root. Every path, however it
  is written -- relative, rooted, climbing out of the workspace or absolute --
  belongs to the deepest registered workspace root that holds it, and lands
  only if that workspace is selected.
- A path mention (inline code or prose) may be relative to the document's folder
  or to its workspace root; it names a file only when exactly one of those is a
  visible document. A bare inline-code filename stays in the document's folder;
  without a source folder it names nothing. A section number after an explicit
  link keeps that link's path base.
- Memory and note text has no folder: a path resolves only when exactly one
  selected workspace holds a visible document at that workspace-relative path.
- A folder resolves to its README, else its index file, preferring Markdown.
- A wiki name matches, within the linking document's own folder, a document's
  declared ``name`` and then its file name, ignoring case.
- A web address, a code repository's included, stays external.

Headings, in order: the heading's GitHub anchor, including numbered duplicates
and after dropping GitHub's ``user-content-`` prefix; an explicit anchor; for a
wiki link, the heading text as written; and last the heading-text fallback
(``links.heading_key``), which is labelled ``fallback``. An empty fragment or
``top`` names the whole file. A link into a records document lands on the whole
file. A section number written after a link names the one heading whose title
starts with that number.

Outcomes: a resolved link names a ``doc_`` file or heading and how it matched.
Otherwise it carries one reason: ``not available here`` (no such visible
document or heading, whatever the cause), ``ambiguous``, or ``web address``.
Explicit links and qualified paths count even when unresolved. A completed
file inventory can establish an outside path, without turning it into a graph
item. Before completion an unknown path remains unresolved. Bare filenames
without a source folder and unqualified prose remain ordinary text.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, Protocol
from urllib.parse import unquote

from daecore.document_formats import PARSER_DOCUMENT_SUFFIXES
from daecore.documents.links import (
    PROSE_PATHS_QUALIFIED,
    WrittenLink,
    heading_key,
    join_path,
)
from daecore.documents.outline import OutlineEntry
from daecore.evidence_identity import MINIMUM_LOOKUP_LENGTH, parse_lookup

Reason = Literal['not available here', 'ambiguous', 'web address', 'outside Daecore']
Match = Literal['exact', 'fallback']

# A folder's page: README before index, Markdown before other text.
_FOLDER_PAGES = tuple(
    f'{stem}{suffix}'
    for stem in ('readme', 'index')
    for suffix in ('.md', '.markdown', '.mdx', '.txt', '.rst', '.adoc', '.org')
)


@dataclass(frozen=True, slots=True)
class VisibleDocument:
    """An indexed document the reader may see."""

    id: str
    workspace_id: str
    path: str
    format: str
    declared_name: str | None = None

    @property
    def file_name(self) -> str:
        return self.path.rsplit('/', 1)[-1]


class LinkView(Protocol):
    """What one reader may see. Every method returns visible documents only."""

    def selected(self) -> Sequence[str]:
        """The selected workspaces, in a fixed order."""

    def resolve_id(self, reference: str) -> Resolution:
        """Resolve a written id among eligible evidence, without redirects."""

    def document(self, workspace_id: str, path: str) -> VisibleDocument | None:
        """The visible document at a workspace-relative path."""

    def file_exists(self, workspace_id: str, path: str) -> bool | None:
        """Whether a completed scan found this path; None without a readable scan."""

    def case_matches(self, workspace_id: str, path: str) -> Sequence[VisibleDocument]:
        """Visible documents matching the path apart from letter case."""

    def find_documents(
        self, workspace_id: str, folder: str, kind: str, names: Sequence[str], *, case_insensitive: bool = False,
    ) -> Sequence[VisibleDocument]:
        """At most two visible matches for the first available preferred name."""

    def locate(self, workspace_id: str | None, path: str) -> tuple[str, str] | None:
        """The selected workspace and relative path an absolute path names, or a
        path climbing out of ``workspace_id``'s root; None when no selected
        workspace holds it. Pure path arithmetic over registered roots."""

    def find_headings(self, document: VisibleDocument, kind: str, value: str) -> Sequence[tuple[OutlineEntry, str]]:
        """At most two headings matching a slug, exact title, title key or number."""

    def anchor(self, document: VisibleDocument, name: str) -> tuple[OutlineEntry, str] | None:
        """The first written anchor of this name, including the file root."""


class DocumentPathError(ValueError):
    """A path that names no single indexed document or heading; ``code`` is stable."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def document_path(path: str) -> tuple[str, bool]:
    """The index spelling and whether this path names its own workspace root."""
    import posixpath

    written = path.replace('\\', '/')
    normalized = posixpath.normpath(written)
    # A climb above a drive (Z:/../guide.md) can erase the drive in POSIX
    # normalization. Never retry it as a relative filename in the caller's project.
    absolute = any(value.startswith('/') or value[1:3] == ':/' for value in (written, normalized))
    return normalized, absolute


def document_at_path(view: LinkView, spec: str, workspaces: Sequence[str], *, citing: bool = False) -> str:
    """The indexed document or heading id a path names in ``workspaces``.

    The path is absolute or workspace-relative, a unique suffix or a unique
    filename, optionally with ``#heading``: tried as an exact path, then
    case-insensitively, then as a suffix, then as a filename. A file whose
    own name holds ``#`` is found by its whole path first, so the text after
    ``#`` names a heading only when no such file is indexed. Every tool that
    takes a path reads it here.

    ``citing`` keeps a wrong folder from citing another file of the same name.
    An absolute path then needs the exact indexed spelling inside a workspace,
    and a relative path that names a folder never finds a records file by its
    filename alone: that file is cited without a quote, so nothing else would
    show that it is the wrong one.
    """
    found = _documents_at(view, spec, workspaces, whole=True, citing=citing) if '#' in spec else []
    path, anchor = (spec, '') if found else spec.partition('#')[::2]
    found = found or _documents_at(view, path, workspaces, whole=False, citing=citing)
    if not found:
        raise DocumentPathError('not_indexed', 'No indexed document matches this path in the selected workspaces.')
    if len(found) > 1:
        raise DocumentPathError(
            'ambiguous_name',
            'the path matches several files: ' + ', '.join(document.path for document in found[:3])
            + '; give a longer or absolute path',
        )
    if not anchor:
        return found[0].id
    landed = resolve_fragment(found[0], anchor, view)
    if landed is None or not landed.resolved:
        raise DocumentPathError('not_found', 'the path names a heading its file does not have')
    return landed.target


def _documents_at(view: LinkView, path: str, workspaces: Sequence[str], *, whole: bool,
                  citing: bool) -> list[VisibleDocument]:
    """The indexed documents ``path`` names: its exact spelling, then without case, and unless ``whole``
    asks for that exact file, then as a suffix and as a filename, which ``citing`` limits."""
    import posixpath

    path, absolute = document_path(path)
    if absolute:
        located = view.locate(None, path)
        if located is None:
            return []
        if citing:
            match = view.document(*located)
            return [match] if match is not None else []
        workspace, path = located
        workspaces = (workspace,)
    tiers = [('path', path, False), ('path', fold_path(path), True)]
    if not whole:
        tiers += [('suffix', fold_path(path), True), ('any_file', fold_path(posixpath.basename(path)), True)]
    for kind, value, folded in tiers:
        if found := [document for workspace in workspaces
                     for document in view.find_documents(workspace, '', kind, (value,), case_insensitive=folded)]:
            # A bare filename already matched as a suffix, so a path found only by its filename names a wrong folder.
            if citing and kind == 'any_file' and any(document.format == 'records' for document in found):
                return []
            return found
    return []


@dataclass(frozen=True, slots=True)
class LinkSource:
    """Where the linking text lives: a document, or memory or note text."""

    workspace_id: str | None = None
    path: str | None = None

    @property
    def folder(self) -> str:
        if self.path is None or '/' not in self.path:
            return ''
        return self.path.rsplit('/', 1)[0]


@dataclass(frozen=True, slots=True)
class Resolution:
    """Where one link landed, or the one reason it did not."""

    counted: bool
    target: str | None = None
    document: VisibleDocument | None = None
    heading: OutlineEntry | None = None
    match: Match | None = None
    reason: Reason | None = None
    path_case_fallback: bool = False
    outside: bool = False
    names_pending: bool = False

    @property
    def resolved(self) -> bool:
        return self.target is not None


_UNCOUNTED = Resolution(counted=False)
_UNAVAILABLE = Resolution(counted=True, reason='not available here')
_AMBIGUOUS = Resolution(counted=True, reason='ambiguous')
_WEB_ADDRESS = Resolution(counted=True, reason='web address', outside=True)
_OUTSIDE = Resolution(counted=True, reason='outside Daecore', outside=True)


def _unheld(link: WrittenLink, source: LinkSource, view: LinkView) -> Resolution:
    """Classify a non-held path using the same bases as document resolution."""
    if link.target_kind == 'absolute':
        located = view.locate(None, link.target)
        candidates = (located,) if located is not None else ()
    elif link.target_kind in ('path', 'rooted'):
        workspaces = (source.workspace_id,) if source.workspace_id is not None and source.path is not None else view.selected()
        candidates = tuple((workspace, path) for workspace in workspaces for path in _path_candidates(link, source))
    else:
        return _UNAVAILABLE if link.form == 'explicit' else _UNCOUNTED
    # A bare inline-code name without a source folder has never formed a
    # graph reference; completed name observations answer that separate read.
    if not candidates:
        return _UNAVAILABLE if link.form == 'explicit' else _UNCOUNTED
    present = tuple(view.file_exists(workspace, path) for workspace, path in candidates)
    if any(item is True for item in present):
        return _OUTSIDE
    return replace(_UNAVAILABLE, names_pending=any(item is None for item in present))


def _folder_page(
    view: LinkView, workspace_id: str, folder: str, *, case_insensitive: bool,
) -> tuple[VisibleDocument, ...]:
    return tuple(view.find_documents(workspace_id, folder, 'file', _FOLDER_PAGES, case_insensitive=case_insensitive))


def _at(
    view: LinkView, workspace_id: str, path: str, *, case_insensitive: bool,
) -> tuple[VisibleDocument, ...]:
    """The document a workspace-relative path names: a file, else a folder's page."""
    if path.startswith('../') or path == '..':
        located = view.locate(workspace_id, path)
        return _at(view, *located, case_insensitive=case_insensitive) if located is not None else ()
    if path.endswith('/'):
        return _folder_page(view, workspace_id, '' if path == './' else path[:-1], case_insensitive=case_insensitive)
    if case_insensitive:
        documents = tuple(view.case_matches(workspace_id, path))
    else:
        document = view.document(workspace_id, path)
        documents = (document,) if document is not None else ()
    return documents or _folder_page(view, workspace_id, path, case_insensitive=case_insensitive)


def _unique(documents) -> tuple[VisibleDocument, ...]:
    return tuple({document.id: document for document in documents}.values())


def _wiki(name: str, source: LinkSource, view: LinkView) -> tuple[VisibleDocument, ...]:
    if source.workspace_id is None or source.path is None or '/' in name:
        return ()
    wanted = name.casefold()
    declared = view.find_documents(source.workspace_id, source.folder, 'declared', (wanted,))
    if declared:
        return _unique(declared)
    suffix = '.' + wanted.rsplit('.', 1)[-1] if '.' in wanted else ''
    if suffix in PARSER_DOCUMENT_SUFFIXES:
        return _unique(view.find_documents(source.workspace_id, source.folder, 'file', (wanted,)))
    return _unique(view.find_documents(source.workspace_id, source.folder, 'stem', (wanted,)))


def _path_candidates(link: WrittenLink, source: LinkSource) -> tuple[str, ...]:
    """Use the same path bases for forward resolution and incoming lookup keys."""
    # Normalization removes ./ and name/.., but those were explicit paths.
    local_filename = (
        link.kind == 'code' and link.target_kind == 'path' and '/' not in link.target
        and '/' not in unquote(link.written.partition('#')[0]).replace('\\', '/')
    )
    if source.workspace_id is None or source.path is None:
        if local_filename or link.target.startswith('../') or link.target == '..':
            return ()
        return (link.target,)
    if link.target_kind == 'rooted':
        return (link.target,)
    joined = join_path(source.folder, link.target)
    if link.form == 'explicit' or link.kind == 'section' or local_filename:
        return (joined,)
    return tuple(dict.fromkeys((joined, join_path('', link.target))))


def _documents(
    link: WrittenLink, source: LinkSource, view: LinkView, *, case_insensitive: bool = False,
) -> tuple[VisibleDocument, ...]:
    kind = link.target_kind
    if kind == 'self':
        if source.workspace_id is None or source.path is None:
            return ()
        document = view.document(source.workspace_id, source.path)
        return (document,) if document is not None else ()
    if kind == 'name':
        return _wiki(link.target, source, view)
    if kind == 'absolute':
        located = view.locate(None, link.target)
        return _at(view, *located, case_insensitive=case_insensitive) if located is not None else ()
    paths = _path_candidates(link, source)
    if source.workspace_id is None or source.path is None:
        return _unique(
            document
            for workspace_id in view.selected()
            for path in paths
            for document in _at(view, workspace_id, path, case_insensitive=case_insensitive)
        )
    return _unique(
        document
        for path in paths
        for document in _at(view, source.workspace_id, path, case_insensitive=case_insensitive)
    )


def _heading(document: VisibleDocument, fragment: str, view: LinkView, *, wiki: bool) -> Resolution | None:
    """The heading a fragment names, or None when the document has no such heading."""
    name = fragment.removeprefix('user-content-') or fragment

    def landed(entry: OutlineEntry, entry_id: str, match: Match) -> Resolution:
        return Resolution(True, entry_id, document, entry, match)

    exact = view.find_headings(document, 'slug', name)
    if exact:
        return landed(*exact[0], 'exact')
    anchor = view.anchor(document, name)
    if anchor is not None:
        if anchor[0].ordinal == 0:
            return Resolution(True, document.id, document, None, 'exact')
        return landed(*anchor, 'exact')
    if wiki:
        titled = view.find_headings(document, 'title', fragment)
        if len(titled) == 1:
            return landed(*titled[0], 'exact')
        if titled:
            return _AMBIGUOUS
    if name.casefold() == 'top':
        return Resolution(True, document.id, document, None, 'exact')
    key = heading_key(fragment)
    if key:
        near = view.find_headings(document, 'key', key)
        if len(near) == 1:
            return landed(*near[0], 'fallback')
        if near:
            return _AMBIGUOUS
    return None


def _within(document: VisibleDocument, link: WrittenLink, view: LinkView) -> Resolution | None:
    """Where a link lands inside the one document it names; None when it names
    a heading or section the document does not have."""
    if link.section is not None:
        if document.format == 'records':
            return None
        numbered = view.find_headings(document, 'number', link.section)
        if len(numbered) == 1:
            entry, entry_id = numbered[0]
            return Resolution(True, entry_id, document, entry, 'exact')
        return _AMBIGUOUS if numbered else None
    if not link.fragment or document.format == 'records':
        return Resolution(True, document.id, document, None, 'exact')
    return _heading(document, link.fragment, view, wiki=link.kind == 'wiki')


def resolve_fragment(document: VisibleDocument, fragment: str, view: LinkView) -> Resolution | None:
    """Where ``#fragment`` lands in one visible document, exactly as a link to it
    would; None when the document has no such heading."""
    if document.format == 'records':
        return None
    return _heading(document, fragment, view, wiki=False)


def resolve_link(
    link: WrittenLink,
    source: LinkSource,
    view: LinkView,
    *,
    prose_paths: bool = PROSE_PATHS_QUALIFIED,
    classify_unheld: bool = True,
) -> Resolution:
    """Resolve one written link for one reader."""
    if link.kind == 'prose' and not prose_paths:
        return _UNCOUNTED
    if link.target_kind == 'id':
        return view.resolve_id(link.target)
    if link.target_kind == 'address':
        return _WEB_ADDRESS
    documents = _documents(link, source, view)
    path_case_fallback = False
    if not documents:
        documents = _documents(link, source, view, case_insensitive=True)
        path_case_fallback = bool(documents)
    if len(documents) > 1:
        return _AMBIGUOUS
    if not documents:
        return _unheld(link, source, view) if classify_unheld else _UNAVAILABLE
    landed = _within(documents[0], link, view)
    if landed is not None:
        return replace(landed, path_case_fallback=True) if landed.resolved and path_case_fallback else landed
    if link.kind == 'section':
        return _UNCOUNTED
    return _UNAVAILABLE


# --------------------------------------------------------------------------
# Incoming lookups: where a link may land, as keys stored beside it
# --------------------------------------------------------------------------
#
# A link resolves only when it is read, so the documents that link to a file
# are found through keys naming every place a link could land. Keys are folded
# and so only narrow the search: each link they find is resolved forward before
# it is shown, and incoming links therefore always agree with outgoing ones.


def id_keys(reference: str) -> tuple[str, ...]:
    """One candidate bucket shared by every supported spelling of a target.

    Forward resolution still checks the whole written id and ambiguity.
    """
    parsed = parse_lookup(reference)
    return (f'id\t{parsed.kind.prefix}{parsed.body[:MINIMUM_LOOKUP_LENGTH]}',)


def fold_path(path: str) -> str:
    """A path as a case-folding filesystem compares it. A character whose lower
    case is longer stays as written, so every offset is the written one."""
    if path.isascii():
        # Every ASCII character lowers alone to one character, so the whole string does too.
        return path.lower()
    return ''.join(lower if len(lower := character.lower()) == 1 else character for character in path)


def _key_path(path: str) -> str:
    """A written path as a key: a folder named with or without its slash alike."""
    if path == './':
        return ''
    return path[:-1] if path.endswith('/') else path


def link_keys(link: WrittenLink, source: LinkSource) -> tuple[str, ...]:
    """The keys of every place one written link could land."""
    kind = link.target_kind
    if kind == 'id':
        return id_keys(link.target)
    if kind == 'address':
        return ()
    if kind == 'absolute':
        return (f'abs\t{fold_path(_key_path(link.target))}',)
    if source.workspace_id is None or source.path is None:
        if kind in ('self', 'name'):
            return ()
        return tuple(f'any\t{fold_path(_key_path(path))}' for path in _path_candidates(link, source))
    workspace = source.workspace_id
    if kind == 'self':
        return (f'rel\t{workspace}\t{fold_path(source.path)}',)
    if kind == 'name':
        if '/' in link.target:
            return ()
        return (f'name\t{workspace}\t{fold_path(source.folder)}\t{link.target.casefold()}',)
    return tuple(dict.fromkeys(
        f'rel\t{workspace}\t{fold_path(_key_path(path))}' for path in _path_candidates(link, source)
    ))


def _segments_of(path: str) -> list[str]:
    return [segment for segment in path.split('/') if segment]


def _relative(target: str, root: str, *, fold_case: bool) -> str:
    """``target`` relative to ``root``, climbing out of it with ``..`` as needed."""
    to, base = _segments_of(target), _segments_of(root)
    if fold_case:
        compared_to, compared_base = list(map(fold_path, to)), list(map(fold_path, base))
    else:
        compared_to, compared_base = to, base
    common = 0
    while common < min(len(to), len(base)) and compared_to[common] == compared_base[common]:
        common += 1
    return '/'.join(['..'] * (len(base) - common) + to[common:])


def _climbs(path: str) -> bool:
    return path == '..' or path.startswith('../')


def incoming_keys(document: VisibleDocument, roots: Mapping[str, str], *, fold_case: bool) -> tuple[str, ...]:
    """The keys every link that could land on ``document`` is stored under.

    ``roots`` are the registered workspaces' normalized roots. A document is
    named by its path in its own workspace and, through the roots, by its path
    from every other registered workspace, nested and climbing alike; a
    folder's page is named by its folder too.
    """
    folder = document.path.rsplit('/', 1)[0] if '/' in document.path else ''
    named = [document.path, folder] if document.file_name.casefold() in _FOLDER_PAGES else [document.path]
    places = [(document.workspace_id, path) for path in named]
    root = roots.get(document.workspace_id)
    absolutes: list[str] = []
    if root is not None:
        absolutes = [f'{root}/{path}' if path else root for path in named]
        places.extend(
            (workspace, _relative(absolute, other, fold_case=fold_case))
            for workspace, other in roots.items() if workspace != document.workspace_id
            for absolute in absolutes
        )
    keys = dict.fromkeys((*id_keys(document.id), *(f'abs\t{fold_path(absolute)}' for absolute in absolutes)))
    for workspace, path in places:
        keys[f'rel\t{workspace}\t{fold_path(path)}'] = None
        if not _climbs(path):
            keys[f'any\t{fold_path(path)}'] = None
    stem = document.file_name.rsplit('.', 1)[0]
    names = {name.casefold() for name in (document.declared_name, document.file_name, stem) if name}
    for workspace, path in places:
        # A wiki name finds a document among its linking file's folder.
        if _climbs(path) or path.rsplit('/', 1)[-1] != document.file_name:
            continue
        parent = path.rsplit('/', 1)[0] if '/' in path else ''
        for name in names:
            keys[f'name\t{workspace}\t{fold_path(parent)}\t{name}'] = None
    return tuple(keys)


__all__ = [
    'LinkSource',
    'LinkView',
    'Match',
    'Reason',
    'Resolution',
    'VisibleDocument',
    'fold_path',
    'incoming_keys',
    'id_keys',
    'link_keys',
    'resolve_fragment',
    'resolve_link',
]
