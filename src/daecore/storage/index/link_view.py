"""The documents one reader may see, for resolving written links when they are read."""

from __future__ import annotations

import heapq
import json
import os
import posixpath
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import groupby, islice

from daecore.documents.links import WrittenLink
from daecore.documents.outline import OutlineEntry
from daecore.documents.resolution import (
    LinkSource,
    Resolution,
    VisibleDocument,
    fold_path,
    id_keys,
    incoming_keys,
    resolve_link,
)
from daecore.evidence_identity import (
    MINIMUM_LOOKUP_LENGTH,
    AmbiguousEvidenceReference,
    EvidenceIdentityError,
    EvidenceKind,
    parse_lookup,
    resolve,
)
from daecore.request_deadline import check_read_budget
from daecore.storage.index.document_reads import LINK_COLUMNS, entry_from_row, link_from_row
from daecore.storage.index.document_visibility import DocumentVisibility
from daecore.storage.index.name_inventory import ScannedFiles

# Roots compare the way the platform's default filesystem does: Windows and
# macOS fold case, other systems do not.
_FOLD_ROOT_CASE = os.name == 'nt' or sys.platform == 'darwin'
_VISIBLE_COLUMNS = 'id, workspace_id, source_path, format, declared_name'


def _absolute_form(path: str) -> str:
    return posixpath.normpath(path.replace('\\', '/'))


class IndexLinkView:
    """The documents one reader may see, for resolving written links.

    ``selected`` names the reader's workspaces and ``imports`` the import
    sources its consent admits, whose mirrored note files are documents too.
    ``roots`` holds every registered workspace's root. A path belongs to the
    deepest registered root that holds it, however the link spelled it, so a
    path into a registered workspace that is not selected is unavailable
    rather than found in an enclosing selected one. Paths try exact spelling, then a unique
    case-insensitive fallback; roots compare as the platform's filesystem does. Use one view inside one read
    transaction: its lookups are cached for its lifetime.
    """

    def __init__(
        self,
        conn,
        selected: Sequence[str],
        *,
        roots: Mapping[str, str] | None = None,
        imports: Sequence[str] = (),
        fold_case: bool = _FOLD_ROOT_CASE,
        memory_selection: tuple[str, tuple] | None = None,
        memory_targets: tuple[str, tuple] | None = None,
    ) -> None:
        self._conn = conn
        self._selected = tuple(dict.fromkeys(selected))
        self._imports = frozenset(imports)
        self._visible_workspaces = frozenset(self._selected) | self._imports
        self._memory_selection = memory_selection
        self._memory_targets = memory_targets if memory_targets is not None else memory_selection
        self._fold_case = fold_case
        self._roots = {
            workspace_id: _absolute_form(root).rstrip('/')
            for workspace_id, root in (roots or {}).items()
        }
        self._compared_roots = {
            workspace_id: self._compared(root) for workspace_id, root in self._roots.items()
        }
        self._documents: dict[tuple[str, str], VisibleDocument | None] = {}
        self._scanned_files = ScannedFiles(conn)
        self.names_pending = False
        self._case_documents: dict[tuple[str, str], tuple[VisibleDocument, ...]] = {}
        self._named_documents: dict[tuple[str, str, str, tuple[str, ...], bool], tuple[VisibleDocument, ...]] = {}
        self._admissions: dict[str, DocumentVisibility] = {}
        self._entries: dict[tuple[str, int], tuple[OutlineEntry, str] | None] = {}
        self._heading_matches: dict[tuple[str, str, str], tuple[tuple[OutlineEntry, str], ...]] = {}
        self._anchor_matches: dict[tuple[str, str], tuple[OutlineEntry, str] | None] = {}

    def _visible(self, row) -> VisibleDocument:
        return VisibleDocument(
            id=str(row[0]),
            workspace_id=str(row[1]),
            path=str(row[2]),
            format=str(row[3]),
            declared_name=row[4],
        )

    def selected(self) -> Sequence[str]:
        return self._selected

    def resolve(self, link: WrittenLink, source: LinkSource, *, classify_unheld: bool = True) -> Resolution:
        """Resolve under this reader's stop; the resolution rules remain pure."""
        check_read_budget()
        resolution = resolve_link(link, source, self, classify_unheld=classify_unheld)
        self.names_pending |= resolution.names_pending
        return resolution

    def file_exists(self, workspace_id: str, path: str) -> bool | None:
        """Whether a completed scan saw the path, without reading disk."""
        owned = self._owner(workspace_id, path)
        return False if owned is None else self._scanned_files.present(*owned)

    def _owner(self, workspace_id: str, path: str) -> tuple[str, str] | None:
        """The selected workspace owning a workspace-relative path, and the path
        within it; None when the owner is not selected."""
        if workspace_id not in self._roots:
            return (workspace_id, path) if workspace_id in self._visible_workspaces else None
        located = self.locate(workspace_id, path or '.')
        if located is None:
            return None
        owner, relative = located
        return owner, '' if relative == './' else relative

    def document(self, workspace_id: str, path: str) -> VisibleDocument | None:
        key = (workspace_id, path)
        if key not in self._documents:
            found = None
            owned = self._owner(workspace_id, path)
            if owned is not None and owned[1]:
                row = self._conn.execute(
                    f'SELECT {_VISIBLE_COLUMNS} FROM documents '
                    'WHERE workspace_id = ? AND source_path = ? AND origin = ?',
                    (*owned, self._origin(owned[0])),
                ).fetchone()
                found = self._visible(row) if row is not None else None
            self._documents[key] = found
        return self._documents[key]

    def case_matches(self, workspace_id: str, path: str) -> Sequence[VisibleDocument]:
        key = (workspace_id, path)
        if key not in self._case_documents:
            owned = self._owner(workspace_id, path)
            self._case_documents[key] = () if owned is None else self._path_matches(
                owned[0], 'path', (fold_path(owned[1]),), case_insensitive=True,
            )
        return self._case_documents[key]

    def _path_matches(self, workspace_id: str, kind: str, names: Sequence[str], *,
                      case_insensitive: bool) -> tuple[VisibleDocument, ...]:
        """The first name with visible matches, retaining two to distinguish ambiguity."""
        eligible, params = self._admission(workspace_id)
        column = 'source_path_key' if case_insensitive else 'source_path'
        # ORDER BY with a small limit can make SQLite walk every path in spelling
        # order. Seek the folded path first, then order only its visible spellings.
        source = 'documents INDEXED BY document_path_case' if kind == 'path' and case_insensitive else 'documents'
        predicate = f'{column}=?'
        if kind != 'path':
            # No index starts with the file name, so read the names in the narrow one that holds them and open
            # only the files that share the name.
            source = 'documents INDEXED BY document_file_name'
            predicate = 'file_name_key=?' + (f' AND substr({column},-length(?)-1)=?' if kind == 'suffix' else '')
        for name in names:
            values = (name,)
            if kind != 'path':
                file_name = name.rpartition('/')[2].casefold()  # The way the stored name key is folded.
                values = (file_name, name, '/' + name) if kind == 'suffix' else (file_name,)
            rows = self._conn.execute(
                f'SELECT {_VISIBLE_COLUMNS} FROM {source} WHERE workspace_id=? '
                f'AND {predicate} AND {eligible} ORDER BY source_path LIMIT 2',
                (workspace_id, *values, *params),
            ).fetchall()
            if rows:
                return tuple(self._visible(row) for row in rows)
        return ()

    def _admission(self, workspace_id: str) -> tuple[str, tuple[str, ...]]:
        """Archive and nested workspace ownership, before a candidate limit."""
        return self.visibility(workspace_id).sql()

    def visibility(self, workspace_id: str) -> DocumentVisibility:
        """The shared, serializable eligibility of documents in this scope."""
        if workspace_id not in self._admissions:
            root = self._compared_roots.get(workspace_id)
            nested = tuple(sorted({other[len(root) + 1:] for other in self._compared_roots.values()
                                   if root is not None and other.startswith(root + '/')}))
            self._admissions[workspace_id] = DocumentVisibility(
                self._origin(workspace_id), self._fold_case, nested,
            )
        return self._admissions[workspace_id]

    def find_documents(
        self, workspace_id: str, folder: str, kind: str, names: Sequence[str], *, case_insensitive: bool = False,
    ) -> Sequence[VisibleDocument]:
        key = workspace_id, folder, kind, tuple(names), case_insensitive
        if key not in self._named_documents:
            rows = []
            owned = self._owner(workspace_id, folder)
            if owned is not None:
                workspace_id, folder = owned
                if kind in ('path', 'suffix', 'any_file'):
                    self._named_documents[key] = self._path_matches(
                        workspace_id, kind, names, case_insensitive=case_insensitive,
                    )
                    return self._named_documents[key]
                name_column = {'file': 'file_name_key', 'stem': 'file_stem_key', 'declared': 'declared_name_key'}[kind]
                eligible, params = self._admission(workspace_id)
                columns = ', '.join('hit.' + column for column in _VISIBLE_COLUMNS.split(', '))
                lookup = (
                    f'SELECT {columns}, wanted.key AS preference FROM json_each(?) wanted '
                    'JOIN documents hit ON hit.rowid IN ('
                    f'SELECT rowid FROM documents WHERE {name_column}=wanted.value '
                    f'AND workspace_id = ? AND folder_key = ? AND {eligible} '
                )
                exact_folder, bounds = '', ()
                if folder and not case_insensitive:
                    # The folder key excludes descendants; these bounds retain
                    # exact folder spelling before considering a case fallback.
                    exact_folder = 'AND source_path > ? AND source_path < ? '
                    bounds = (f'{folder}/', f'{folder}0')
                # Bound each indexed name seek before sorting preferences.
                # Even a popular declared name hydrates only two candidates;
                # unrelated folders and additional matches cost no scan.
                rows = self._conn.execute(
                    lookup + exact_folder + 'ORDER BY source_path LIMIT 2) '
                    'ORDER BY CAST(wanted.key AS INTEGER), hit.source_path LIMIT 2',
                    (json.dumps(names), workspace_id, fold_path(folder), *params, *bounds),
                ).fetchall()
                rows = [row for row in rows if row[-1] == rows[0][-1]]
            self._named_documents[key] = tuple(self._visible(row) for row in rows)
        return self._named_documents[key]

    def _compared(self, path: str) -> str:
        """A path as roots compare it: folded where the filesystem folds case."""
        return fold_path(path) if self._fold_case else path

    def _origin(self, scope: str) -> str:
        """Where the documents of a visible scope come from: an admitted import
        source's are its mirrored note files, a workspace's are indexed."""
        return 'imported' if scope in self._imports else 'corpus'

    @property
    def roots(self) -> Mapping[str, str]:
        """Every registered workspace's root, normalized."""
        return self._roots

    def locate(self, workspace_id: str | None, path: str) -> tuple[str, str] | None:
        if workspace_id is None:
            written = _absolute_form(path)
        else:
            base = self._roots.get(workspace_id)
            if base is None:
                return None
            written = _absolute_form(f'{base}/{path}')
        compared = self._compared(written)
        holder: tuple[str, str] | None = None
        for candidate, root in self._roots.items():
            root_compared = self._compared_roots[candidate]
            if compared == root_compared:
                relative = './'
            elif compared.startswith(root_compared + '/'):
                relative = written[len(root) + 1:]
            else:
                continue
            if holder is None or len(root) > len(self._roots[holder[0]]):
                holder = (candidate, relative)
        if holder is None or holder[0] not in self._visible_workspaces:
            return None
        return holder

    def outline_entry(self, document: VisibleDocument, ordinal: int) -> tuple[OutlineEntry, str] | None:
        key = document.id, ordinal
        if key not in self._entries:
            row = self._conn.execute('SELECT * FROM document_outline WHERE document_id = ? AND ordinal = ?', key).fetchone()
            self._entries[key] = (entry_from_row(row), str(row['id'])) if row is not None else None
        return self._entries[key]

    def find_headings(self, document: VisibleDocument, kind: str, value: str) -> tuple[tuple[OutlineEntry, str], ...]:
        column = {'slug': 'slug', 'title': 'title', 'key': 'title_key', 'number': 'section_number'}[kind]
        key = document.id, kind, value
        if key not in self._heading_matches:
            rows = self._conn.execute(
                f'SELECT * FROM document_outline WHERE document_id = ? AND {column} = ? '
                'AND ordinal > 0 ORDER BY ordinal LIMIT 2', (document.id, value),
            ).fetchall()
            self._heading_matches[key] = tuple((entry_from_row(row), str(row['id'])) for row in rows)
        return self._heading_matches[key]

    def anchor(self, document: VisibleDocument, name: str) -> tuple[OutlineEntry, str] | None:
        key = document.id, name
        if key not in self._anchor_matches:
            row = self._conn.execute(
                'SELECT o.* FROM document_anchors a JOIN document_outline o '
                'ON o.document_id = a.document_id AND o.ordinal = a.ordinal '
                'WHERE a.document_id = ? AND a.name = ? ORDER BY a.offset_byte, a.ordinal, a.kind LIMIT 1', key,
            ).fetchone()
            self._anchor_matches[key] = (entry_from_row(row), str(row['id'])) if row is not None else None
        return self._anchor_matches[key]

    def children(self, document: VisibleDocument, parent: int, *, after: int, limit: int) -> tuple[tuple[OutlineEntry, str], ...]:
        rows = self._conn.execute(
            'SELECT * FROM document_outline WHERE document_id = ? AND parent_ordinal = ? '
            'AND ordinal > ? ORDER BY ordinal LIMIT ?', (document.id, parent, after, limit),
        ).fetchall()
        return tuple((entry_from_row(row), str(row['id'])) for row in rows)

    def document_selection(self) -> tuple[str, tuple]:
        """Visible file ids, for bounded lookups that must filter before paging."""
        predicate, parameters = self.document_predicate()
        return f'SELECT id FROM documents WHERE {predicate}', parameters

    def document_predicate(self, *, alias: str = '') -> tuple[str, tuple]:
        """Whether one documents row, under ``alias``, is visible: a test of that row alone, for a
        lookup that has already found its few candidates. The unary plus keeps SQLite, which has no
        planner statistics, from reading the whole workspace to find them."""
        prefix = alias + '.' if alias else ''
        admitted, parameters = [], []
        for scope in sorted(self._visible_workspaces):
            eligible, params = self.visibility(scope).sql(alias=alias)
            admitted.append(f'(+{prefix}workspace_id = ? AND {eligible})')
            parameters.extend((scope, *params))
        return '(' + (' OR '.join(admitted) or '0') + ')', tuple(parameters)

    def reference(self, reference: str) -> str:
        """One exact visible id, with eligibility applied before a bounded lookup.

        Memory selection comes from the attached canonical snapshot, never the
        potentially stale chunk projection. No stored text or target is changed.
        """
        parsed = parse_lookup(reference)
        # Every id the reference can name lies in [text, upper). Each lookup reads that range by its id
        # index first and then tests each candidate's document for visibility, so its cost follows the
        # candidates, not the number of visible documents.
        bounds = (parsed.text, parsed.text[:-1] + chr(ord(parsed.text[-1]) + 1))
        if parsed.kind in (EvidenceKind.MEMORY, EvidenceKind.IMPORTED):
            selected, parameters = self._memory_targets or ('SELECT NULL AS id WHERE 0', ())
            sql, parameters = (f'SELECT id FROM ({selected}) WHERE id >= ? AND id < ? ORDER BY id LIMIT 6',
                               (*parameters, *bounds))
        elif parsed.kind is EvidenceKind.DOCUMENT:
            visible, params = self.document_predicate(alias='d')
            sql = (f'SELECT d.id FROM documents d WHERE d.id >= ? AND d.id < ? AND {visible} UNION '
                   'SELECT o.id FROM document_outline o CROSS JOIN documents d ON d.id = o.document_id '
                   f'WHERE o.id >= ? AND o.id < ? AND {visible} ORDER BY 1 LIMIT 6')
            parameters = (*bounds, *params, *bounds, *params)
        elif parsed.kind is EvidenceKind.CORPUS:
            visible, params = self.document_predicate(alias='d')
            sql = ('SELECT c.id FROM chunks c CROSS JOIN documents d '
                   'ON d.workspace_id=c.workspace_id AND d.source_path=c.source_path '
                   'WHERE c.id >= ? AND c.id < ? AND c.memory_id IS NULL AND c.invalid_at IS NULL '
                   f'AND {visible} ORDER BY c.id LIMIT 6')
            parameters = (*bounds, *params)
        else:
            raise EvidenceIdentityError('this id kind is not a link target')
        matches = self._conn.execute(sql, parameters).fetchall()
        return resolve(parsed.text, (str(row[0]) for row in matches), operation='link resolution')

    def resolve_id(self, reference: str) -> Resolution:
        """A mention's exact target; unknown or hidden targets contribute nothing."""
        try:
            target = self.reference(reference)
        except AmbiguousEvidenceReference:
            return Resolution(counted=True, reason='ambiguous')
        except EvidenceIdentityError:
            return Resolution(counted=False)
        if target.startswith('corp_'):
            placed = self._conn.execute('SELECT workspace_id, source_path FROM chunks WHERE id=?', (target,)).fetchone()
            document = self.document(str(placed[0]), str(placed[1])) if placed is not None else None
            return Resolution(counted=True, target=target, document=document, match='exact')
        if not target.startswith('doc_'):
            return Resolution(counted=True, target=target, match='exact')
        row = self._conn.execute(
            'SELECT document_id, ordinal FROM document_outline WHERE id = ?', (target,),
        ).fetchone()
        file_id, ordinal = (str(row[0]), int(row[1])) if row is not None else (target, 0)
        placed = self._conn.execute(
            'SELECT workspace_id, source_path FROM documents WHERE id = ?', (file_id,),
        ).fetchone()
        document = self.document(str(placed[0]), str(placed[1])) if placed is not None else None
        if document is None:
            return Resolution(counted=False)
        heading = self.outline_entry(document, ordinal) if ordinal else None
        return Resolution(counted=True, target=target, document=document,
                          heading=heading[0] if heading else None, match='exact')

    def incoming(
        self,
        document: VisibleDocument | str,
        *,
        examine: int,
        after: LinkPosition | None = None,
        reference: str | None = None,
    ) -> tuple[tuple[IncomingLink, ...], LinkPosition | None, int]:
        """The written links that land on ``document`` for this reader, after
        ``after`` in source order, examining at most ``examine`` candidates;
        the position the next page resumes after (None when the candidates
        are exhausted); and how many candidates were examined.

        The keys stored beside each link find the candidates; each is then
        resolved forward exactly as its reader would, so incoming links always
        agree with outgoing ones. A link from a document the reader may not see
        is never returned. A memory's links are returned with the revision they
        were found in: whether that memory and revision are current is the
        caller's to judge against the store.
        """
        if examine < 1:
            raise ValueError('incoming examination allowance must be positive')
        keys = (id_keys(document) if isinstance(document, str) else
                incoming_keys(document, self._roots, fold_case=self._fold_case))
        if reference is not None:
            keys = tuple(dict.fromkeys((*keys, *id_keys(reference))))
        # A link from a document the reader may not see is left out before the
        # page is cut, so it costs the reader nothing; a memory's links are
        # every reader's, and whether the memory is current is the caller's.
        memory_sql, memory_params = self._memory_selection or ('', ())
        document_sql, admission_params = self.document_selection()
        admission = (
            f" AND (source_id NOT GLOB 'doc_*' OR EXISTS (SELECT 1 FROM ({document_sql}) visible_document "
            + 'WHERE visible_document.id = link_keys.source_id))'
            + (f" AND (source_id GLOB 'doc_*' OR EXISTS (SELECT 1 FROM ({memory_sql}) visible_memory "
               'WHERE visible_memory.id = link_keys.source_id))' if memory_sql else '')
            + (' AND (source_id, owner, ordinal) > (?, ?, ?)' if after is not None else '')
            + ' ORDER BY source_id, owner, ordinal LIMIT ?'
        )
        query = 'SELECT source_id, owner, ordinal FROM link_keys WHERE key = ?' + admission
        # Each key seeks an already ordered range. Bound every read before
        # merging duplicate candidates; never sort the file's entire fan-in.
        pages = [
            [tuple(row) for row in self._conn.execute(query, (
                key, *admission_params, *memory_params, *(after or ()), examine,
            ))]
            for key in keys
        ]
        if not isinstance(document, str):
            # A file/heading walk includes exact id mentions of its members.
            # Keep the candidate ranges in SQL and hydrate only this page.
            targets = (
                'SELECT id FROM document_outline WHERE document_id=? UNION SELECT ? AS id UNION '
                'SELECT id FROM chunks WHERE workspace_id=? AND source_path=? AND memory_id IS NULL '
                'AND invalid_at IS NULL'
            )
            bucket = f"'id' || char(9) || substr(id, 1, instr(id, '_') + {MINIMUM_LOOKUP_LENGTH})"
            pages.append([tuple(row) for row in self._conn.execute(
                'SELECT source_id, owner, ordinal FROM link_keys WHERE key IN ('
                f'SELECT {bucket} FROM ({targets}))' + admission,
                (document.id, document.id, document.workspace_id, document.path,
                 *admission_params, *memory_params, *(after or ()), examine),
            )])
        rows = list(islice((row for row, _ in groupby(heapq.merge(*pages))), examine))
        found: list[IncomingLink] = []
        examined: LinkPosition | None = None
        for source_id, owner, ordinal in rows:
            position = (str(source_id), str(owner), int(ordinal))
            confirmed = self._confirmed(document, *position)
            if confirmed is not None:
                found.append(confirmed)
            examined = position
        return tuple(found), examined if len(rows) == examine else None, len(rows)

    def _confirmed(
        self, document: VisibleDocument | str, source_id: str, owner: str, ordinal: int,
    ) -> IncomingLink | None:
        """One candidate link, when this reader resolves it to ``document``."""
        if source_id.startswith('doc_'):
            row = self._conn.execute(
                'SELECT workspace_id, source_path, input_sha256_bytes FROM documents WHERE id = ?', (source_id,),
            ).fetchone()
            visible = self.document(str(row[0]), str(row[1])) if row is not None else None
            if visible is None or visible.id != source_id:
                return None
            stored = self._conn.execute(
                f'SELECT {LINK_COLUMNS} FROM document_links WHERE document_id = ? AND ordinal = ?',
                (source_id, ordinal),
            ).fetchone()
            source, revision = LinkSource(visible.workspace_id, visible.path), bytes(row[2]).hex()
        else:
            stored = self._conn.execute(
                'SELECT l.ordinal, 0, l.start_byte, l.end_byte, l.form, l.kind, l.written, '
                'l.target_kind, l.target, l.fragment, l.section, o.revision FROM memory_links l '
                'JOIN memory_link_owners o ON o.memory_id = l.memory_id AND o.owner = l.owner '
                'WHERE l.memory_id = ? AND l.owner = ? AND l.ordinal = ?',
                (source_id, owner, ordinal),
            ).fetchone()
            source, revision = LinkSource(), (str(stored[11]) if stored is not None else None)
        if stored is None:
            return None
        link = link_from_row(stored)
        resolution = self.resolve(link, source, classify_unheld=False)
        matches = (resolution.target == document if isinstance(document, str) else
                   resolution.document is not None and resolution.document.id == document.id)
        if not resolution.resolved or not matches:
            return None
        return IncomingLink(source_id, owner or None, revision, link, resolution)


LinkPosition = tuple[str, str, int]
"""Where an incoming link stands in source order: its source id, owner
(empty for a document) and ordinal."""


@dataclass(frozen=True, slots=True)
class IncomingLink:
    """One written link landing on a document: from a document (``owner`` None)
    or from an owned memory's body or note, with the revision it was found in."""

    source_id: str
    owner: str | None
    revision: str | None
    link: WrittenLink
    resolution: Resolution


__all__ = [
    'IncomingLink',
    'IndexLinkView',
    'LinkPosition',
]
