"""An Office file's parts and the links between them, read once its container passes the checks."""
from __future__ import annotations

import io
import posixpath
import zipfile
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass

from lxml import etree

from daecore.document_extraction.limits import (
    NESTING,
    PACKAGE_PARTS,
    XML_BYTES,
    ZIP_BYTES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.document_extraction.readers.tree_limits import check_tree

_LEGACY_OFFICE = bytes.fromhex('d0cf11e0a1b11ae1')
_CONTENT_TYPES = {
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml',
    '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml',
}


def _checked_xml(content: bytes):
    """One part's XML, parsed within the part limits: no DTD, no entities, no Strict Open XML."""
    if len(content) > XML_BYTES:
        raise ExtractionLimit(f'Office XML expanded size limit exceeded ({XML_BYTES >> 20} MiB)')
    tree = _parsed(content)
    if tree.getroottree().docinfo.doctype:
        raise ExtractionRefused('Office_DTD_or_entities', 'malformed')
    check_tree(tree)
    if tree.tag.startswith('{http://purl.oclc.org/ooxml/'):
        raise ExtractionRefused('strict_OpenXML')
    return tree


def _parsed(content: bytes):
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True, huge_tree=False)
    try:
        return etree.fromstring(content, parser)
    except etree.XMLSyntaxError as exc:
        messages = ' '.join(error.message for error in exc.error_log)
        if 'Excessive depth' in messages or 'Resource limit exceeded' in messages:
            raise ExtractionLimit('Office XML parser resource limit exceeded') from exc
        raise


@dataclass(frozen=True, slots=True)
class Link:
    """Where a link of a part leads: to another part, by its name, or to an address outside the file."""

    kind: str
    target: str
    external: bool


@dataclass(frozen=True, slots=True)
class Part:
    """One part's name, its XML and its links by their ids."""

    name: str
    root: etree._Element
    links: Mapping[str, Link]


class OfficePackage:
    """An Office file whose container and parts passed the checks. A part is parsed when a reader asks for it."""

    def __init__(self, data: bytes, suffix: str):
        if data.startswith(_LEGACY_OFFICE):
            raise ExtractionRefused('encrypted_or_legacy_Office')
        if not data.startswith(b'PK\x03\x04'):
            raise ExtractionRefused('format_mismatch', 'malformed')
        self._archive = zipfile.ZipFile(io.BytesIO(data))
        # The reasons for what the file holds that no reader reads.
        self.omissions: set[str] = set()
        self._types: set[str] = set()
        # Each part's links by their ids. The file's own links, such as the one to its main part, have no owner.
        self._links: dict[str, dict[str, Link]] = {}
        self._relationships = 0
        self._gather_parts()
        if _CONTENT_TYPES[suffix] not in self._types:
            raise ExtractionRefused('unsupported_Office_variant')
        self._check_links()

    @property
    def main(self) -> Part:
        """The part that holds the document's text, or the list of its slides."""
        main = next(self.linked('', {'officeDocument'}), None)
        if main is None:
            raise ExtractionRefused('missing_Office_part', 'malformed')
        return main[1]

    def part(self, name: str) -> Part:
        return Part(name, self._xml(name), self._links.get(name, {}))

    def linked(self, owner: str, kinds: Collection[str]) -> Iterator[tuple[str, Part]]:
        """The other parts that a part links to as one of these kinds, each once and with its kind."""
        seen = {owner}
        for link in self._inner_links(owner):
            if link.kind in kinds and link.target not in seen:
                seen.add(link.target)
                yield link.kind, self.part(link.target)

    def _inner_links(self, owner: str) -> list[Link]:
        return [link for link in self._links.get(owner, {}).values() if not link.external]

    def _xml(self, name: str):
        member = self._archive.getinfo(name)
        if member.file_size > XML_BYTES:
            raise ExtractionLimit(f'Office XML part size limit exceeded ({XML_BYTES >> 20} MiB)')
        with self._archive.open(member) as source:
            return _checked_xml(source.read(XML_BYTES + 1))

    def _gather_parts(self) -> None:
        members = self._archive.infolist()
        _check_size(members)
        names: set[str] = set()
        for member in members:
            name = member.filename
            _check_member(member, names)
            names.add(name)
            if name.endswith('.rels'):
                self._gather_links(name)
            elif name.endswith('.xml'):
                tree = self._xml(name)
                if name == '[Content_Types].xml':
                    self._types.update(element.get('ContentType', '') for element in tree.iterchildren('*'))
            elif '/embeddings/' in name or '/media/' in name:
                self.omissions.add('Office_images_and_embedded_objects')

    def _gather_links(self, name: str) -> None:
        """Read the links part of the part that its name gives, or of the file itself."""
        base = posixpath.dirname(name).removesuffix('_rels').removesuffix('/')
        owner = posixpath.join(base, posixpath.basename(name).removesuffix('.rels'))
        links = self._links[owner] = {link.get('Id'): _link(link, base)
                                      for link in self._xml(name).iterchildren('{*}Relationship')}
        self._relationships += len(links)
        if self._relationships > PACKAGE_PARTS:
            raise ExtractionLimit(f'Office relationship limit exceeded ({PACKAGE_PARTS:,} relationships)')
        if any(link.external and link.kind != 'hyperlink' for link in links.values()):
            self.omissions.add('Office_external_resources')

    def _check_links(self) -> None:
        """Follow every link once and bound its depth. Parts may be shared, and cycles are valid in some Office
        graphs, such as a slide's notes that link back to it."""
        names = set(self._archive.namelist())
        visited: set[str] = set()
        pending = [('', 0)]
        while pending:
            owner, depth = pending.pop()
            if depth > NESTING:
                raise ExtractionLimit(f'Office relationship depth limit exceeded ({NESTING} levels)')
            if owner in visited:
                continue
            visited.add(owner)
            targets = [link.target for link in self._inner_links(owner)]
            if not names.issuperset(targets):
                raise ExtractionRefused('missing_Office_part', 'malformed')
            pending.extend((target, depth + 1) for target in targets)


def _check_size(members: list[zipfile.ZipInfo]) -> None:
    if len(members) > PACKAGE_PARTS or sum(member.file_size for member in members) > ZIP_BYTES:
        raise ExtractionLimit(f'Office expanded size or part count limit exceeded '
                              f'({ZIP_BYTES >> 20} MiB, {PACKAGE_PARTS:,} parts)')


def _check_member(member: zipfile.ZipInfo, names: set[str]) -> None:
    name = member.filename
    if name in names or name.startswith('/') or '\\' in name or '..' in name.split('/'):
        raise ExtractionRefused('unsafe_Office_part_path', 'malformed')
    if member.flag_bits & 1:
        raise ExtractionRefused('password_protected')
    if name.lower().endswith('vbaproject.bin'):
        raise ExtractionRefused('macro_enabled_Office')


def _link(relation, base: str) -> Link:
    kind = relation.get('Type', '').rsplit('/', 1)[-1]
    target = relation.get('Target', '')
    external = relation.get('TargetMode') == 'External'
    return Link(kind, target if external else _part_target(target, base), external)


def _part_target(target: str, base: str) -> str:
    """The part a relationship names, by its path in the package."""
    if any(character in target for character in '\\\x00:'):
        raise ExtractionRefused('unsafe_Office_relationship', 'malformed')
    resolved = posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join(base, target))
    if resolved == '..' or resolved.startswith('../'):
        raise ExtractionRefused('unsafe_Office_relationship', 'malformed')
    return resolved
