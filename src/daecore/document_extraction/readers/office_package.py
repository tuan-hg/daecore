"""The checks an Office file's container passes before an Office library loads any of its parts."""
from __future__ import annotations

import io
import posixpath
import zipfile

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


def checked_xml(content: bytes):
    """One package part's XML, parsed within the part limits: no DTD, no entities, no Strict Open XML."""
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


def check_package(data: bytes, suffix: str) -> set[str]:
    """Check the container; return the reasons for what it holds that no reader reads."""
    if data.startswith(_LEGACY_OFFICE):
        raise ExtractionRefused('encrypted_or_legacy_Office')
    if not data.startswith(b'PK\x03\x04'):
        raise ExtractionRefused('format_mismatch', 'malformed')
    package = _Package()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        _check_size(archive.infolist())
        for member in archive.infolist():
            package.admit(member)
            if _is_xml(member.filename):
                package.read(member.filename, _member_xml(archive, member))
    if _CONTENT_TYPES[suffix] not in package.types:
        raise ExtractionRefused('unsupported_Office_variant')
    package.check_links()
    return package.omissions


def _check_size(members: list[zipfile.ZipInfo]) -> None:
    if len(members) > PACKAGE_PARTS or sum(member.file_size for member in members) > ZIP_BYTES:
        raise ExtractionLimit(f'Office expanded size or part count limit exceeded '
                              f'({ZIP_BYTES >> 20} MiB, {PACKAGE_PARTS:,} parts)')


def _is_xml(name: str) -> bool:
    return name.endswith(('.xml', '.rels'))


def _member_xml(archive: zipfile.ZipFile, member: zipfile.ZipInfo):
    if member.file_size > XML_BYTES:
        raise ExtractionLimit(f'Office XML part size limit exceeded ({XML_BYTES >> 20} MiB)')
    with archive.open(member) as source:
        return checked_xml(source.read(XML_BYTES + 1))


class _Package:
    """The container's parts, their content types and the links between them, gathered member by member."""

    def __init__(self):
        self.omissions: set[str] = set()
        self.types: set[str] = set()
        self._names: set[str] = set()
        self._targets: dict[str, list[str]] = {}
        self._relationships = 0

    def admit(self, member: zipfile.ZipInfo) -> None:
        name = member.filename
        if _is_unsafe(name) or name in self._names:
            raise ExtractionRefused('unsafe_Office_part_path', 'malformed')
        self._names.add(name)
        if member.flag_bits & 1:
            raise ExtractionRefused('password_protected')
        if name.lower().endswith('vbaproject.bin'):
            raise ExtractionRefused('macro_enabled_Office')
        if not _is_xml(name) and any(folder in name for folder in ('/embeddings/', '/media/')):
            self.omissions.add('Office_images_and_embedded_objects')

    def read(self, name: str, tree) -> None:
        if name == '[Content_Types].xml':
            self.types.update(element.get('ContentType', '') for element in tree)
        if name.endswith('.rels'):
            base = posixpath.dirname(name).removesuffix('/_rels') if name != '_rels/.rels' else ''
            owner = posixpath.join(base, posixpath.basename(name).removesuffix('.rels'))
            for relation in tree:
                self._add_relation(relation, owner, base)

    def _add_relation(self, relation, owner: str, base: str) -> None:
        self._relationships += 1
        if self._relationships > PACKAGE_PARTS:
            raise ExtractionLimit(f'Office relationship limit exceeded ({PACKAGE_PARTS:,} relationships)')
        if relation.get('TargetMode') != 'External':
            self._targets.setdefault(owner, []).append(_part_target(relation.get('Target', ''), base))
        elif not relation.get('Type', '').endswith('/hyperlink'):
            self.omissions.add('Office_external_resources')

    def check_links(self) -> None:
        """Follow every link once and bound its depth. Parts may be shared, and cycles are valid in some Office
        graphs, such as a slide's notes that link back to it."""
        visited: set[str] = set()
        pending = [('', 0)]
        while pending:
            owner, depth = pending.pop()
            if depth > NESTING:
                raise ExtractionLimit(f'Office relationship depth limit exceeded ({NESTING} levels)')
            if owner in visited:
                continue
            visited.add(owner)
            targets = self._targets.get(owner, ())
            if not self._names.issuperset(targets):
                raise ExtractionRefused('missing_Office_part', 'malformed')
            pending.extend((target, depth + 1) for target in targets)


def _is_unsafe(name: str) -> bool:
    return name.startswith('/') or any(character in name for character in '\\\x00') or '..' in name.split('/')


def _part_target(target: str, base: str) -> str:
    """The part a relationship names, by its path in the package."""
    if any(character in target for character in '\\\x00:'):
        raise ExtractionRefused('unsafe_Office_relationship', 'malformed')
    resolved = posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join(base, target))
    if resolved == '..' or resolved.startswith('../'):
        raise ExtractionRefused('unsafe_Office_relationship', 'malformed')
    return resolved
