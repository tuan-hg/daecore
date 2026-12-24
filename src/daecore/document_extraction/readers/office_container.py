"""An Office file's container: a ZIP archive whose members passed the checks, read one at a time."""
from __future__ import annotations

import io
import zipfile

from lxml import etree

from daecore.document_extraction.limits import (
    PACKAGE_PARTS,
    XML_BYTES,
    ZIP_BYTES,
    ExtractionLimit,
    ExtractionRefused,
)
from daecore.document_extraction.readers.tree_limits import check_tree

_LEGACY_OFFICE = bytes.fromhex('d0cf11e0a1b11ae1')


class Container:
    def __init__(self, data: bytes):
        if data.startswith(_LEGACY_OFFICE):
            raise ExtractionRefused('encrypted_or_legacy_Office')
        if not data.startswith(b'PK\x03\x04'):
            raise ExtractionRefused('format_mismatch', 'malformed')
        self._archive = zipfile.ZipFile(io.BytesIO(data))
        self.names = self._archive.namelist()
        _check_size(self._archive.infolist())
        if len(set(self.names)) < len(self.names):
            raise ExtractionRefused('unsafe_Office_part_path', 'malformed')
        for member in self._archive.infolist():
            _check_member(member)
        # A link can write a name in other letter case. The exact name counts first.
        self._spelled = {**{name.lower(): name for name in self.names}, **{name: name for name in self.names}}

    def find(self, name: str) -> str | None:
        """The container's own spelling of a member's name; None for no such member."""
        return self._spelled.get(name) or self._spelled.get(name.lower())

    def xml(self, name: str):
        """One member's XML, parsed within the part limits: no DTD, no entities, no Strict Open XML."""
        member = self._archive.getinfo(name)
        if member.file_size > XML_BYTES:
            raise ExtractionLimit(f'Office XML part size limit exceeded ({XML_BYTES >> 20} MiB)')
        with self._archive.open(member) as source:
            content = source.read(XML_BYTES + 1)
        if len(content) > XML_BYTES:
            raise ExtractionLimit(f'Office XML expanded size limit exceeded ({XML_BYTES >> 20} MiB)')
        tree = _parsed(content)
        if tree.getroottree().docinfo.doctype:
            raise ExtractionRefused('Office_DTD_or_entities', 'malformed')
        check_tree(tree)
        if tree.tag.startswith('{http://purl.oclc.org/ooxml/'):
            raise ExtractionRefused('strict_OpenXML')
        return tree


def _check_size(members: list[zipfile.ZipInfo]) -> None:
    if len(members) > PACKAGE_PARTS or sum(member.file_size for member in members) > ZIP_BYTES:
        raise ExtractionLimit(f'Office expanded size or part count limit exceeded '
                              f'({ZIP_BYTES >> 20} MiB, {PACKAGE_PARTS:,} parts)')


def _check_member(member: zipfile.ZipInfo) -> None:
    name = member.filename
    if name.startswith('/') or '\\' in name or '..' in name.split('/'):
        raise ExtractionRefused('unsafe_Office_part_path', 'malformed')
    if member.flag_bits & 1:
        raise ExtractionRefused('password_protected')
    if name.lower().endswith('vbaproject.bin'):
        raise ExtractionRefused('macro_enabled_Office')


def _parsed(content: bytes):
    parser = etree.XMLParser(resolve_entities=False, load_dtd=False, no_network=True, huge_tree=False)
    try:
        return etree.fromstring(content, parser)
    except etree.XMLSyntaxError as exc:
        messages = ' '.join(error.message for error in exc.error_log)
        if 'Excessive depth' in messages or 'Resource limit exceeded' in messages:
            raise ExtractionLimit('Office XML parser resource limit exceeded') from exc
        raise
