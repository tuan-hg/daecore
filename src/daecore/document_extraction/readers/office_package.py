"""An Office file's parts and the links between them, each read when a reader asks for it."""
from __future__ import annotations

import posixpath
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from daecore.document_extraction.limits import ExtractionRefused
from daecore.document_extraction.readers.office_container import Container

_CONTENT_TYPES = {
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml',
    '.pptx': 'application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml',
}


@dataclass(frozen=True, slots=True)
class Link:
    """Where a link of a part leads: to another part, by its name, or to an address outside the file."""

    kind: str
    target: str
    external: bool


@dataclass(frozen=True, slots=True)
class Part:
    """One part's name, the root of its XML and its links by their ids."""

    name: str
    root: Any
    links: Mapping[str, Link]


class OfficePackage:
    """Only a part that a reader asks for has to be there and be sound: a picture that is gone or a damaged theme
    takes no text away."""

    def __init__(self, data: bytes, suffix: str):
        self._container = Container(data)
        types = self._container.find('[Content_Types].xml')
        if types is None or _CONTENT_TYPES[suffix] not in {
                element.get('ContentType') for element in self._container.xml(types)}:
            raise ExtractionRefused('unsupported_Office_variant')
        # The reasons for what the file holds, and what the parts read so far name, that no reader reads.
        self.omissions: set[str] = set()
        if any('/embeddings/' in name or '/media/' in name for name in self._container.names):
            self.omissions.add('Office_images_and_embedded_objects')

    @property
    def main(self) -> Part:
        """The part that holds the document's text, or the list of its slides."""
        # The file's own links have no owner.
        for link in self._links('').values():
            if link.kind == 'officeDocument':
                return self.part(link.target)
        raise ExtractionRefused('missing_Office_part', 'malformed')

    def part(self, name: str) -> Part:
        found = self._container.find(name)
        if found is None:
            raise ExtractionRefused('missing_Office_part', 'malformed')
        links = self._links(found)
        if any(link.external and link.kind != 'hyperlink' for link in links.values()):
            self.omissions.add('Office_external_resources')
        return Part(found, self._container.xml(found), links)

    def linked(self, part: Part, kinds: Collection[str]) -> Iterator[tuple[str, Part]]:
        """The other parts that a part links to as one of these kinds, each once and with its kind."""
        seen = {part.name}
        for link in part.links.values():
            if link.kind in kinds and not link.external and link.target not in seen:
                seen.add(link.target)
                yield link.kind, self.part(link.target)

    def _links(self, owner: str) -> dict[str, Link]:
        folder, name = posixpath.split(owner)
        links = self._container.find(posixpath.join(folder, '_rels', name + '.rels'))
        if links is None:
            return {}
        return {link.get('Id'): self._link(link, folder)
                for link in self._container.xml(links).iterchildren('{*}Relationship')}

    def _link(self, relation, folder: str) -> Link:
        """A link to another part has the container's spelling of its name, or the link's own for one not there."""
        kind = relation.get('Type', '').rsplit('/', 1)[-1]
        target = relation.get('Target', '')
        if relation.get('TargetMode') == 'External':
            return Link(kind, target, external=True)
        path = target.lstrip('/') if target.startswith('/') else posixpath.join(folder, target)
        return Link(kind, self._container.find(posixpath.normpath(path)) or target, external=False)
