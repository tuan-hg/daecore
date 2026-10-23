"""Reuse whole-file drift and approval rules with skill frontmatter receipts."""
from __future__ import annotations

from daecore import file_probe
from daecore.sentinel.frontmatter import read_frontmatter
from daecore.sentinel.hashing import canonical_text
from daecore.sentinel.marker import render_marker
from daecore.setup.merge.types import SetupError
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine


def validate_skill_path(path):
    """Never publish or remove guidance through a symlink or junction."""
    for part in (path, *path.parents):
        if file_probe.path_is_symlink(part) or file_probe.path_is_junction(part):
            raise OSError(f'skill target uses a link: {part}')


class SkillFileEngine(WholeFileSentinelEngine):
    name = 'skill-file'

    def __init__(self):
        self.suffix, self._prefix = '.md', 'metadata'

    def _read_header(self, text):
        return read_frontmatter(text)

    def apply(self, path, plan, *, preimage):
        validate_skill_path(path)
        super().apply(path, plan, preimage=preimage)

    def _stamp_marker(self, text, version, template_hash, installed_hash):
        text = canonical_text(text)
        header = read_frontmatter(text)
        if header.ownership is None:
            raise SetupError('skill template has no frontmatter ownership')
        line = f'  daecore_setup_template: "{render_marker(version, template_hash, installed_hash)}"\n'
        if header.marker_span is not None:
            start, end = header.marker_span
            return text[:start] + line + text[end:]
        return text.replace('metadata:\n', 'metadata:\n' + line, 1)
