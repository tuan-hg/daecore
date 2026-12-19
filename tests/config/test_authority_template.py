"""The packaged configuration template is the single noise-default authority.

The walker reads its fallback patterns from this template rather than carrying
a shadow list, and the template parses as a valid empty-installation document.
"""
from __future__ import annotations

from pathlib import Path

from daecore.config import (
    packaged_authority_template_bytes,
    parse_authority_document,
    validate_authority_document,
)
from daecore.eligibility.listings import expand_paths
from daecore.workspace.registry import Registry, WorkspaceEntry

TEMPLATE = (
    Path(__file__).resolve().parents[2]
    / 'src' / 'daecore' / 'templates' / 'global-config.toml'
)


def test_the_packaged_template_is_this_file() -> None:
    assert packaged_authority_template_bytes() == TEMPLATE.read_bytes()


def test_template_is_valid_for_a_fresh_installation() -> None:
    doc = parse_authority_document(TEMPLATE.read_bytes(), source=TEMPLATE)
    assert doc.stanzas == {}
    validate_authority_document(doc, Registry(workspaces=()))


def test_commented_workspace_example_works_when_uncommented(tmp_path) -> None:
    text = TEMPLATE.read_text(encoding='utf-8')
    base, example = text.split('# Workspace example (commented out; edit your existing stanza):', 1)
    uncommented = '\n'.join(line[2:] if line.startswith('# ') else '' for line in example.splitlines())
    doc = parse_authority_document((base + uncommented).encode(), source=TEMPLATE)
    registry = Registry(workspaces=(WorkspaceEntry(
        workspace_id='ws-example', display_name='example', root_path=str(tmp_path),
    ),))
    validate_authority_document(doc, registry)
    assert doc.unknown_keys == ()
    stanza = doc.stanzas['ws-example']
    assert stanza.ignore_patterns == (
        'docs/private/', '!/vendor/', '/vendor/*', '!/vendor/our-docs/',
    )
    # The source hint does what its comment says.
    [source] = stanza.sources
    for rel in ('docs/notes/a.md', 'docs/notes/deep/b.md', 'docs/notes/private/c.md', 'docs/notes/d.txt'):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text('# Note\n', encoding='utf-8')
    taken = expand_paths(source.path, source.files, tmp_path)
    assert [path.relative_to(tmp_path).as_posix() for path in taken] == [
        'docs/notes/a.md', 'docs/notes/deep/b.md',
    ]
