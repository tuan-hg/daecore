"""Reference generation follows the same live surface as normal help."""
import argparse
import importlib.util
from pathlib import Path

import pytest

from daecore.cli.parser.builder import build_parser
from daecore.cli.parser.surface import CommandRoute, RouteKind, advanced_routes, command_routes
from daecore.cli.parser.visibility import VisibilityClass

# `scripts/` is not a package, so import this executable by its file.
_spec = importlib.util.spec_from_file_location('gen_cli_doc', Path(__file__).resolve().parents[2] / 'scripts/gen_cli_doc.py')
gen_cli_doc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_cli_doc)


pytestmark = pytest.mark.ci

def test_every_example_has_its_own_copy_block():
    """Copying one example must not also copy the next, such as a preview and the command it previews."""
    blocks = gen_cli_doc.render().split('```bash\n')[1:]
    assert blocks
    assert [block for block in blocks if block.split('```', 1)[0].count('\n') != 1] == []


def test_reference_lists_every_route_any_help_lists_and_nothing_programs_start():
    content = gen_cli_doc.render()
    routes = command_routes(build_parser())
    listed = advanced_routes(routes)
    for route in routes:
        assert (f'## `daecore {route.spelling}`\n' in content) is (route.in_normal_help or route in listed)
    assert '## `daecore serve`' not in content and '--handover' not in content
    assert '| `--accelerator MODE` | Advanced. ' in content
    assert '--confirm-detected' in content
    assert (gen_cli_doc.ROOT / 'docs/reference/cli.md').read_text(encoding='utf-8') == content


def test_reference_detects_a_new_delegated_option_without_another_inventory(monkeypatch):
    original = gen_cli_doc.render()
    from daecore.setup import cli as setup_cli

    parser = setup_cli.build_parser()
    parser.add_argument('--example-new-option', help='A new documented behavior.')
    monkeypatch.setattr(setup_cli, 'build_parser', lambda: parser)
    changed = gen_cli_doc.render()
    assert changed != original
    assert '--example-new-option' in changed and 'A new documented behavior.' in changed


def test_visible_child_of_hidden_parent_stays_out_of_reference(monkeypatch):
    parser = argparse.ArgumentParser(description='A child description that must stay hidden.')
    child = CommandRoute(
        path=('hidden', 'visible'), kind=RouteKind.LEAF,
        visibility=VisibilityClass.OPERATOR, ancestry=(VisibilityClass.INTERNAL,), handler=None, parser=parser,
    )
    monkeypatch.setattr(gen_cli_doc, 'command_routes', lambda root: (child,))
    content = gen_cli_doc.render()
    assert '## `daecore hidden visible`' not in content
    assert 'A child description that must stay hidden.' not in content
    assert '## `daecore`' in content
