"""Reference generation follows the same live surface as normal help."""
import importlib.util
from pathlib import Path

from daecore.cli.parser import build_parser
from daecore.cli.parser.surface import command_routes

# Root maintenance scripts and eval/scripts are distinct owners. Import this
# executable by its file so collection order cannot choose the eval package.
_spec = importlib.util.spec_from_file_location('gen_cli_doc', Path(__file__).resolve().parents[2] / 'scripts/gen_cli_doc.py')
gen_cli_doc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_cli_doc)


def test_reference_matches_every_visible_route_and_excludes_hidden_routes():
    content = gen_cli_doc.render()
    for route in command_routes(build_parser()):
        assert (f'## `daecore {route.spelling}`\n' in content) is route.in_normal_help
    assert '--accelerator' not in content
    assert '--confirm-detected' in content
    assert (gen_cli_doc.ROOT / 'docs/cli-reference.md').read_text(encoding='utf-8') == content


def test_reference_detects_a_new_delegated_option_without_another_inventory(monkeypatch):
    original = gen_cli_doc.render()
    parser = gen_cli_doc.build_setup_parser()
    parser.add_argument('--example-new-option', help='A new documented behavior.')
    monkeypatch.setattr(gen_cli_doc, 'build_setup_parser', lambda: parser)
    changed = gen_cli_doc.render()
    assert changed != original
    assert '--example-new-option' in changed and 'A new documented behavior.' in changed
