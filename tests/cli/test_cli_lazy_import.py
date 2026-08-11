"""Building CLI dispatch metadata must not import command owners."""
import argparse
import importlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from daecore.cli.parser import _build_command_handlers, build_parser
from daecore.cli.parser.handlers import LazyHandler

SRC = Path(__file__).resolve().parents[2] / 'src'


def _parser_tree(parser: argparse.ArgumentParser):
    yield parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                yield from _parser_tree(child)


def _lazy_handlers():
    handlers = list(_build_command_handlers().values())
    for parser in _parser_tree(build_parser()):
        handlers.extend(parser._defaults.values())
    return [handler for handler in handlers if isinstance(handler, LazyHandler)]


class CliLazyImportTests(unittest.TestCase):
    def test_handler_table_does_not_import_command_owners(self) -> None:
        script = (
            'import json, sys\n'
            'from daecore.cli.parser import _build_command_handlers\n'
            '_build_command_handlers()\n'
            'owners = [\n'
            '  "daecore.cli.absorb_commands",\n'
            '  "daecore.cli.setup_commands",\n'
            '  "daecore.cli.update_commands",\n'
            '  "daecore.cli.memory_commands",\n'
            '  "daecore.cli.retrieval_commands.refresh",\n'
            '  "daecore.memory.store",\n'
            '  "numpy",\n'
            '  "sqlite_vec",\n'
            ']\n'
            'print(json.dumps([name for name in owners if name in sys.modules]))\n'
        )
        env = dict(os.environ)
        env['PYTHONPATH'] = str(SRC)
        result = subprocess.run(
            [sys.executable, '-c', script],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        self.assertEqual(json.loads(result.stdout), [])

    def test_every_deferred_handler_resolves_to_a_callable(self) -> None:
        bindings = {
            (handler.module, handler.name)
            for handler in _lazy_handlers()
        }

        self.assertTrue(bindings)
        for module_name, attribute_name in sorted(bindings):
            owner = importlib.import_module(f'daecore.cli.{module_name}')
            target = getattr(owner, attribute_name)
            self.assertTrue(
                callable(target),
                f'{module_name}:{attribute_name} is not callable',
            )
