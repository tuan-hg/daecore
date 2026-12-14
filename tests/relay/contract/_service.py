"""Run the source CLI with the same offline memory counter as tests/conftest.py."""
import runpy

if __name__ == '__main__':
    from daecore.daemon import operation_hooks

    operation_hooks.install()
    from daecore.memory.records import schema
    from tests._helpers.memory_text import offline_memory_text_window

    schema.memory_text_window = offline_memory_text_window
    runpy.run_module('daecore.cli', run_name='__main__')
