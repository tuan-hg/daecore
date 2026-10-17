"""Exercise host configuration beneath the public, full-setup orchestrator."""
from daecore.setup.cli import parse_args, run


def run_host_setup(argv):
    # These isolated host-rendering tests deliberately exercise source code.
    return run(parse_args(['--allow-editable-runtime', *argv]))
