"""Exercise host configuration beneath the public, full-setup orchestrator."""
from daecore.setup.cli import parse_args, run


def run_host_setup(argv):
    return run(parse_args(argv))
