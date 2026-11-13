"""Exercise host configuration beneath the public, full-setup orchestrator."""
from daecore.setup.cli import parse_args, run


def allow_source_checkout_setup(monkeypatch) -> None:
    """Let setup connect agent apps to Daecore run from this source checkout.

    Setup refuses that outside tests, because every edit to the checkout would
    change what the apps get; tests run Daecore from the checkout by design.
    """
    monkeypatch.setattr('daecore.setup.render.runtime_project_location', lambda dist_name='daecore': None)


def run_host_setup(argv):
    return run(parse_args(list(argv)))
