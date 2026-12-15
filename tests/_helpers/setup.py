"""Exercise host configuration beneath the public, full-setup orchestrator."""
from pathlib import Path

from daecore.daemon import runtime
from daecore.paths import home
from daecore.relay_payload import RelayCommand
from daecore.relay_support.runtime_selection import select_runtime
from daecore.setup.cli import parse_args, run


def allow_source_checkout_setup(monkeypatch) -> None:
    """Let setup connect agent apps to Daecore run from this source checkout.

    Setup refuses that outside tests, because every edit to the checkout would
    change what the apps get; tests run Daecore from the checkout by design.
    """
    monkeypatch.setattr('daecore.setup.render.runtime_project_location', lambda dist_name='daecore': None)
    selected = runtime.selected_native_relay

    def checkout():
        # Template tests have no installation. Managed and damaged installs
        # always take the real selection path, including its refusal.
        actual = selected()
        if actual is not None or select_runtime(home()).require_target() is not None:
            return actual
        command = runtime.native_relay_command()
        return RelayCommand(Path(__file__).resolve().parents[2], Path(command[-1]) / ('a' * 64), command)

    monkeypatch.setattr(runtime, 'selected_native_relay', checkout)


def run_host_setup(argv):
    return run(parse_args(list(argv)))
