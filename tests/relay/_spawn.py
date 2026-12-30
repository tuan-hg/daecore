"""Observe cold-start selection at the public process-spawn boundary."""
import pytest

from daecore.relay_support import home_location, identity, spawn_broker, spawn_launch, startup


def capture_spawn_commands(*, timeout=1.0):
    """Run one relay cold start up to process spawn and return the commands it would run.

    The patches last only for this call and the fixture launcher is removed
    afterwards, so the caller's later steps see the real environment.
    """
    commands = []

    def spawn(command, **kwargs):
        commands.append(command)
        if kwargs['boot_log'] is not None:
            kwargs['boot_log'].close()
        return False, None

    launcher = home_location.daecore_home() / 'fixture-launcher'
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.touch()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setenv('DAECORE_CLI', str(launcher))
            patch.setattr(spawn_broker, 'find_executable', lambda _name: None)
            patch.setattr(identity, 'read_daemon_health', lambda *_a, **_k: None)
            patch.setattr(spawn_launch, 'spawn_daemon_process', spawn)
            assert startup.maybe_spawn_daemon('127.0.0.1', 1, timeout) is False
    finally:
        launcher.unlink()
    return commands
