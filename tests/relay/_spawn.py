"""Observe cold-start selection at the public process-spawn boundary."""

from daecore.relay_support import identity, startup


def capture_spawn_commands(monkeypatch, *, timeout=1.0):
    commands = []

    def spawn(command, **kwargs):
        commands.append(command)
        if kwargs['boot_log'] is not None:
            kwargs['boot_log'].close()
        return False, None

    launcher = identity.daecore_home() / 'fixture-launcher'
    launcher.parent.mkdir(parents=True, exist_ok=True)
    launcher.touch()
    monkeypatch.setenv('DAECORE_CLI', str(launcher))
    monkeypatch.setattr('shutil.which', lambda _name: None)
    monkeypatch.setattr(identity, 'read_daemon_health', lambda *_a, **_k: None)
    monkeypatch.setattr(startup, 'spawn_daemon_process', spawn)
    assert startup.maybe_spawn_daemon('127.0.0.1', 1, timeout) is False
    return commands
