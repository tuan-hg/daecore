"""Keep a verified, stable connection command outside the rotating app environment."""
from __future__ import annotations

from pathlib import Path

from daecore import file_probe, relay_payload
from daecore._atomic_file import publish_bytes
from daecore.daemon.runtime import _native_relay
from daecore.daemon.runtime._custody import RuntimeCustodyError, site_package_dirs
from daecore.paths import relay_script_path


def relay_source(root: Path) -> Path:
    """Locate ``daecore/relay.py`` inside a managed runtime root by path.

    A managed runtime is a virtual environment; its relay sits under
    site-packages. Raises :class:`RuntimeCustodyError` when the root holds no
    relay, so a publication can never fall back to whatever relay this process
    happens to have imported.
    """
    for site in site_package_dirs(root):
        candidate = site / 'daecore' / 'relay.py'
        if file_probe.path_is_file(candidate):
            return candidate
    raise RuntimeCustodyError(
        f'the runtime at {root} does not contain daecore/relay.py'
    )


def _selected_runtime() -> Path | None:
    """Both setup paths must agree with the service, including after recovery."""
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import DaemonRuntimeError, select_runtime

    try:
        return select_runtime(home()).require_target()
    except DaemonRuntimeError as exc:
        raise RuntimeCustodyError(str(exc)) from exc


def _require_publication_authority() -> None:
    """Custody publishes host-facing artifacts only under host-integration authority."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)


def selected_native_relay() -> relay_payload.RelayCommand | None:
    """Bind setup to both the selected runtime and its verified relay folder."""
    selected = _selected_runtime()
    if selected is None:
        return None
    slot = _native_relay.inspect(selected, relay_source(selected), relay_script_path().parent / 'native', [])
    return relay_payload.RelayCommand(selected, slot, native_relay_command()) if slot is not None else None


def native_relay_command() -> tuple[str, str, str]:
    """The stable host command. Status also recognizes it while the service is down."""
    directory = relay_script_path().parent / 'native'
    return str(directory / 'active' / relay_payload.PROGRAM), '--managed', str(directory)


def matches_native_relay(image: str, arguments: list[str]) -> bool:
    """Status may see the original command or the physical program of an older live connection."""
    command, flag, directory = native_relay_command()
    if len(arguments) == 4 and arguments[2] == '--console' and relay_payload.slot_name(arguments[3]):
        arguments = arguments[:2]
    if len(arguments) != 2 or arguments[0] != flag or Path(arguments[1]) != Path(directory):
        return False
    path = Path(image)
    return path.is_absolute() and (path == Path(command) or (
        path.parent.parent == Path(directory) and relay_payload.slot_name(path.parent.name)
        and path.name == relay_payload.PROGRAM
    ))


def publish_relay(root: Path) -> Path:
    """Select one complete connection folder before the app switch.

    Only a rollback to an earlier app can need its standalone script.
    The current app never installs its private startup helper as a host command.
    """
    _require_publication_authority()
    source = relay_source(root)
    previous = relay_script_path()
    slot = _native_relay.publish(root, source, previous.parent / 'native')
    if slot is not None:
        return slot / relay_payload.PROGRAM
    try:
        payload = source.read_bytes()
    except OSError as exc:
        raise RuntimeCustodyError(f'the runtime relay is unreadable: {exc}') from exc
    try:
        previous.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeCustodyError(f'cannot prepare the stable relay destination: {exc}') from exc
    try:
        if not publish_bytes(previous, payload):
            raise RuntimeCustodyError('the predecessor relay could not be restored')
    except OSError as exc:
        raise RuntimeCustodyError(f'could not atomically publish the stable relay to {previous}: {exc}') from exc
    return previous
