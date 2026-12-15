"""The stable relay copy that every host's MCP configuration launches.

The copy at ``daecore.paths.relay_script_path`` (``relay/mcp_relay.py`` beside the private Python) runs
on an interpreter outside any managed runtime. It must hold the relay of the runtime the pointer selects, because that is the
daemon hosts will reach (:func:`selected_relay_source`); only an installation with no selection yet
publishes the relay this process runs. One rule finds a runtime root's relay (:func:`relay_source`), and
one publisher writes only the bytes it verified.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from daecore import file_probe, relay_payload
from daecore._atomic_file import publish_bytes
from daecore.daemon.runtime import _native_relay, _relay_link
from daecore.daemon.runtime._custody import RuntimeCustodyError, site_package_dirs
from daecore.operation_files import PreimageChanged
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


def running_relay_source() -> Path:
    """The relay module of the ``daecore`` package this process imported.

    Located beside the imported package by the rule the Windows broker launches
    (``relay_support.spawn_broker.relay_artifact_path``), so every installation
    layout the interpreter can import from is covered without a layout rule.
    Raises when the package carries no relay module.
    """
    from daecore.relay_support import spawn_broker

    source = spawn_broker.relay_artifact_path()
    if not file_probe.path_is_file(source):
        raise RuntimeCustodyError(
            f'the running daecore package at {source.parent} has no relay module'
        )
    return source


def _selected_runtime() -> Path | None:
    """Both setup paths must agree with the service, including after recovery."""
    from daecore.paths import home
    from daecore.relay_support.runtime_selection import DaemonRuntimeError, select_runtime

    try:
        return select_runtime(home()).require_target()
    except DaemonRuntimeError as exc:
        raise RuntimeCustodyError(str(exc)) from exc


def selected_relay_source() -> Path:
    """The relay hosts must launch: the selected runtime's, else this process's.

    The shared selection may recover from a broken current pointer. The stable
    relay must carry that selected runtime's wire contract, whichever package
    happens to run setup. Only an installation without managed evidence uses
    the running package. A refused selection never publishes another relay.
    """
    target = _selected_runtime()
    if target is not None:
        return relay_source(target)
    return running_relay_source()


def _require_publication_authority() -> None:
    """Custody publishes host-facing artifacts only under host-integration authority."""
    from daecore.operations.context import require_operation_authority
    from daecore.operations.contract import Authority, Effect

    require_operation_authority(Authority.HOST_INTEGRATION, Effect.MUTATE)


_ANY_DESTINATION = object()
"""Sentinel: the publication does not care what the stable path holds."""


def _approved_payload(source: Path, approved_sha256: str | None) -> bytes:
    """The relay's bytes, read once, and refused when a plan approved other bytes."""
    try:
        payload = source.read_bytes()
    except OSError as exc:
        raise RuntimeCustodyError(f'the runtime relay is unreadable: {exc}') from exc
    if approved_sha256 is not None and hashlib.sha256(payload).hexdigest() != approved_sha256:
        raise RuntimeCustodyError(
            f'the relay at {source} changed after the approved plan froze it'
        )
    return payload


def _replacement_terms(expected_destination_sha256: object) -> dict:
    """What the stable copy must hold for a publication to replace it: anything, nothing, or one digest."""
    if expected_destination_sha256 is _ANY_DESTINATION:
        return {}
    if expected_destination_sha256 is None:
        return {'overwrite': False}
    return {'replaces': expected_destination_sha256}


def _publish_relay(
    source: Path,
    *,
    approved_sha256: str | None = None,
    expected_destination_sha256: object = _ANY_DESTINATION,
) -> Path:
    """Read ``source`` once, verify it, and atomically publish those bytes.

    ``approved_sha256`` pins the publication to bytes a plan already approved:
    a source that changed in between is refused, never published.
    ``expected_destination_sha256`` pins it to the stable copy the plan saw
    (``None`` for no copy), refusing to overwrite a copy another writer
    published meanwhile; the comparison happens at the replace itself, after
    the new bytes are staged. Callers hold publication authority before
    resolving ``source``.
    """
    payload = _approved_payload(source, approved_sha256)
    dest = relay_script_path()
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise RuntimeCustodyError(
            f'cannot prepare the stable relay destination: {exc}'
        ) from exc
    try:
        published = publish_bytes(dest, payload, **_replacement_terms(expected_destination_sha256))
    except PreimageChanged:
        published = False
    except OSError as exc:
        raise RuntimeCustodyError(
            f'could not atomically publish the stable relay to {dest}: {exc}'
        ) from exc
    if not published:
        raise RuntimeCustodyError(
            f'the stable relay copy at {dest} changed after the plan was approved'
        )
    return dest


def native_relay_command(*, verify_selected: bool = False) -> tuple[str, ...]:
    """Return the permanent command. Require a matching installation before setup writes it."""
    directory = relay_script_path().parent / 'native'
    if verify_selected:
        selected = _selected_runtime()
        if selected is None:
            raise RuntimeCustodyError('no runtime selected for the bundled relay')
        problem = _native_relay.inspect(selected, relay_source(selected), directory, [], required=True)
        if problem:
            raise RuntimeCustodyError(problem)
    return str(directory / 'active' / relay_payload.PROGRAM), '--managed', str(directory)


def matches_native_relay(image: str, arguments: list[str]) -> bool:
    """Status may see the original command or the physical program of an older live connection."""
    command, flag, directory = native_relay_command()
    if len(arguments) != 2 or arguments[0] != flag or Path(arguments[1]) != Path(directory):
        return False
    path = Path(image)
    return path.is_absolute() and (path == Path(command) or (
        path.parent.parent == Path(directory) and _relay_link.slot_name(path.parent.name)
        and path.name == relay_payload.PROGRAM
    ))


def publish_native_relay(root: Path) -> None:
    """Prepare the bundled command on first activation, independently of host setup."""
    _require_publication_authority()
    _native_relay.publish(root, relay_source(root), relay_script_path().parent / 'native')


def publish_relay(root: Path) -> Path:
    """Publish the runtime root's relay to the stable path hosts launch.

    Requires ``Authority.HOST_INTEGRATION`` / ``Effect.MUTATE`` before anything
    is read. The update transaction publishes it immediately before every
    runtime flip, so a relay-code change ships with the daemon the pointer is
    about to select; a rolled-back update republishes the predecessor's relay
    the same way; ``daecore update`` republishes the selected runtime's relay
    when the copy fell behind.

    The script and the bundled command each switch as a unit. The update
    journal reconciles both with the runtime after an interruption between
    writes. This function never changes the runtime pointer.
    """
    _require_publication_authority()
    source = relay_source(root)
    _native_relay.publish(root, source, relay_script_path().parent / 'native')
    return _publish_relay(source)


def publish_selected_relay(
    *,
    approved_sha256: str,
    expected_destination_sha256: str | None,
) -> Path:
    """Publish :func:`selected_relay_source` only if the plan still holds.

    Setup freezes the relay bytes in the plan the operator approves, then
    publishes through this call: the source is read once, its digest compared
    with ``approved_sha256``, and exactly that buffer written, so a relay that
    changed between approval and publication is refused instead of reaching
    every host. ``expected_destination_sha256`` is the digest of the stable
    copy the plan saw (``None`` when it saw none): a copy that another writer
    published meanwhile is refused too, never silently overwritten. Authority
    and atomicity are those of :func:`publish_relay`.
    """
    _require_publication_authority()
    return _publish_relay(
        selected_relay_source(),
        approved_sha256=approved_sha256,
        expected_destination_sha256=expected_destination_sha256,
    )
