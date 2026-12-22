"""Move synthetic memories between encrypted homes with the selected release runtime."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import closing
from pathlib import Path

SHARED = 'The lorvesta panel keeps the original machine calibration.'
TOKEN = 'navridel'
INCOMING = f'The {TOKEN} route links Montréal and Zürich.'


def _command(name):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    operation, = CLI_ENTRYPOINT_OPERATION_TYPES[f'memory {name}']
    return operation_scope(operation, initiator=Initiator.CLI)


def send(folder):
    """Run in a fresh process so cached paths and key custody cannot follow the receiver."""
    from daecore.config import load_config
    from daecore.daemon import operation_hooks
    from daecore.memory.store import MemoryStore
    from daecore.transfer.export import export_memories

    operation_hooks.install()
    config = load_config()
    source = folder / 'source'
    if Path(config.memory_root).parent != source:
        raise RuntimeError('export did not select the isolated source')
    source.mkdir(mode=0o700)
    with closing(MemoryStore(config)) as store:
        local = store.remember(SHARED).record
        incoming = store.remember(INCOMING).record

    previews, codes = [], []

    def approve(preview):
        previews.append(preview.manifest.export_id)
        return preview.manifest.counts['records'] == 2

    with _command('export'):
        saved = export_memories(config, folder=folder, approve=approve, show_code=lambda code, _: codes.append(code))
    if (not saved.ok or saved.cleanup_incomplete or previews != [saved.export_id] or len(codes) != 1
            or saved.path.parent != folder or saved.path.stat().st_size != saved.total_bytes):
        raise RuntimeError(f'export or its preview failed ({saved.refusal_code})')
    # Only the receiving process owns this pipe. Never pass the code to the verifier or its transcript.
    print(saved.export_id, incoming.id, incoming.incarnation_id, local.id, codes[0].reveal())


def round_trip(folder):
    """Check publication and replay against the destination's durable records."""
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore
    from daecore.transfer.export_file import ExportCode
    from daecore.transfer.import_flow import import_memories

    folder.mkdir(mode=0o700)
    control = str(folder / 'control')
    env = dict(os.environ, DAECORE_HOME=str(folder / 'source'), LOCALAPPDATA=control, XDG_STATE_HOME=control)
    child = subprocess.run(
        [sys.executable, '-c', _script('send', folder)], cwd=folder, env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=300, check=True,
    )
    export_id, incoming, incarnation, shared, code = child.stdout.decode('ascii').split()
    path, = folder.glob('*.daecore')
    contents = path.read_bytes()
    if not contents.startswith(b'DAECOREX') or INCOMING.encode() in contents or code.encode() in contents:
        raise RuntimeError('the transfer file lacked its header or exposed the memory or code')
    config = load_config()
    with closing(MemoryStore(config, create=False, recovery_ro=True)) as store:
        local = store.get(shared)
        if local is None or local.content != SHARED or store.get(incoming) is not None:
            raise RuntimeError('destination must hold only the shared member of this export')

    previews = []

    def approve(preview):
        previews.append((preview.manifest.export_id, preview.new_records, preview.already_here))
        return previews == [(export_id, 1, 1)]

    def receive(*, delete):
        attempts = []

        def enter(attempt, reason):
            attempts.append((attempt, bool(reason)))
            if not delete and attempt == 1:
                wrong = ExportCode.generate()
                while wrong.reveal() == code:
                    wrong = ExportCode.generate()
                return wrong.reveal()
            return code

        with _command('import'):
            result = import_memories(
                config, file=path, enter_code=enter, approve=approve,
                offer_delete=lambda *_: delete,
            )
        # Name what failed, never the result itself: this text reaches the transcript.
        failed = [name for name, bad in (
            ('refused', not result.ok), ('unverified', not result.verified),
            ('another export', result.export_id != export_id), ('cleanup incomplete', bool(result.cleanup_incomplete)),
        ) if bad]
        if failed:
            raise RuntimeError(f'import failed: {", ".join(failed)} ({result.refusal_code})')
        if attempts != ([(1, False)] if delete else [(1, False), (2, True)]):
            raise RuntimeError('the importer did not reject a wrong code and accept the export code')
        return result

    added = receive(delete=False)
    if (previews != [(export_id, 1, 1)] or added.counts['records'] != 1 or added.already_here != 1
            or added.file_disposition != 'kept' or path.read_bytes() != contents):
        raise RuntimeError('import did not publish the approved addition and keep the export')
    receipt = added.path.read_bytes()
    saved = json.loads(receipt)
    if (saved['export_id'] != export_id or saved['manifest_digest'] != added.manifest_digest
            or saved['verified'] is not True or saved['publication_identity']['counts'] != added.counts):
        raise RuntimeError('the durable result does not describe this import')
    replay = receive(delete=True)
    if (replay.counts != dict.fromkeys(added.counts, 0) or replay.already_here != 2
            or replay.path != added.path or replay.path.read_bytes() != receipt
            or replay.file_disposition != 'deleted' or path.exists()):
        raise RuntimeError('replay changed the publication or failed to delete the approved file')
    with closing(MemoryStore(config, create=False, recovery_ro=True)) as store:
        kept, arrived = store.get(shared), store.get(incoming)
        events = store.list_events()
        if (kept.incarnation_id != local.incarnation_id or arrived.incarnation_id != incarnation
                or sum(e.record_id == incoming and e.event_type.value == 'arrived' for e in events) != 1
                or sum(e.record_id == shared and e.is_duplicate_arrival for e in events) != 1):
            raise RuntimeError('import or replay changed a memory identity or its arrival history')
    return {'incoming': incoming, 'shared': shared}


def _script(name, folder):
    return (f"import runpy, pathlib\nrunpy.run_path({str(Path(__file__).resolve())!r})"
            f"[{name!r}](pathlib.Path({str(folder)!r}))")


def installed_probe(folder):
    import daecore
    from daecore.daemon import operation_hooks
    from daecore.daemon.runtime import current_target
    from daecore.relay_support.runtime_selection import installed_package_root

    runtime = current_target()
    if runtime != Path(sys.prefix) or installed_package_root(runtime) != Path(daecore.__file__).resolve().parent:
        raise RuntimeError('transfer did not load the selected installation')
    operation_hooks.install()
    print(json.dumps(round_trip(folder)))


def exercise(drive):
    """Require exact public inspection of both memories and ranked search for the arrival."""
    from installation_verifier import daemon_readiness, memory_readback, profiles, runner

    scenario = profiles.TRANSFER_SCENARIO
    python = drive.active_runtime_python()
    if python is None:
        return runner.check(drive, scenario, False, passed='', failed='no managed runtime for memory transfer')
    for command, path in (('export', drive.box.root), ('import', drive.box.root / 'unattended.daecore')):
        refused = drive.run('memory', command, str(path), '--json', accept=(2,))
        reason = runner.json_object(refused) or {}
        if refused.returncode != 2 or reason.get('ok') is not False or reason.get('refusal_code') != 'usage':
            drive.retain_for_diagnosis(refused)
            return runner.check(drive, scenario, False, passed='',
                                failed=f'memory {command} did not refuse unattended use')
    seed = drive.run('remember', SHARED, '--json')
    shared = (runner.json_object(seed) or {}).get('memory_id')
    if not seed.ok or not isinstance(shared, str) or not shared:
        return runner.check(drive, scenario, False, passed='', failed='could not seed the local duplicate')
    script = _script('installed_probe', drive.box.root / 'transfer')
    probe = drive.probe_python(script, python=python, timeout=1200)
    result = runner.json_object(probe) or {}
    incoming = result.get('incoming')
    if not (probe.ok and result.get('shared') == shared and isinstance(incoming, str)
            and incoming and incoming != shared):
        drive.retain_for_diagnosis(probe)
        return runner.check(drive, scenario, False, passed='', failed='export, import or replay proof failed',
                            data=probe.receipt_evidence(operation='memory_transfer'))

    def exact(reference, content):
        answer = drive.run('search', '--inspect', reference, '--json')
        matches = answer.ok and memory_readback.exact_memory_matches(runner.json_object(answer) or {}, reference, content)
        if not matches:
            drive.retain_for_diagnosis(answer)
        return matches

    # Import can stop the service. Inspection establishes demand before the first model-backed search.
    local_ok, arrival_ok = exact(shared, SHARED), exact(incoming, INCOMING)
    status, ready, readiness = daemon_readiness.wait_for_daemon_readiness(drive, require_resident=False)
    if not ready:
        drive.retain_for_diagnosis(status)
        return runner.check(drive, scenario, False, passed='', failed='recall did not become ready after import',
                            data=readiness)
    search, ranked, evidence = memory_readback.memory_search_readback(drive, token=TOKEN, ranked_reference=incoming)
    if not ranked:
        drive.retain_for_diagnosis(search)
    return runner.check(
        drive, scenario, ranked and local_ok and arrival_ok,
        passed='the encrypted transfer added one searchable memory, kept the local duplicate and replayed once',
        failed='the transferred or local memory could not be read back',
        data={'transfer': probe.receipt_evidence(operation='memory_transfer'), 'search': evidence, 'ready': readiness,
              'local_exact': local_ok, 'arrival_exact': arrival_ok, 'ranked': ranked},
        duration_ms=probe.duration_ms,
    )
