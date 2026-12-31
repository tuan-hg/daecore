"""Exercise the selected installation's reader without provisioning or repairing it."""
from __future__ import annotations

import json
import runpy
import sys
import tempfile
from pathlib import Path

FIXTURES = Path('tests/_helpers/extracted_documents.py')
FORMATS = ('pdf', 'docx', 'pptx', 'html')
# Keep an independent minimum for each platform. A missing challenge must fail
# even if the candidate also stopped asking for it when it granted the level.
PROTECTIONS = ('read', 'write', 'network', 'process') + (
    ('storage', 'memory', 'parent') if sys.platform == 'win32' else ()
)


def probe(runtime, fixtures):
    """Read the existing receipt first. A normal command can retry a missing measurement."""
    from daecore.document_extraction.binding import installed_decoder, reading_paused
    from daecore.document_extraction.level import RuntimeLevel
    from daecore.paths import home
    from daecore.reader_sandbox.activation import activate_selected

    observed = RuntimeLevel(home(), runtime).observed().state
    result = {'level': observed, 'protections': {}, 'formats': {}}
    if observed != 'held':
        return result
    with activate_selected(daemon=False) as note:
        if note or reading_paused():
            return result
        decoder = installed_decoder()
        if decoder.store.runtime != runtime:
            raise RuntimeError('reader belongs to a different managed runtime')
        # This runs each plain control and its confined challenge anew. Do not
        # let a cached level stand in for a measurement or publish a new one.
        evidence = decoder.program.measure(decoder.store.pool)
        result['protections'] = evidence
        if evidence != dict.fromkeys(PROTECTIONS, 'denied'):
            return result
        with tempfile.TemporaryDirectory(dir=decoder.store.pool) as folder:
            result['formats'] = read_formats(fixtures, Path(folder))
    return result


def read_formats(fixtures, folder):
    """Whether the reader returns the text and the locations of a small document, for each format."""
    results = {}
    for fmt in FORMATS:
        read = fixtures['decoded'](fixtures['sample'](folder / f'guide.{fmt}'))
        results[fmt] = (
            read.disposition == 'parsed' and fixtures['TEXT'] in read.text
            and bool(read.result.units)
            and all(unit.location.page or unit.location.slide or unit.location.block for unit in read.result.units)
        )
    return results


def installed_probe():
    """Called by the managed interpreter. Never import Daecore from the checkout."""
    import daecore
    from daecore.daemon.runtime import current_target
    from daecore.relay_support.runtime_selection import installed_package_root

    runtime = current_target()
    if (runtime is None or runtime != Path(sys.prefix)
            or installed_package_root(runtime) != Path(daecore.__file__).resolve().parent):
        raise RuntimeError('document reader probe did not load the selected installation')
    fixtures = runpy.run_path(str(Path(__file__).resolve().parents[2] / FIXTURES))
    print(json.dumps(probe(runtime, fixtures)))


def exercise(drive):
    """Require complete, content-free evidence from the candidate, never the launcher."""
    from installation_verifier import profiles, runner

    python = drive.active_runtime_python()
    if python is None:
        return runner.check(drive, profiles.READER_SCENARIO, False, passed='',
                            failed='no managed Python was selected for the document reader')
    script = f"import runpy\nrunpy.run_path({str(Path(__file__).resolve())!r})['installed_probe']()"
    outcome = drive.probe_python(script, python=python, timeout=300)
    payload = runner.json_object(outcome) or {}
    protections = payload.get('protections')
    formats = payload.get('formats')
    denied = [key for key in PROTECTIONS if isinstance(protections, dict) and protections.get(key) == 'denied']
    parsed = [fmt for fmt in FORMATS if isinstance(formats, dict) and formats.get(fmt) is True]
    held = payload.get('level') == 'held'
    passed = (outcome.ok and held and protections == dict.fromkeys(PROTECTIONS, 'denied')
              and len(parsed) == len(FORMATS))
    if not passed:
        drive.retain_for_diagnosis(outcome)
    return runner.check(
        drive, profiles.READER_SCENARIO, passed,
        passed='the enrolled reader proved its sandbox and returned text and locations for every format',
        failed='the enrolled reader did not prove its sandbox and all document formats',
        data={**outcome.receipt_evidence(operation='document_reader'), 'held': held,
              'denied': denied, 'parsed': parsed},
        duration_ms=outcome.duration_ms,
    )
