"""Exercise the installed wheel's document decoders with authored fixtures.

Run after installing the attested wheel, with PYTHONPATH unset. This shares the
source suite's fixture bank without putting the source package on sys.path.
It uses a temporary Daecore home and never starts a daemon or loads models. The readers run under the test
suite's own program with a receipt the check supplies: this checks the installed readers, and the platform suites
qualify the operating-system sandbox.
"""
from __future__ import annotations

import importlib.metadata as metadata
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path


def main() -> None:
    import daecore

    root = Path(__file__).resolve().parents[1]
    package = Path(daecore.__file__).resolve().parent
    try:
        distribution = metadata.distribution('daecore')
    except metadata.PackageNotFoundError:
        raise SystemExit('This check requires an installed Daecore wheel; unset PYTHONPATH.') from None
    installed_package = Path(distribution.locate_file('daecore')).resolve()
    direct_url = json.loads(distribution.read_text('direct_url.json') or '{}')
    if package != installed_package or direct_url.get('dir_info', {}).get('editable'):
        raise SystemExit('This check requires the installed Daecore wheel, not a source checkout; unset PYTHONPATH.')
    fixtures = runpy.run_path(str(root / 'tests' / '_helpers' / 'extracted_documents.py'))
    reader = runpy.run_path(str(root / 'tests' / '_helpers' / 'decoder_program.py'))
    results = {}
    with tempfile.TemporaryDirectory(prefix='daecore-formats-') as directory:
        workspace = Path(directory)
        os.environ['DAECORE_HOME'] = str(workspace / 'home')
        # The test reader's enrollment record stays in this folder, not in the user's control folder.
        os.environ['LOCALAPPDATA'] = str(workspace / 'local')
        import hashlib

        from daecore.document_extraction import extract_document
        from daecore.document_extraction.providers import decoder_identity, document_format
        from daecore.documents.native import read_native

        with reader['held_program'](workspace):
            for suffix in ('pdf', 'html', 'htm', 'docx', 'pptx'):
                path = fixtures['html' if suffix == 'htm' else suffix](workspace / f'guide.{suffix}')
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                extracted = extract_document(path, suffix=path.suffix, sha256=digest)
                if extracted.disposition != 'parsed':
                    raise RuntimeError(f'{suffix}: {extracted.disposition}: {extracted.reason}')
                result = read_native(extracted.document, format=document_format(path.suffix),
                                     input_digest=bytes.fromhex(digest), stem=path.stem)
                if fixtures['TEXT'] not in result.document.text:
                    raise RuntimeError(f'{suffix}: the document text is missing')
                located = (unit.location.page or unit.location.slide or unit.location.block for unit in result.units)
                if not result.units or not all(located):
                    raise RuntimeError(f'{suffix}: source locations are missing')
                results[suffix] = {'units': len(result.units),
                                   'provider': decoder_identity(document_format(path.suffix))['provider']}
    packages = ('pypdfium2', 'lxml', 'python-docx', 'python-pptx', 'Pillow', 'XlsxWriter', 'typing_extensions')
    print(json.dumps({'python': sys.version.split()[0], 'package_root': str(package), 'formats': results,
                      'dependencies': {name: {'version': metadata.version(name),
                          'license': metadata.metadata(name).get('License-Expression') or metadata.metadata(name).get('License')}
                          for name in packages}}, indent=2))


if __name__ == '__main__':
    main()
