"""Exercise the installed wheel's document decoders with authored fixtures.

Run after installing the attested wheel, with PYTHONPATH unset. This shares the
source suite's fixture bank without putting the source package on sys.path.
It uses a temporary Daecore home and never starts a daemon or loads models.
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
    results = {}
    with tempfile.TemporaryDirectory(prefix='daecore-formats-') as directory:
        workspace = Path(directory)
        os.environ['DAECORE_HOME'] = str(workspace / 'home')
        from daecore.parsers.auto import parse_auto_outcome

        for suffix in ('pdf', 'html', 'htm', 'docx', 'pptx'):
            path = fixtures['html' if suffix == 'htm' else suffix](workspace / f'guide.{suffix}')
            outcome = parse_auto_outcome(path, 'guides', {}, workspace)
            if outcome.disposition != 'parsed' or fixtures['TEXT'] not in outcome.input_text:
                raise RuntimeError(f'{suffix}: {outcome.disposition}: {outcome.reason}')
            if not outcome.chunks or not all(chunk['metadata']['source_document']['locations'] for chunk in outcome.chunks):
                raise RuntimeError(f'{suffix}: source locations are missing')
            results[suffix] = {'chunks': len(outcome.chunks), 'provider': outcome.extraction['provider']}
    packages = ('pypdf', 'lxml', 'python-docx', 'python-pptx', 'Pillow', 'XlsxWriter', 'typing_extensions')
    print(json.dumps({'python': sys.version.split()[0], 'package_root': str(package), 'formats': results,
                      'dependencies': {name: {'version': metadata.version(name),
                          'license': metadata.metadata(name).get('License-Expression') or metadata.metadata(name).get('License')}
                          for name in packages}}, indent=2))


if __name__ == '__main__':
    main()
