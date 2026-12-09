"""Report when the storage engine bundled in the core is behind its upstream releases.

``core/build_backend.py`` names SQLCipher by source commit, its Python driver by
archive address and OpenSSL by Conan recipe. Dependabot reads none of them, and
they change only with a core release, so a scheduled run of this check is what
says that one fell behind. It compares within the release line a pin is on: a
new major line of SQLCipher or a new OpenSSL series is a planned change, listed
as a note and never as a failure.

    python scripts/check_engine_pins.py

Exit status 1 means at least one pin is behind; the lines say which.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / 'core' / 'build_backend.py'
DRIVER_INDEX = 'https://pypi.org/pypi/sqlcipher3/json'
CIPHER_REPOSITORY = 'https://github.com/sqlcipher/sqlcipher'
OPENSSL_RECIPE = 'https://raw.githubusercontent.com/conan-io/conan-center-index/master/recipes/openssl/3.x.x/conandata.yml'

Version = tuple[int, ...]


def version(text: str) -> Version:
    return tuple(int(part) for part in text.split('.'))


def dotted(value: Version) -> str:
    return '.'.join(str(part) for part in value)


def pinned(source: str) -> dict[str, str]:
    """The driver version, SQLCipher commit and OpenSSL version that the build file names."""
    names = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ('WRAPPER', 'CIPHER', 'OPENSSL'):
                names[node.targets[0].id] = ast.literal_eval(node.value)
    driver = re.search(r'/sqlcipher3-(\d+(?:\.\d+)+)\.tar\.gz$', names['WRAPPER'][0])
    cipher = re.search(r'/tar\.gz/([0-9a-f]{40})$', names['CIPHER'][0])
    openssl = re.fullmatch(r'openssl/(\d+\.\d+\.\d+)#[0-9a-f]+', names['OPENSSL'])
    if not (driver and cipher and openssl):
        raise ValueError('core/build_backend.py no longer names its sources in the form this check reads')
    return {'driver': driver.group(1), 'cipher_commit': cipher.group(1), 'openssl': openssl.group(1)}


def release_tags(listing: str) -> dict[Version, str]:
    """SQLCipher's ``vX.Y.Z`` tags and the commit each names, from ``git ls-remote --tags``."""
    plain, peeled = {}, {}
    for line in listing.splitlines():
        commit, _, ref = line.partition('\t')
        tag = re.fullmatch(r'refs/tags/v(\d+\.\d+\.\d+)(\^\{\})?', ref)
        if tag:
            (peeled if tag.group(2) else plain)[version(tag.group(1))] = commit
    if not plain and not peeled:
        raise ValueError('the SQLCipher repository lists no release tag in the form this check reads')
    return plain | peeled


def recipe_versions(recipe: str) -> list[Version]:
    """The OpenSSL versions Conan Center's recipe offers; it keeps one patch release of each series."""
    found = re.findall(r'^ +"?(\d+\.\d+\.\d+)"?:[ \t]*(?:#.*)?$', recipe, re.MULTILINE)
    if not found:
        raise ValueError('the OpenSSL recipe lists no version in the form this check reads')
    return sorted({version(item) for item in found})


def compare(pins: dict[str, str], driver: str, tags: dict[Version, str],
            openssl: list[Version]) -> tuple[list[str], list[str]]:
    """What is behind, and what is only worth knowing."""
    behind, notes = [], []
    if version(driver) > version(pins['driver']):
        behind.append(f'sqlcipher3 {pins["driver"]} is pinned; {driver} is released')
    current = next((found for found, commit in tags.items() if commit == pins['cipher_commit']), None)
    if current is None:
        behind.append(f'the pinned SQLCipher commit {pins["cipher_commit"][:12]} is not a release tag')
    else:
        line = max(found for found in tags if found[0] == current[0])
        if line > current:
            behind.append(f'SQLCipher {dotted(current)} is pinned; {dotted(line)} is released')
        newest = max(tags)
        if newest[0] > current[0]:
            notes.append(f'SQLCipher {dotted(newest)} starts a new major line')
    held = version(pins['openssl'])
    series = [found for found in openssl if found[:2] == held[:2]]
    if series and max(series) > held:
        behind.append(f'OpenSSL {pins["openssl"]} is pinned; Conan Center offers {dotted(max(series))}')
    if held not in openssl:
        notes.append(f'Conan Center\'s current recipe no longer lists OpenSSL {pins["openssl"]}')
    return behind, notes


def _fetch(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode('utf-8')


def main() -> int:
    pins = pinned(BUILD.read_text(encoding='utf-8'))
    listing = subprocess.run(['git', 'ls-remote', '--tags', CIPHER_REPOSITORY], check=True, text=True,
                             capture_output=True, timeout=120).stdout
    behind, notes = compare(pins, json.loads(_fetch(DRIVER_INDEX))['info']['version'], release_tags(listing),
                            recipe_versions(_fetch(OPENSSL_RECIPE)))
    lines = [f'Behind: {line}.' for line in behind] + [f'Note: {line}.' for line in notes]
    lines.append('The bundled storage engine is behind upstream.' if behind
                 else 'The bundled storage engine is current within its release lines.')
    print('\n'.join(lines))
    summary = os.environ.get('GITHUB_STEP_SUMMARY')
    if summary:
        with open(summary, 'a', encoding='utf-8') as handle:
            handle.write('\n'.join(f'- {line}' for line in lines) + '\n')
    return 1 if behind else 0


if __name__ == '__main__':
    sys.exit(main())
