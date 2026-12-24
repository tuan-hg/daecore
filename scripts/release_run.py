#!/usr/bin/env python3
"""Carry one release build from its rehearsal to its publication.

A GitHub pre-release takes the app files tested on main, rehearses them on TestPyPI and
records a receipt; converting the pre-release into a release publishes exactly
those files. The release workflows call this script between those events:

    gate             the commit passed ci-gate in a completed tests run on main
    app-wheel        select this runner's tested Daecore wheel
    profile-wheel    choose the one core wheel the installed verifier must exercise
    verify-profile   the tagged files match all the installed verifier's passing CI receipts
    stable           a final release carries a plain X.Y.Z tag
    receipt          record what a rehearsal proved, once it has proved it
    fetch-rehearsal  download the one rehearsed build of this release and check it
    readback         an index serves exactly these files, byte for byte
    precheck         files already on PyPI are these files, so a retry only adds
    core-wheels      the core wheels core.lock names, from PyPI or the core pre-release
    core-ready       PyPI already serves every core wheel core.lock names
    update-baselines the earlier releases this build must update from, with their files

Before tagging, run the gate locally against the commit you are about to tag,
with --locked-core for a Daecore release:

    GH_TOKEN=$(gh auth token) python scripts/release_run.py gate --repo tuan-hg/daecore --sha <commit> --locked-core

The script uses only the standard library, so a runner needs nothing installed.
Network access goes through ``_fetch`` alone, which the tests replace.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import io
import json
import lzma
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from installation_verifier.release_evidence import read_release_receipt, verify_release_evidence

ROOT = Path(__file__).resolve().parents[1]
API = 'https://api.github.com'
INDEXES = {'pypi': 'https://pypi.org', 'testpypi': 'https://test.pypi.org'}
RECEIPT = 'rehearsal-receipt.json'
RECEIPT_VERSION = 1
# Runs whose ci-gate verdict belongs to the commit itself. A pull-request run
# tests a merge with main, and a Dependabot one may skip the platform jobs.
GATE_EVENTS = frozenset({'push', 'schedule', 'workflow_dispatch'})
# The tests job that gathers the wheels core.lock names, as GitHub reports it.
LOCKED_CORE_JOB = 'locked core wheels'
# The CI runner, platform.system() in its receipt and the core it must install.
PROFILE_RUNNERS = {
    'windows-latest': ('Windows', '*win_amd64.whl'),
    'macos-latest': ('Darwin', '*macosx*arm64.whl'),
    'ubuntu-latest': ('Linux', '*manylinux*x86_64.whl'),
}
STABLE_TAG = re.compile(r'(?:core-)?v(\d+\.\d+\.\d+)')
CORE_HASH = re.compile(r'--hash=sha256:([0-9a-f]{64})')
# The oldest release that a newer Daecore updates from. Nothing here serves an earlier one.
UPDATE_FLOOR = '0.3.14'
FLOOR_RECORD = ROOT / 'tests' / 'fixtures' / 'update_floor' / f'release-custody-{UPDATE_FLOOR}.json.xz'


class ReleaseRunError(RuntimeError):
    """A release step must stop; the message says why and what to do."""


class Unavailable(ReleaseRunError):
    """The server could not answer now; asking again later may succeed."""


class NotFound(Unavailable):
    """The server answered 404, which an index also does while it catches up."""


class NoRehearsal(ReleaseRunError):
    """GitHub keeps no rehearsed build of a release: it never had one, or 90 days have passed."""


def _fetch(url: str, token: str | None = None) -> bytes:
    """GET a URL. The token never follows a redirect to another host."""
    request = urllib.request.Request(url, headers={'User-Agent': 'daecore-release'})
    if url.startswith(API):
        request.add_header('Accept', 'application/vnd.github+json')
        request.add_header('X-GitHub-Api-Version', '2022-11-28')
        if token:
            request.add_unredirected_header('Authorization', f'Bearer {token}')
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise NotFound(f'not found: {url}') from exc
        if exc.code == 429 or exc.code >= 500:
            raise Unavailable(f'{url} answered HTTP {exc.code}') from exc
        raise ReleaseRunError(f'{url} answered HTTP {exc.code}') from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise Unavailable(f'{url} could not be reached: {exc}') from exc


def _json(url: str, token: str | None = None):
    return json.loads(_fetch(url, token))


def _pages(path: str, key: str | None, token: str | None):
    """Every item of a paginated GitHub list, which some answers hold under ``key``."""
    page = 1
    while True:
        separator = '&' if '?' in path else '?'
        answer = _json(f'{API}{path}{separator}per_page=100&page={page}', token)
        items = answer if key is None else answer[key]
        yield from items
        if len(items) < 100:
            return
        page += 1


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def distributions(directory: Path) -> dict[str, str]:
    """SHA-256 of every wheel and source archive under ``directory``, by file name.

    Other files, such as the attestations the publisher writes beside the
    packages, are not distributions and are left out.
    """
    found: dict[str, str] = {}
    for path in sorted(directory.rglob('*')):
        if path.is_file() and (path.name.endswith('.whl') or path.name.endswith('.tar.gz')):
            if path.name in found:
                raise ReleaseRunError(f'two files are named {path.name}')
            found[path.name] = _sha256(path.read_bytes())
    return found


def _output(**values: object) -> None:
    """Report values to the workflow and the log."""
    lines = [f'{key}={value}' for key, value in values.items()]
    print('\n'.join(lines))
    if path := os.environ.get('GITHUB_OUTPUT'):
        with open(path, 'a', encoding='utf-8') as output:
            output.write('\n'.join(lines) + '\n')


# --- ci-gate ---------------------------------------------------------------

def gate(repo: str, sha: str, token: str | None, *, workflow: str = 'tests.yml',
         locked_core: bool = False) -> dict:
    """The newest completed tests run on main for ``sha``, whose ci-gate passed.

    Only the newest qualifying run counts: a later failure on the same commit
    is newer evidence than an earlier pass. A cancelled run counts as no pass,
    which is what a superseded push leaves behind.

    ``locked_core`` also requires that the run gathered the wheels ``core.lock``
    names and passed the installed profile on every platform. Only the app
    publishes from that evidence. Core builds its own files on its tag.
    """
    runs = [run for run in _pages(f'/repos/{repo}/actions/workflows/{workflow}/runs?head_sha={sha}',
                                  'workflow_runs', token)
            if run['event'] in GATE_EVENTS and run['head_branch'] == 'main'
            and run['head_sha'] == sha and run['status'] == 'completed']
    if not runs:
        raise ReleaseRunError(
            f'commit {sha} has no completed tests run on main. Push it, let its run finish, '
            'or run the tests workflow on it, then try again.')
    newest = max(runs, key=lambda run: (run['run_started_at'], run['id']))
    # A failed-jobs rerun carries successful dependencies from earlier attempts.
    jobs = {job['name']: job['conclusion'] for job in _pages(
        f'/repos/{repo}/actions/runs/{newest["id"]}/jobs?filter=latest', 'jobs', token)}
    verdict = jobs.get('ci-gate')
    if verdict != 'success':
        raise ReleaseRunError(
            f'ci-gate did not pass in the newest tests run for {sha} ({verdict or "no ci-gate job"}): '
            f'{newest["html_url"]}. Re-run that workflow on the commit before releasing it.')
    if locked_core and jobs.get(LOCKED_CORE_JOB) != 'success':
        raise ReleaseRunError(
            f'the tests run for {sha} did not use the core that core.lock names: {newest["html_url"]}. '
            'Check the app pin and all three wheel hashes, then run tests on main before tagging.')
    if locked_core:
        for runner in PROFILE_RUNNERS:
            if jobs.get(profile_job(runner)) != 'success':
                raise ReleaseRunError(f'the installed release verifier did not pass on {runner} in {newest["html_url"]}')
    return newest


def profile_job(runner: str) -> str:
    return f'installed release verifier / release profile ({runner})'


def profile_wheel(core_dir: Path, runner: str) -> Path:
    """Select the same core at installation and publication."""
    wheels = list(core_dir.glob(PROFILE_RUNNERS[runner][1]))
    if len(wheels) != 1 or not wheels[0].is_file():
        raise ReleaseRunError(f'expected one core wheel for {runner}')
    return wheels[0]


def app_wheel(dist: Path, runner: str) -> Path:
    """Only the matching app wheel in the already verified platform bundle."""
    wheels = [path for path in dist.glob(PROFILE_RUNNERS[runner][1])
              if path.is_file() and path.name.startswith('daecore-')]
    if len(wheels) != 1:
        raise ReleaseRunError(f'expected one Daecore wheel for {runner}')
    return wheels[0]


def verify_profile(receipt: dict, sha: str, files: dict[str, str], system: str, core: Path) -> None:
    """Bind one receipt to the shared package and this system's released core."""
    try:
        verify_release_evidence(receipt, system)
    except ValueError as exc:
        raise ReleaseRunError(str(exc)) from exc
    artifact = receipt.get('artifact')
    if (not isinstance(artifact, dict) or artifact.get('candidate_source_revision') != sha
            or artifact.get('candidate_source_dirty') is not False):
        raise ReleaseRunError('the installed verifier receipt does not identify the clean tagged commit')
    files = files.copy()
    for kind, suffix in (('wheel', '.whl'), ('sdist', '.tar.gz')):
        name = artifact.get(f'candidate_{kind}')
        if (not isinstance(name, str) or not name.endswith(suffix) or name not in files
                or files.pop(name) != artifact.get(f'candidate_{kind}_sha256')):
            raise ReleaseRunError(f'the tagged {kind} differs from the file verified in CI')
    if files:
        raise ReleaseRunError('the tagged build contains distributions the installed verifier did not check')
    dependencies = artifact.get('candidate_dependency_wheels')
    if (not isinstance(dependencies, list) or len(dependencies) != 1
            or not isinstance(dependencies[0], dict) or dependencies[0].get('name') != 'daecore-core'
            or dependencies[0].get('wheel') != core.name
            or dependencies[0].get('sha256') != _sha256(core.read_bytes())):
        raise ReleaseRunError(f'the {system} core differs from the wheel verified in CI')


def verify_profiles(receipts: Path, sha: str, dist: Path, core_dir: Path) -> None:
    """Every platform must have passed on the files being rehearsed."""
    files = distributions(dist)
    archives = [name for name in files if name.startswith('daecore-') and name.endswith('.tar.gz')]
    if len(archives) != 1:
        raise ReleaseRunError('expected one shared Daecore source archive')
    archive, = archives
    verified = {archive}
    checked = set()
    for runner, (system, _) in PROFILE_RUNNERS.items():
        path = receipts / f'release-profile-receipt-{runner}' / 'release-receipt.json'
        core = profile_wheel(core_dir, runner)
        wheel = app_wheel(dist, runner).name
        try:
            receipt = read_release_receipt(path)
            verify_profile(receipt, sha, {name: files[name] for name in (archive, wheel)}, system, core)
        except (OSError, ValueError, ReleaseRunError) as exc:
            raise ReleaseRunError(f'{runner} verifier receipt: {exc}') from exc
        checked.add(core)
        verified.add(wheel)
    if len(verified) != 1 + len(PROFILE_RUNNERS) or verified != set(files):
        raise ReleaseRunError('the tagged build contains distributions the installed verifier did not check')
    if checked != set(core_dir.rglob('*.whl')):
        raise ReleaseRunError('the tagged build contains a core wheel the installed verifier did not check')


def stable(tag: str) -> str:
    """The X.Y.Z version of a tag that may reach PyPI."""
    match = STABLE_TAG.fullmatch(tag)
    if not match:
        raise ReleaseRunError(
            f'{tag} is not a plain X.Y.Z release: a release candidate or other pre-release stops '
            'after its TestPyPI rehearsal and never reaches PyPI.')
    return match.group(1)


# --- rehearsal receipt -----------------------------------------------------

def write_receipt(out: Path, *, package: str, tag: str, sha: str, release_id: int, repo: str,
                  run_id: int, run_attempt: int, dist: Path, core: dict | None = None) -> dict:
    files = distributions(dist)
    if not files:
        raise ReleaseRunError(f'no distributions under {dist}')
    out.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        'receipt_version': RECEIPT_VERSION,
        'repository': repo,
        'package': package,
        'tag': tag,
        'commit': sha,
        'release_id': release_id,
        'run_id': run_id,
        'run_attempt': run_attempt,
        'files': files,
    }
    if core is not None:
        receipt['core'] = core
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return receipt


def find_rehearsal(repo: str, workflow: str, tag: str, sha: str, release_id: int,
                   token: str | None) -> tuple[int, list[dict]]:
    """The one release run of ``workflow`` that left this release's receipt, and its artifacts."""
    receipt_name = f'rehearsal-receipt-{release_id}'
    found = []
    for run in _pages(f'/repos/{repo}/actions/workflows/{workflow}/runs?event=release&head_sha={sha}',
                      'workflow_runs', token):
        if run['head_branch'] != tag or run['head_sha'] != sha:
            continue
        artifacts = [artifact for artifact in _pages(f'/repos/{repo}/actions/runs/{run["id"]}/artifacts',
                                                     'artifacts', token) if not artifact['expired']]
        if any(artifact['name'] == receipt_name for artifact in artifacts):
            found.append((run['id'], artifacts))
    if not found:
        raise NoRehearsal(
            f'no rehearsal of {tag} left a receipt, or it expired after 90 days. Publish the '
            'release as a pre-release first, or rehearse a new version.')
    if len(found) > 1:
        raise ReleaseRunError(f'{len(found)} runs rehearsed {tag}; refusing to choose between them')
    return found[0]


def _extract(archive: bytes, dest: Path) -> None:
    """Unpack an artifact, refusing any member that would land outside ``dest``."""
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        for member in bundle.infolist():
            parts = Path(member.filename).parts
            if member.filename.startswith(('/', '\\')) or '..' in parts or ':' in member.filename:
                raise ReleaseRunError(f'artifact member escapes its folder: {member.filename}')
            if member.is_dir():
                continue
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(bundle.read(member))


def fetch_rehearsal(repo: str, workflow: str, *, package: str, tag: str, sha: str, release_id: int,
                    artifacts: list[str], dest: Path, token: str | None) -> dict:
    """Download a release's rehearsed build and prove it is the build the rehearsal proved."""
    run_id, available = find_rehearsal(repo, workflow, tag, sha, release_id, token)
    wanted = {f'rehearsal-receipt-{release_id}'}
    for pattern in artifacts:
        matches = {artifact['name'] for artifact in available
                   if artifact['name'] == pattern or (pattern.endswith('*') and artifact['name'].startswith(pattern[:-1]))}
        if not matches:
            raise ReleaseRunError(f'the rehearsal of {tag} kept no artifact named {pattern}; it may have expired')
        wanted |= matches
    names = [artifact['name'] for artifact in available if artifact['name'] in wanted]
    if repeated := sorted({name for name in names if names.count(name) > 1}):
        raise ReleaseRunError(f'the rehearsal of {tag} kept more than one artifact named {repeated[0]}; '
                              'refusing to mix two builds')
    dest.mkdir(parents=True, exist_ok=True)
    for artifact in available:
        if artifact['name'] in wanted:
            archive = _fetch(f'{API}/repos/{repo}/actions/artifacts/{artifact["id"]}/zip', token)
            if artifact.get('digest') != f'sha256:{_sha256(archive)}':
                raise ReleaseRunError(f'artifact {artifact["name"]} differs from the digest GitHub recorded')
            _extract(archive, dest)
    receipt = json.loads((dest / RECEIPT).read_text(encoding='utf-8'))
    verify_receipt(receipt, dest, repo=repo, package=package, tag=tag, sha=sha, release_id=release_id)
    # The receipt names the run and attempt that wrote it; GitHub must agree that attempt's rehearsal passed.
    if receipt.get('run_id') != run_id:
        raise ReleaseRunError(f'the receipt names run {receipt.get("run_id")}, but it was kept by run {run_id}')
    jobs = _pages(f'/repos/{repo}/actions/runs/{run_id}/attempts/{receipt["run_attempt"]}/jobs', 'jobs', token)
    if next((job['conclusion'] for job in jobs if job['name'] == 'rehearse'), None) != 'success':
        raise ReleaseRunError(f'the rehearsal in run {run_id}, attempt {receipt["run_attempt"]}, did not succeed')
    print(f'{tag}: rehearsed build from run {run_id} verified, {len(receipt["files"])} files')
    return receipt


def verify_receipt(receipt: dict, dest: Path, *, repo: str, package: str, tag: str, sha: str,
                   release_id: int) -> None:
    expected = {'receipt_version': RECEIPT_VERSION, 'repository': repo, 'package': package,
                'tag': tag, 'commit': sha, 'release_id': release_id}
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ReleaseRunError(f'the receipt records {key}={receipt.get(key)!r}, not {value!r}')
    files = distributions(dest)
    if files != receipt['files']:
        raise ReleaseRunError(f'the downloaded files differ from the rehearsed ones: {sorted(files)} '
                              f'against {sorted(receipt["files"])}')
    manifest_path = dest / 'release-custody.json'
    if package == 'daecore' and not manifest_path.is_file():
        raise ReleaseRunError('missing Daecore custody manifest')
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if package == 'daecore' and (manifest.get('manifest_version') != 2
                                     or set(manifest.get('artifacts', {})) != {'sdist', 'linux', 'darwin', 'win32'}):
            raise ReleaseRunError('the custody manifest must cover all three platforms and the source archive')
        release = manifest.get('release', {})
        if release.get('production_eligible') is not True or release.get('release_tag') != tag:
            raise ReleaseRunError(f'the custody manifest is not a production build of {tag}')
        if manifest.get('source', {}).get('revision') != sha:
            raise ReleaseRunError('the custody manifest was built from another commit')
        recorded = {entry['filename']: entry['sha256'] for entry in manifest['artifacts'].values()}
        if recorded != receipt['files']:
            raise ReleaseRunError('the custody manifest and the receipt name different files')


# --- package indexes -------------------------------------------------------

def _served(index: str, project: str, version: str) -> dict[str, dict] | None:
    """Files an index lists for one version, or None when it has no such version."""
    try:
        listing = _json(f'{INDEXES[index]}/pypi/{project}/{version}/json')
    except NotFound:
        return None
    served: dict[str, dict] = {}
    for entry in listing['urls']:
        if entry['filename'] in served:
            raise ReleaseRunError(f'{index} lists {entry["filename"]} twice')
        served[entry['filename']] = entry
    return served


def readback(index: str, project: str, version: str, dist: Path, *, attempts: int = 20,
             wait: float = 30) -> None:
    """Prove the index serves exactly the files in ``dist``, byte for byte.

    A missing file, or an index that cannot answer for a moment, is retried
    while the index catches up; a different or extra file, a yanked file or a
    wrong byte fails at once.
    """
    local = distributions(dist)
    for attempt in range(1, attempts + 1):
        try:
            _readback_once(index, project, version, local)
            print(f'{index} serves all {len(local)} files of {project} {version}, byte for byte')
            return
        except Unavailable as exc:
            if attempt == attempts:
                raise ReleaseRunError(f'{index} never served all of {project} {version}: {exc}') from exc
            time.sleep(wait)


def _readback_once(index: str, project: str, version: str, local: dict[str, str]) -> None:
    served = _served(index, project, version) or {}
    if extra := sorted(set(served) - set(local)):
        raise ReleaseRunError(f'{index} serves files this build does not have: {extra}')
    if missing := sorted(set(local) - set(served)):
        raise Unavailable(f'{index} does not list {missing} yet')
    for name, entry in sorted(served.items()):
        if entry.get('yanked'):
            raise ReleaseRunError(f'{index} marks {name} as yanked')
        if entry['digests']['sha256'] != local[name] or _sha256(_fetch(entry['url'])) != local[name]:
            raise ReleaseRunError(f'{index} serves different bytes for {name}')


def precheck(index: str, project: str, version: str, dist: Path) -> None:
    """Refuse when the index already holds a file this build does not, other bytes, or a yanked file.

    This compares the digests the index reports; the read-back after upload
    proves what it actually serves.
    """
    local = distributions(dist)
    for name, entry in sorted((_served(index, project, version) or {}).items()):
        if local.get(name) != entry['digests']['sha256']:
            raise ReleaseRunError(f'{index} already holds a different {name}; this version cannot be published')
        if entry.get('yanked'):
            raise ReleaseRunError(f'{index} already holds {name} yanked; release the next version instead')
    print(f'{index} holds nothing that conflicts with this build of {project} {version}')


# --- the compiled core -----------------------------------------------------

def _core_lock(lock: Path) -> tuple[str, set[str]]:
    text = lock.read_text(encoding='utf-8')
    match = re.search(r'^daecore-core==(\S+)', text, re.MULTILINE)
    hashes = set(CORE_HASH.findall(text))
    if not match or not hashes:
        raise ReleaseRunError(f'{lock} pins no hashed core wheels; write it with '
                              'scripts/lock_runtime.py --core-wheels <folder> --require-all-platforms')
    return match.group(1), hashes


@functools.cache
def _core_checker():
    path = ROOT / 'core' / 'check_release.py'
    spec = importlib.util.spec_from_file_location('daecore_core_check_release', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def core_python_version(cargo_version: str) -> str:
    """The core's own mapping from a crate version to its wheel version."""
    return _core_checker().python_version(cargo_version)


def _core_published(served: dict[str, dict], hashes: set[str]) -> bool:
    """A complete, usable core release: every locked wheel and a source archive, none yanked."""
    usable = {name: entry for name, entry in served.items() if not entry.get('yanked')}
    wheels = {entry['digests']['sha256'] for name, entry in usable.items() if name.endswith('.whl')}
    return hashes <= wheels and any(name.endswith('.tar.gz') for name in usable)


def core_ready(lock: Path) -> bool:
    """Whether PyPI serves the complete core release the lock names, with those hashes."""
    version, hashes = _core_lock(lock)
    return _core_published(_served('pypi', 'daecore-core', version) or {}, hashes)


def core_wheels(repo: str, lock: Path, dest: Path, token: str | None) -> dict:
    """Put exactly the core wheels the lock names into ``dest``, and say where they came from.

    A core already on PyPI comes from there; otherwise from the rehearsed build
    of the core pre-release whose version the lock names.
    """
    version, hashes = _core_lock(lock)
    dest.mkdir(parents=True, exist_ok=True)
    served = _served('pypi', 'daecore-core', version) or {}
    if _core_published(served, hashes):
        for name, entry in served.items():
            if entry['digests']['sha256'] in hashes and not entry.get('yanked'):
                (dest / name).write_bytes(_fetch(entry['url']))
        source = {'version': version, 'source': 'pypi'}
    else:
        release = _core_release(repo, version, token)
        sha = _json(f'{API}/repos/{repo}/commits/{release["tag_name"]}', token)['sha']
        with tempfile.TemporaryDirectory(prefix='daecore-core-') as staging:
            fetch_rehearsal(repo, 'core-publish.yml', package='daecore-core', tag=release['tag_name'], sha=sha,
                            release_id=release['id'], artifacts=['core-*'], dest=Path(staging), token=token)
            for path in Path(staging).rglob('*.whl'):
                if _sha256(path.read_bytes()) in hashes:
                    shutil.copyfile(path, dest / path.name)
        source = {'version': version, 'source': 'pre-release', 'tag': release['tag_name'],
                  'release_id': release['id']}
    found = {_sha256(path.read_bytes()) for path in dest.glob('*.whl')}
    if found != hashes:
        raise ReleaseRunError(f'the core wheels gathered for {version} are not exactly the ones core.lock names')
    return source


def _core_release(repo: str, version: str, token: str | None) -> dict:
    for release in _pages(f'/repos/{repo}/releases', None, token):
        tag = release['tag_name']
        if tag.startswith('core-v') and core_python_version(tag[len('core-v'):]) == version:
            return release
    raise ReleaseRunError(f'no core-v release builds daecore-core {version}; publish the core pre-release first')


# --- releases to update from -----------------------------------------------

def _number(version: str) -> tuple[int, ...]:
    return tuple(map(int, stable(f'v{version}').split('.')))


def update_baselines(repo: str, version: str, token: str | None) -> list[str]:
    """The releases a build numbered ``version`` must update from: the floor, and the newest one before it.

    ``main`` keeps its last released number, so only the next release's own commit can update from
    the newest release. A build that still carries the floor's number has nothing to update from.
    """
    if _number(version) <= _number(UPDATE_FLOOR):
        return []
    released = {release['tag_name'][1:] for release in _pages(f'/repos/{repo}/releases', None, token)
                if release['tag_name'].startswith('v') and STABLE_TAG.fullmatch(release['tag_name'])
                and not release['draft'] and not release['prerelease']}
    if UPDATE_FLOOR not in released:
        raise ReleaseRunError(f'GitHub does not list the release {UPDATE_FLOOR}')
    newest = max((found for found in released if _number(found) < _number(version)), key=_number)
    return sorted({UPDATE_FLOOR, newest}, key=_number)


def _floor_packages(dest: Path) -> None:
    """The floor must outlast GitHub's 90 days: the repository keeps its record and PyPI its files."""
    record = lzma.decompress(FLOOR_RECORD.read_bytes())
    served = _served('pypi', 'daecore', UPDATE_FLOOR) or {}
    packages = dest / 'packages'
    packages.mkdir(parents=True)
    for entry in json.loads(record)['artifacts'].values():
        name = entry['filename']
        if name not in served:
            raise ReleaseRunError(f'PyPI no longer serves {name}')
        data = _fetch(served[name]['url'])
        if _sha256(data) != entry['sha256']:
            raise ReleaseRunError(f'PyPI serves different bytes for {name}')
        (packages / name).write_bytes(data)
    (dest / 'release-custody.json').write_bytes(record)


def fetch_baseline(repo: str, version: str, dest: Path, token: str | None) -> None:
    """Put one earlier release in ``dest``: its packages, their record and the core wheels it pins."""
    if version == UPDATE_FLOOR:
        _floor_packages(dest)
    else:
        tag = f'v{version}'
        release = _json(f'{API}/repos/{repo}/releases/tags/{tag}', token)
        sha = _json(f'{API}/repos/{repo}/commits/{tag}', token)['sha']
        fetch_rehearsal(repo, 'publish.yml', package='daecore', tag=tag, sha=sha, release_id=release['id'],
                        artifacts=['release-custody'], dest=dest, token=token)
    with zipfile.ZipFile(app_wheel(dest / 'packages', 'ubuntu-latest')) as wheel:
        (dest / 'core.lock').write_bytes(wheel.read('daecore/_release/core.lock'))
    core_wheels(repo, dest / 'core.lock', dest / 'core', token)


def gather_baselines(repo: str, version: str, dest: Path, token: str | None) -> list[str]:
    """Fetch every release this build must update from; returns the versions fetched."""
    gathered = []
    for earlier in update_baselines(repo, version, token):
        try:
            fetch_baseline(repo, earlier, dest / earlier, token)
        except NoRehearsal as exc:
            # Only the floor is kept for good, so only another release may be left out.
            if earlier == UPDATE_FLOOR:
                raise
            print(f'::warning title=No update from {earlier} is tested::{exc}')
        else:
            gathered.append(earlier)
    return gathered


# --- command line ----------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest='command', required=True)

    command = commands.add_parser('gate', help='The commit passed ci-gate in a completed tests run on main.')
    command.add_argument('--repo', required=True)
    command.add_argument('--sha', required=True)
    command.add_argument('--locked-core', action='store_true',
                         help='Also require that the run tested the released core core.lock names: '
                              'a Daecore release needs it, a core release does not.')

    command = commands.add_parser('app-wheel', help='Select the app wheel for this runner.')
    command.add_argument('--runner', choices=PROFILE_RUNNERS, required=True)
    command.add_argument('--dist', type=Path, required=True)
    command = commands.add_parser('profile-wheel', help='Select the verifier core for this runner.')
    command.add_argument('--runner', choices=PROFILE_RUNNERS, required=True)
    command.add_argument('--core-dir', type=Path, required=True)

    command = commands.add_parser('verify-profile', help='Check the tagged files against all CI verifier receipts.')
    command.add_argument('--sha', required=True)
    for name in ('--receipts', '--dist', '--core-dir'):
        command.add_argument(name, type=Path, required=True)

    command = commands.add_parser('stable', help='A final release carries a plain X.Y.Z tag.')
    command.add_argument('--tag', required=True)

    command = commands.add_parser('receipt', help='Record what a rehearsal proved.')
    for name in ('--out', '--dist'):
        command.add_argument(name, type=Path, required=True)
    for name in ('--repo', '--package', '--tag', '--sha'):
        command.add_argument(name, required=True)
    for name in ('--release-id', '--run-id', '--run-attempt'):
        command.add_argument(name, type=int, required=True)
    command.add_argument('--core-source', type=Path, help='The JSON core-wheels wrote, for the main package.')

    command = commands.add_parser('fetch-rehearsal', help="Download and check a release's rehearsed build.")
    for name in ('--repo', '--workflow', '--package', '--tag', '--sha'):
        command.add_argument(name, required=True)
    command.add_argument('--release-id', type=int, required=True)
    command.add_argument('--artifact', action='append', required=True, help='Name, or a prefix ending in *.')
    command.add_argument('--dest', type=Path, required=True)

    for name, text in (('readback', 'The index serves exactly these files.'),
                       ('precheck', 'Files already on the index are these files.')):
        command = commands.add_parser(name, help=text)
        command.add_argument('--index', choices=sorted(INDEXES), required=True)
        for option in ('--project', '--version'):
            command.add_argument(option, required=True)
        command.add_argument('--dist', type=Path, required=True)

    command = commands.add_parser('core-wheels', help='The core wheels core.lock names.')
    command.add_argument('--repo', required=True)
    command.add_argument('--lock', type=Path, required=True)
    command.add_argument('--dest', type=Path, required=True)
    command.add_argument('--source-out', type=Path, required=True)

    command = commands.add_parser('core-ready', help='PyPI serves every core wheel core.lock names.')
    command.add_argument('--lock', type=Path, required=True)

    command = commands.add_parser('update-baselines', help='Fetch the earlier releases this build must update from.')
    command.add_argument('--repo', required=True)
    command.add_argument('--dest', type=Path, required=True)

    args = parser.parse_args(argv)
    token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
    try:
        if args.command == 'gate':
            run = gate(args.repo, args.sha, token, locked_core=args.locked_core)
            _output(gate_run=run['html_url'], gate_run_id=run['id'])
        elif args.command == 'app-wheel':
            print(app_wheel(args.dist, args.runner).as_posix())
        elif args.command == 'profile-wheel':
            print(profile_wheel(args.core_dir, args.runner).as_posix())
        elif args.command == 'verify-profile':
            verify_profiles(args.receipts, args.sha, args.dist, args.core_dir)
        elif args.command == 'stable':
            _output(version=stable(args.tag))
        elif args.command == 'receipt':
            core = json.loads(args.core_source.read_text(encoding='utf-8')) if args.core_source else None
            write_receipt(args.out, package=args.package, tag=args.tag, sha=args.sha, release_id=args.release_id,
                          repo=args.repo, run_id=args.run_id, run_attempt=args.run_attempt, dist=args.dist, core=core)
        elif args.command == 'fetch-rehearsal':
            fetch_rehearsal(args.repo, args.workflow, package=args.package, tag=args.tag, sha=args.sha,
                            release_id=args.release_id, artifacts=args.artifact, dest=args.dest, token=token)
        elif args.command == 'readback':
            readback(args.index, args.project, args.version, args.dist)
        elif args.command == 'precheck':
            precheck(args.index, args.project, args.version, args.dist)
        elif args.command == 'core-wheels':
            source = core_wheels(args.repo, args.lock, args.dest, token)
            args.source_out.write_text(json.dumps(source, sort_keys=True) + '\n', encoding='utf-8')
            print(f'core {source["version"]} from {source["source"]}')
        elif args.command == 'core-ready':
            if not core_ready(args.lock):
                raise ReleaseRunError('PyPI does not yet serve every core wheel core.lock names: '
                                      'convert the core pre-release first and let its publication finish')
            print('PyPI serves every core wheel core.lock names')
        elif args.command == 'update-baselines':
            import build_release

            versions = gather_baselines(args.repo, build_release.package_version(), args.dest, token)
            if not versions:
                print('::notice title=No update is tested::'
                      f'This build is numbered {UPDATE_FLOOR}, the oldest release that updates start from.')
            _output(versions=json.dumps(versions))
    except ReleaseRunError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
