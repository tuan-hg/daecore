"""The release handoff: what may be tagged, which build may be published, and what an index serves.

Every GitHub and PyPI answer here has the shape the real services return; the
network itself is replaced, so these tests run offline.
"""
from __future__ import annotations

import hashlib
import io
import json
import lzma
import zipfile

import build_release
import pytest
import release_run
from installation_verifier import profiles
from installation_verifier.receipt import Receipt, Step
from release_run import API, ReleaseRunError

REPO = 'owner/daecore'
SHA = 'a' * 40
TAG = 'v0.3.1'
RELEASE_ID = 42


class FakeNet:
    """Answers GET requests from a URL table; anything unlisted is a 404."""

    def __init__(self):
        self.routes: dict[str, object] = {}
        self.requests: list[str] = []

    def json(self, url: str, value) -> None:
        self.routes[url] = json.dumps(value).encode()

    def __call__(self, url: str, token: str | None = None) -> bytes:
        self.requests.append(url)
        answer = self.routes.get(url)
        if answer is None:
            raise release_run.NotFound(f'not found: {url}')
        return answer() if callable(answer) else answer


@pytest.fixture
def net(monkeypatch):
    fake = FakeNet()
    monkeypatch.setattr(release_run, '_fetch', fake)
    monkeypatch.setattr(release_run.time, 'sleep', lambda seconds: None)
    return fake


def _page(path: str) -> str:
    separator = '&' if '?' in path else '?'
    return f'{API}{path}{separator}per_page=100&page=1'


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- ci-gate ---------------------------------------------------------------

def _run(run_id, *, event='push', branch='main', status='completed', started='2026-12-01T10:00:00Z', attempt=1):
    return {'id': run_id, 'event': event, 'head_branch': branch, 'head_sha': SHA, 'status': status,
            'run_started_at': started, 'run_attempt': attempt, 'html_url': f'https://github.com/runs/{run_id}'}


def _gate(net, runs, verdicts, *, locked_core=None, profiles=None):
    net.json(_page(f'/repos/{REPO}/actions/workflows/tests.yml/runs?head_sha={SHA}'), {'workflow_runs': runs})
    for run in runs:
        jobs = [{'name': 'preflight', 'conclusion': 'success'}]
        if locked_core:
            jobs.append({'name': 'locked core wheels', 'conclusion': locked_core})
        for runner, result in (profiles or {}).items():
            if result:
                jobs.append({'name': release_run.profile_job(runner), 'conclusion': result})
        if run['id'] in verdicts:
            jobs.append({'name': 'ci-gate', 'conclusion': verdicts[run['id']]})
        net.json(_page(f'/repos/{REPO}/actions/runs/{run["id"]}/jobs?filter=latest'), {'jobs': jobs})


def test_a_commit_whose_newest_run_on_main_passed_ci_gate_may_be_released(net):
    _gate(net, [_run(1, started='2026-12-01T10:00:00Z'), _run(2, event='schedule', started='2026-12-02T06:00:00Z')],
          {1: 'failure', 2: 'success'})
    assert release_run.gate(REPO, SHA, None)['id'] == 2


def test_a_newer_failure_outweighs_an_older_pass(net):
    _gate(net, [_run(1, started='2026-12-01T10:00:00Z'), _run(2, event='schedule', started='2026-12-02T06:00:00Z')],
          {1: 'success', 2: 'failure'})
    with pytest.raises(ReleaseRunError, match='did not pass'):
        release_run.gate(REPO, SHA, None)


def test_a_re_run_is_newer_evidence_than_a_later_numbered_run(net):
    """Re-running an older run gives it a later start: its verdict is the newest."""
    _gate(net, [_run(1, started='2026-12-03T09:00:00Z', attempt=2), _run(2, event='schedule', started='2026-12-02T06:00:00Z')],
          {1: 'failure', 2: 'success'})
    with pytest.raises(ReleaseRunError, match='did not pass'):
        release_run.gate(REPO, SHA, None)


def test_a_cancelled_run_is_no_pass(net):
    """A newer push cancels the run of the commit before it."""
    _gate(net, [_run(1)], {1: 'cancelled'})
    with pytest.raises(ReleaseRunError, match='cancelled'):
        release_run.gate(REPO, SHA, None)


@pytest.mark.parametrize('run', [_run(1, event='pull_request'), _run(1, branch='feature'),
                                 _run(1, status='in_progress')])
def test_only_a_completed_run_of_the_commit_itself_on_main_counts(net, run):
    _gate(net, [run], {1: 'success'})
    with pytest.raises(ReleaseRunError, match='no completed tests run on main'):
        release_run.gate(REPO, SHA, None)


@pytest.mark.parametrize('gathered', [None, 'skipped', 'failure'])
def test_a_daecore_release_needs_a_run_that_used_the_locked_core(net, gathered):
    """A passing source build alone cannot qualify the app for publication."""
    _gate(net, [_run(1)], {1: 'success'}, locked_core=gathered)
    assert release_run.gate(REPO, SHA, None)['id'] == 1
    with pytest.raises(ReleaseRunError, match='did not use the core that core.lock names'):
        release_run.gate(REPO, SHA, None, locked_core=True)


@pytest.mark.parametrize('profile', [None, 'skipped', 'failure'])
@pytest.mark.parametrize('runner', release_run.PROFILE_RUNNERS)
def test_the_tag_requires_the_installed_verifier_even_on_an_older_green_run(net, profile, runner):
    profiles = dict.fromkeys(release_run.PROFILE_RUNNERS, 'success')
    profiles[runner] = profile
    _gate(net, [_run(1)], {1: 'success'}, locked_core='success', profiles=profiles)
    with pytest.raises(ReleaseRunError, match=f'installed release verifier did not pass on {runner}'):
        release_run.gate(REPO, SHA, None, locked_core=True)


def test_a_run_that_used_the_locked_core_may_release_daecore(net, capsys):
    _gate(net, [_run(1)], {1: 'success'}, locked_core='success', profiles=dict.fromkeys(release_run.PROFILE_RUNNERS, 'success'))
    assert release_run.gate(REPO, SHA, None, locked_core=True)['id'] == 1
    assert release_run.main(['gate', '--repo', REPO, '--sha', SHA, '--locked-core']) == 0
    assert capsys.readouterr().out.splitlines() == ['gate_run=https://github.com/runs/1', 'gate_run_id=1']


@pytest.fixture
def installed_profiles(tmp_path):
    dist, cores, receipts = tmp_path / 'dist', tmp_path / 'cores', tmp_path / 'receipts'
    dist.mkdir()
    cores.mkdir()
    artifact = {'candidate_source_revision': SHA, 'candidate_source_dirty': False}
    source = dist / 'daecore-0.3.7.tar.gz'
    source.write_bytes(source.name.encode())
    artifact.update(candidate_sdist=source.name, candidate_sdist_sha256=_sha(source.read_bytes()))
    for runner, system, filename in (
        ('windows-latest', 'Windows', 'core-win_amd64.whl'),
        ('ubuntu-latest', 'Linux', 'core-manylinux_2_28_x86_64.whl'),
        ('macos-latest', 'Darwin', 'core-macosx_11_0_arm64.whl'),
    ):
        wheel = dist / filename.replace('core-', 'daecore-0.3.7-py3-none-')
        wheel.write_bytes(wheel.name.encode())
        artifact.update(candidate_wheel=wheel.name, candidate_wheel_sha256=_sha(wheel.read_bytes()))
        core = cores / filename
        core.write_bytes(filename.encode())
        dependency = {'name': 'daecore-core', 'wheel': filename, 'sha256': _sha(core.read_bytes())}
        folder = receipts / f'release-profile-receipt-{runner}'
        folder.mkdir(parents=True)
        profile = profiles.resolve('release')
        required = profile.required_scenarios(crash_at=None, accelerator='cpu',
                                              macos_keychain=system == 'Darwin', linux_keyring=system == 'Linux')
        book = Receipt(path=folder / 'release-receipt.json', profile='release', required_scenarios=required,
                       roles={}, run_id=runner, started_at='2026-12-01T10:00:00Z', path_is_unique=True)
        book.payload['host']['system'] = system
        book.artifact(**artifact, candidate_dependency_wheels=[dependency], requested_accelerator='cpu')
        for name in (*required, 'sandbox_removed'):
            book.step(Step(name=name, status='passed'))
        for name in profile.measurements:
            book.measure(name=name, samples=[1.0, 2.0], unit='ms', cost_class='warm',
                         threshold=3000 if name == 'recall_warm' else None, threshold_source='test')
        assert book.finish(finished_at='2026-12-01T10:00:01Z') == 'passed'
    return receipts, dist, cores


def test_the_tag_requires_the_exact_files_all_installed_profiles_passed(installed_profiles):
    receipts, dist, cores = installed_profiles
    command = ['verify-profile', '--receipts', str(receipts), '--sha', SHA, '--dist', str(dist), '--core-dir', str(cores)]
    assert release_run.main(command) == 0
    for path in (*dist.iterdir(), *cores.iterdir()):
        path.write_bytes(b'different file under the same name')
        with pytest.raises(ReleaseRunError, match='differs'):
            release_run.verify_profiles(receipts, SHA, dist, cores)
        path.write_bytes(path.name.encode())
    extra = cores / 'extra.whl'
    extra.touch()
    with pytest.raises(ReleaseRunError, match='core wheel'):
        release_run.verify_profiles(receipts, SHA, dist, cores)
    extra.unlink()
    (dist / 'extra.whl').touch()
    with pytest.raises(ReleaseRunError, match='distributions'):
        release_run.verify_profiles(receipts, SHA, dist, cores)


@pytest.mark.parametrize(('runner', 'omitted'), [
    ('windows-latest', 'unauthenticated_routes_refused'),
    ('macos-latest', 'macos_keychain_restored'),
    ('ubuntu-latest', 'linux_keyring_roundtrip'),
])
def test_the_receipt_cannot_choose_its_own_release_obligations(installed_profiles, runner, omitted):
    receipts, dist, cores = installed_profiles
    path = receipts / f'release-profile-receipt-{runner}' / 'release-receipt.json'
    doc = json.loads(path.read_bytes())
    doc['required_scenarios'].remove(omitted)
    doc['scenario_coverage']['satisfied'].remove(omitted)
    doc['steps'] = [row for row in doc['steps'] if row['name'] != omitted]
    path.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(ReleaseRunError, match=runner):
        release_run.verify_profiles(receipts, SHA, dist, cores)


def test_a_passing_summary_cannot_hide_missing_or_conflicting_evidence(installed_profiles):
    receipts, dist, cores = installed_profiles
    path = receipts / 'release-profile-receipt-windows-latest' / 'release-receipt.json'
    doc = json.loads(path.read_bytes())
    steps = doc['steps']
    failed = dict(steps[0], status='failed')
    coverage = doc['scenario_coverage']
    for change in (
        {'steps': []}, {'steps': steps[1:]}, {'steps': [None]},
        {'steps': [failed, *steps]}, {'steps': [*steps, failed]},
        {'steps': [*steps, {'name': 'extra', 'status': 'not_run'}]},
        {'scenario_coverage': {'complete': True}},
        {'scenario_coverage': dict(coverage, complete=1)},
        {'scenario_coverage': dict(coverage, missing=[steps[0]['name']])},
        {'scenario_coverage': dict(coverage, satisfied=coverage['satisfied'][1:])},
        {'finished_at': None}, {'leaked_operator_paths': ['<operator_home>']},
        {'open_claims': [{'status': 'undriven'}]},
        {'measurements': []}, {'measurements': doc['measurements'][1:]},
        {'measurements': [*doc['measurements'], doc['measurements'][0]]},
        {'artifact': dict(doc['artifact'], requested_accelerator='metal')},
        {'artifact': dict(doc['artifact'], update_crash_boundary='during-update')},
    ):
        path.write_text(json.dumps({**doc, **change}), encoding='utf-8')
        with pytest.raises(ReleaseRunError, match='windows-latest'):
            release_run.verify_profiles(receipts, SHA, dist, cores)


def test_the_tag_rechecks_the_samples_behind_a_passing_measurement(installed_profiles):
    receipts, dist, cores = installed_profiles
    path = receipts / 'release-profile-receipt-ubuntu-latest' / 'release-receipt.json'
    doc = json.loads(path.read_bytes())
    row = next(m for m in doc['measurements'] if m['name'] == 'recall_warm')
    original = row.copy()
    for change in (
        {'raw': [1, 4000]}, {'raw': [True, 2]}, {'raw': []}, {'samples': 1}, {'samples': 2.0},
        {'raw': [float('inf'), 2]}, {'unit': 's'}, {'min': True}, {'raw': None},
        {'p95': 3}, {'verdict': 'failed'}, {'threshold': None, 'verdict': 'open'},
        {'raw': [1, 4000], 'p95': 4000, 'p99': 4000, 'max': 4000},
    ):
        row.update({**original, **change})
        path.write_text(json.dumps(doc), encoding='utf-8')
        with pytest.raises(ReleaseRunError, match='ubuntu-latest'):
            release_run.verify_profiles(receipts, SHA, dist, cores)


def test_a_second_json_field_cannot_hide_failed_evidence(installed_profiles):
    receipts, dist, cores = installed_profiles
    path = receipts / 'release-profile-receipt-macos-latest' / 'release-receipt.json'
    original = path.read_text(encoding='utf-8')
    contradictory = original.replace('"status": "passed"', '"status": "failed", "status": "passed"', 1)
    assert contradictory != original
    path.write_text(contradictory, encoding='utf-8')
    with pytest.raises(ReleaseRunError, match='macos-latest.*duplicate'):
        release_run.verify_profiles(receipts, SHA, dist, cores)


@pytest.mark.parametrize('runner', release_run.PROFILE_RUNNERS)
def test_each_platform_needs_its_own_complete_passing_result(installed_profiles, runner, capsys):
    receipts, dist, cores = installed_profiles
    command = ['profile-wheel', '--runner', runner, '--core-dir', str(cores)]
    assert release_run.main(command) == 0
    path = receipts / f'release-profile-receipt-{runner}' / 'release-receipt.json'
    receipt = json.loads(path.read_bytes())
    artifact = receipt['artifact']
    core = cores / artifact['candidate_dependency_wheels'][0]['wheel']
    assert capsys.readouterr().out.strip() == core.as_posix()
    for change in ({'verdict': 'degraded'}, {'profile': 'quick'}, {'artifact': {}},
                   {'host': {'system': 'wrong system'}}, {'scenario_coverage': {'complete': False}},
                   {'artifact': dict(artifact, candidate_source_revision='b' * 40)},
                   {'artifact': dict(artifact, candidate_source_dirty=True)},
                   {'artifact': dict(artifact, candidate_dependency_wheels=[])}):
        path.write_bytes(json.dumps({**receipt, **change}).encode())
        with pytest.raises(ReleaseRunError, match=runner):
            release_run.verify_profiles(receipts, SHA, dist, cores)
    path.write_bytes(b'{')
    verify = ['verify-profile', '--receipts', str(receipts), '--sha', SHA, '--dist', str(dist), '--core-dir', str(cores)]
    assert release_run.main(verify) == 1
    path.unlink()
    assert release_run.main(verify) == 1
    duplicate = cores / f'other-{core.name}'
    duplicate.touch()
    assert release_run.main(command) == 1
    duplicate.unlink()
    core.unlink()
    assert release_run.main(command) == 1


# --- version ---------------------------------------------------------------

@pytest.mark.parametrize(('tag', 'version'), [('v0.3.0', '0.3.0'), ('core-v0.3.12', '0.3.12'), ('v0.3.104', '0.3.104')])
def test_a_plain_release_tag_may_reach_pypi(tag, version):
    assert release_run.stable(tag) == version


@pytest.mark.parametrize('tag', ['v0.3.0rc1', 'core-v0.3.0-rc.1', 'v0.3', 'v0.3.0.post1', '0.3.0', 'v0.3.0a1'])
def test_anything_else_stops_after_its_rehearsal(tag):
    with pytest.raises(ReleaseRunError, match='never reaches PyPI'):
        release_run.stable(tag)


# --- receipt and rehearsed build -------------------------------------------

def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


WHEEL = b'wheel bytes'
SDIST = b'sdist bytes'


_DISTRIBUTIONS = {
    'win32': ('daecore-0.3.1-py3-none-win_amd64.whl', WHEEL),
    'linux': ('daecore-0.3.1-py3-none-manylinux_2_28_x86_64.whl', WHEEL + b'linux'),
    'darwin': ('daecore-0.3.1-py3-none-macosx_11_0_arm64.whl', WHEEL + b'mac'),
    'sdist': ('daecore-0.3.1.tar.gz', SDIST),
}


def _manifest(**release):
    return {'manifest_version': 2, 'source': {'revision': SHA, 'dirty': False},
            'release': {'production_eligible': True, 'release_tag': TAG, **release},
            'artifacts': {key: {'filename': name, 'sha256': _sha(data)}
                          for key, (name, data) in _DISTRIBUTIONS.items()}}


def _keep(net, run_id, artifacts, *, expired=False, rehearse='success'):
    """Register what one run kept: ``artifacts`` maps (id, name) to the files zipped in it.

    Each listing entry carries the digest GitHub records at upload, and the
    run's first attempt reports its rehearse job.
    """
    listing = []
    for (artifact_id, name), files in artifacts.items():
        archive = _zip(files)
        net.routes[f'{API}/repos/{REPO}/actions/artifacts/{artifact_id}/zip'] = archive
        listing.append({'id': artifact_id, 'name': name, 'expired': expired, 'digest': f'sha256:{_sha(archive)}'})
    net.json(_page(f'/repos/{REPO}/actions/runs/{run_id}/artifacts'), {'artifacts': listing})
    net.json(_page(f'/repos/{REPO}/actions/runs/{run_id}/attempts/1/jobs'),
             {'jobs': [{'name': 'build', 'conclusion': 'success'}, {'name': 'rehearse', 'conclusion': rehearse}]})


def _rehearsed(net, tmp_path, *, receipt_changes=(), manifest=None, runs=None, expired=False, release_id=RELEASE_ID,
               rehearse='success'):
    """Register one rehearsal run of TAG whose artifacts hold the main package's build."""
    dist = tmp_path / 'built'
    (dist / 'packages').mkdir(parents=True)
    for name, data in _DISTRIBUTIONS.values():
        (dist / 'packages' / name).write_bytes(data)
    receipt = release_run.write_receipt(tmp_path / 'receipt.json', package='daecore', tag=TAG, sha=SHA,
                                        release_id=release_id, repo=REPO, run_id=7, run_attempt=1, dist=dist)
    receipt.update(dict(receipt_changes))
    runs = runs if runs is not None else [{'id': 7, 'head_branch': TAG, 'head_sha': SHA}]
    net.json(_page(f'/repos/{REPO}/actions/workflows/publish.yml/runs?event=release&head_sha={SHA}'),
             {'workflow_runs': runs})
    for run in runs:
        _keep(net, run['id'], {
            (100 + run['id'], 'release-custody'): {
                **{f'packages/{name}': data for name, data in _DISTRIBUTIONS.values()},
                'release-custody.json': json.dumps(manifest or _manifest()).encode()},
            (200 + run['id'], f'rehearsal-receipt-{release_id}'): {
                release_run.RECEIPT: json.dumps(receipt).encode()}}, expired=expired, rehearse=rehearse)


def _fetch(tmp_path):
    return release_run.fetch_rehearsal(REPO, 'publish.yml', package='daecore', tag=TAG, sha=SHA,
                                       release_id=RELEASE_ID, artifacts=['release-custody'],
                                       dest=tmp_path / 'fetched', token=None)


def test_the_rehearsed_build_is_fetched_and_proved(net, tmp_path):
    _rehearsed(net, tmp_path)
    receipt = _fetch(tmp_path)
    assert receipt['files'] == release_run.distributions(tmp_path / 'fetched')


def test_a_release_never_rehearsed_has_nothing_to_publish(net, tmp_path):
    """A release published straight to final finds no receipt."""
    _rehearsed(net, tmp_path, runs=[])
    with pytest.raises(ReleaseRunError, match='no rehearsal'):
        _fetch(tmp_path)


def test_an_expired_rehearsal_has_nothing_to_publish(net, tmp_path):
    _rehearsed(net, tmp_path, expired=True)
    with pytest.raises(ReleaseRunError, match='expired'):
        _fetch(tmp_path)


def test_a_receipt_of_another_release_does_not_count(net, tmp_path):
    """A deleted and recreated release has a new ID; the old rehearsal is not its rehearsal."""
    _rehearsed(net, tmp_path, release_id=RELEASE_ID + 1)
    with pytest.raises(ReleaseRunError, match='no rehearsal'):
        _fetch(tmp_path)


def test_two_rehearsals_of_one_release_are_refused(net, tmp_path):
    _rehearsed(net, tmp_path, runs=[{'id': 7, 'head_branch': TAG, 'head_sha': SHA},
                                    {'id': 8, 'head_branch': TAG, 'head_sha': SHA}])
    with pytest.raises(ReleaseRunError, match='2 runs'):
        _fetch(tmp_path)


@pytest.mark.parametrize('changes', [{'tag': 'v0.3.2'}, {'commit': 'b' * 40}, {'package': 'daecore-core'},
                                     {'files': {'daecore-0.3.1-py3-none-any.whl': _sha(b'other')}}])
def test_a_receipt_that_does_not_match_this_release_is_refused(net, tmp_path, changes):
    _rehearsed(net, tmp_path, receipt_changes=changes)
    with pytest.raises(ReleaseRunError):
        _fetch(tmp_path)


@pytest.mark.parametrize('manifest', [_manifest(production_eligible=False), _manifest(release_tag='v0.3.2'),
                                      {**_manifest(), 'manifest_version': 1}, {**_manifest(), 'artifacts': {}},
                                      {**_manifest(), 'source': {'revision': 'b' * 40}}])
def test_only_a_production_build_of_this_tag_and_commit_is_published(net, tmp_path, manifest):
    """The builder's own check accepts an internally consistent rehearsal bundle."""
    _rehearsed(net, tmp_path, manifest=manifest)
    with pytest.raises(ReleaseRunError, match='custody manifest'):
        _fetch(tmp_path)


def test_two_builds_under_one_name_are_never_mixed(net, tmp_path):
    """A re-run can leave a second artifact of the same name in one run."""
    _rehearsed(net, tmp_path)
    listing = _page(f'/repos/{REPO}/actions/runs/7/artifacts')
    artifacts = json.loads(net.routes[listing])['artifacts']
    net.json(listing, {'artifacts': [*artifacts, {**artifacts[0], 'id': 300}]})
    with pytest.raises(ReleaseRunError, match='more than one artifact'):
        _fetch(tmp_path)


def test_an_artifact_must_match_the_digest_github_recorded(net, tmp_path):
    _rehearsed(net, tmp_path)
    net.routes[f'{API}/repos/{REPO}/actions/artifacts/107/zip'] += b'appended'
    with pytest.raises(ReleaseRunError, match='digest'):
        _fetch(tmp_path)


def test_an_artifact_without_a_recorded_digest_is_refused(net, tmp_path):
    _rehearsed(net, tmp_path)
    listing = _page(f'/repos/{REPO}/actions/runs/7/artifacts')
    artifacts = json.loads(net.routes[listing])['artifacts']
    del artifacts[0]['digest']
    net.json(listing, {'artifacts': artifacts})
    with pytest.raises(ReleaseRunError, match='digest'):
        _fetch(tmp_path)


def test_a_receipt_carried_into_another_run_is_refused(net, tmp_path):
    """The receipt must name the run that kept it, so one run's proof cannot vouch for another's build."""
    _rehearsed(net, tmp_path, receipt_changes={'run_id': 8})
    with pytest.raises(ReleaseRunError, match='names run 8'):
        _fetch(tmp_path)


@pytest.mark.parametrize('conclusion', ['failure', 'cancelled'])
def test_a_rehearsal_github_did_not_record_as_passed_is_refused(net, tmp_path, conclusion):
    _rehearsed(net, tmp_path, rehearse=conclusion)
    with pytest.raises(ReleaseRunError, match='did not succeed'):
        _fetch(tmp_path)


def test_a_receipt_may_be_written_into_a_new_folder(tmp_path):
    dist = _dist(tmp_path, FILES)
    out = tmp_path / 'receipt' / 'nested' / release_run.RECEIPT
    release_run.write_receipt(out, package='daecore', tag=TAG, sha=SHA, release_id=1, repo=REPO, run_id=2,
                              run_attempt=1, dist=dist)
    assert json.loads(out.read_text(encoding='utf-8'))['files'] == release_run.distributions(dist)


@pytest.mark.parametrize('name', ['../escape.whl', '/abs.whl', 'C:/drive.whl'])
def test_an_artifact_cannot_write_outside_its_folder(tmp_path, name):
    with pytest.raises(ReleaseRunError, match='escapes'):
        release_run._extract(_zip({name: b'x'}), tmp_path)


# --- index read-back -------------------------------------------------------

def _dist(tmp_path, files):
    dist = tmp_path / 'dist'
    dist.mkdir()
    for name, data in files.items():
        (dist / name).write_bytes(data)
    return dist


def _index(net, files, *, index='https://pypi.org', yanked=(), digest=None):
    urls = [{'filename': name, 'url': f'https://files.example/{name}', 'yanked': name in yanked,
             'digests': {'sha256': digest or _sha(data)}} for name, data in files.items()]
    net.json(f'{index}/pypi/daecore/0.3.1/json', {'urls': urls})
    for name, data in files.items():
        net.routes[f'https://files.example/{name}'] = data


FILES = {'daecore-0.3.1-py3-none-any.whl': WHEEL, 'daecore-0.3.1.tar.gz': SDIST}


def test_readback_passes_when_the_index_serves_exactly_these_bytes(net, tmp_path):
    dist = _dist(tmp_path, {**FILES, 'daecore-0.3.1-py3-none-any.whl.publish.attestation': b'{}'})
    _index(net, FILES)
    release_run.readback('pypi', 'daecore', '0.3.1', dist)
    assert {url for url in net.requests if url.startswith('https://files.example/')} == {
        f'https://files.example/{name}' for name in FILES}


def test_readback_fails_on_a_changed_byte(net, tmp_path):
    dist = _dist(tmp_path, FILES)
    _index(net, FILES)
    net.routes['https://files.example/daecore-0.3.1.tar.gz'] = SDIST + b'!'
    with pytest.raises(ReleaseRunError, match='different bytes'):
        release_run.readback('pypi', 'daecore', '0.3.1', dist)


def test_readback_fails_on_an_extra_served_file(net, tmp_path):
    dist = _dist(tmp_path, {'daecore-0.3.1-py3-none-any.whl': WHEEL})
    _index(net, FILES)
    with pytest.raises(ReleaseRunError, match='does not have'):
        release_run.readback('pypi', 'daecore', '0.3.1', dist)


def test_readback_waits_for_a_missing_file_then_fails(net, tmp_path):
    dist = _dist(tmp_path, FILES)
    _index(net, {'daecore-0.3.1-py3-none-any.whl': WHEEL})
    with pytest.raises(ReleaseRunError, match='never served'):
        release_run.readback('pypi', 'daecore', '0.3.1', dist, attempts=3, wait=0)
    assert net.requests.count('https://pypi.org/pypi/daecore/0.3.1/json') == 3


def test_readback_refuses_a_yanked_file(net, tmp_path):
    dist = _dist(tmp_path, FILES)
    _index(net, FILES, yanked={'daecore-0.3.1.tar.gz'})
    with pytest.raises(ReleaseRunError, match='yanked'):
        release_run.readback('pypi', 'daecore', '0.3.1', dist)


def test_readback_rides_out_an_index_that_cannot_answer_for_a_moment(net, tmp_path):
    dist = _dist(tmp_path, FILES)
    _index(net, FILES)
    listing = 'https://pypi.org/pypi/daecore/0.3.1/json'
    answer, failures = net.routes[listing], iter([release_run.Unavailable('HTTP 503')])

    def flaky():
        if failure := next(failures, None):
            raise failure
        return answer

    net.routes[listing] = flaky
    release_run.readback('pypi', 'daecore', '0.3.1', dist, attempts=2, wait=0)
    assert net.requests.count(listing) == 2


def test_precheck_refuses_a_version_whose_matching_file_was_yanked(net, tmp_path):
    """A yanked version stays yanked; adding files to it would publish nothing usable."""
    dist = _dist(tmp_path, FILES)
    _index(net, {'daecore-0.3.1-py3-none-any.whl': WHEEL}, yanked={'daecore-0.3.1-py3-none-any.whl'})
    with pytest.raises(ReleaseRunError, match='yanked'):
        release_run.precheck('pypi', 'daecore', '0.3.1', dist)


def test_a_retry_may_add_missing_files_but_never_replace_one(net, tmp_path):
    dist = _dist(tmp_path, FILES)
    release_run.precheck('pypi', 'daecore', '0.3.1', dist)
    _index(net, {'daecore-0.3.1-py3-none-any.whl': WHEEL})
    release_run.precheck('pypi', 'daecore', '0.3.1', dist)
    _index(net, {'daecore-0.3.1-py3-none-any.whl': b'an earlier, different build'})
    with pytest.raises(ReleaseRunError, match='different'):
        release_run.precheck('pypi', 'daecore', '0.3.1', dist)


# --- the compiled core -----------------------------------------------------

CORE_WHEELS = {f'daecore_core-0.3.1-cp314-cp314-{platform}.whl': f'core {platform}'.encode()
               for platform in ('manylinux_2_28_x86_64', 'win_amd64', 'macosx_11_0_arm64')}


def _lock(tmp_path, version='0.3.1', wheels=CORE_WHEELS):
    hashes = ''.join(f' \\\n    --hash=sha256:{_sha(data)}' for data in wheels.values())
    lock = tmp_path / 'core.lock'
    lock.write_text(f'daecore-core=={version}{hashes}\n', encoding='utf-8')
    return lock


CORE_SDIST = {'daecore_core-0.3.1.tar.gz': b'core sdist'}


def _pypi_core(net, files, *, yanked=()):
    urls = [{'filename': name, 'url': f'https://files.example/{name}', 'yanked': name in yanked,
             'digests': {'sha256': _sha(data)}} for name, data in files.items()]
    net.json('https://pypi.org/pypi/daecore-core/0.3.1/json', {'urls': urls})
    for name, data in files.items():
        net.routes[f'https://files.example/{name}'] = data


def test_an_unchanged_core_comes_from_pypi_by_its_locked_hashes(net, tmp_path):
    _pypi_core(net, {**CORE_WHEELS, **CORE_SDIST})
    source = release_run.core_wheels(REPO, _lock(tmp_path), tmp_path / 'wheels', None)
    assert source == {'version': '0.3.1', 'source': 'pypi'}
    assert sorted(path.name for path in (tmp_path / 'wheels').iterdir()) == sorted(CORE_WHEELS)
    assert release_run.core_ready(_lock(tmp_path))


def test_a_changed_core_comes_from_its_rehearsed_pre_release(net, tmp_path):
    core_tag, core_sha, core_release = 'core-v0.3.1', 'c' * 40, 9
    staged = tmp_path / 'core-build'
    staged.mkdir()
    for name, data in {**CORE_WHEELS, **CORE_SDIST}.items():
        (staged / name).write_bytes(data)
    receipt = release_run.write_receipt(tmp_path / 'core-receipt.json', package='daecore-core', tag=core_tag,
                                        sha=core_sha, release_id=core_release, repo=REPO, run_id=5,
                                        run_attempt=1, dist=staged)
    net.json(f'{API}/repos/{REPO}/releases?per_page=100&page=1',
             [{'tag_name': 'v0.3.0', 'id': 1}, {'tag_name': core_tag, 'id': core_release}])
    net.json(f'{API}/repos/{REPO}/commits/{core_tag}', {'sha': core_sha})
    net.json(_page(f'/repos/{REPO}/actions/workflows/core-publish.yml/runs?event=release&head_sha={core_sha}'),
             {'workflow_runs': [{'id': 5, 'head_branch': core_tag, 'head_sha': core_sha}]})
    _keep(net, 5, {(51, 'core-ubuntu-latest'): CORE_WHEELS, (52, 'core-source'): CORE_SDIST,
                   (53, f'rehearsal-receipt-{core_release}'): {release_run.RECEIPT: json.dumps(receipt).encode()}})
    source = release_run.core_wheels(REPO, _lock(tmp_path), tmp_path / 'wheels', None)
    assert source == {'version': '0.3.1', 'source': 'pre-release', 'tag': core_tag, 'release_id': core_release}
    assert sorted(path.name for path in (tmp_path / 'wheels').iterdir()) == sorted(CORE_WHEELS)
    assert not release_run.core_ready(_lock(tmp_path))


@pytest.mark.parametrize(('files', 'yanked'), [
    ({**dict(list(CORE_WHEELS.items())[:2]), **CORE_SDIST}, ()),
    (CORE_WHEELS, ()),
    ({**CORE_WHEELS, **CORE_SDIST}, (next(iter(CORE_WHEELS)),)),
    ({**CORE_WHEELS, **CORE_SDIST}, tuple(CORE_SDIST)),
], ids=['a wheel missing', 'no source archive', 'a wheel yanked', 'source archive yanked'])
def test_an_unfinished_or_withdrawn_core_on_pypi_is_not_ready(net, tmp_path, files, yanked):
    """Main must not be published against a core release that is incomplete or yanked."""
    _pypi_core(net, files, yanked=yanked)
    assert not release_run.core_ready(_lock(tmp_path))


def test_an_unhashed_core_lock_is_refused(tmp_path):
    lock = tmp_path / 'core.lock'
    lock.write_text('daecore-core==0.3.1\n', encoding='utf-8')
    with pytest.raises(ReleaseRunError, match='no hashed core wheels'):
        release_run.core_ready(lock)


def test_the_core_tag_maps_to_its_wheel_version_as_the_core_checker_does():
    assert release_run.core_python_version('0.3.0-rc.1') == '0.3.0rc1'
    assert release_run.core_python_version('0.3.1') == '0.3.1'


# --- releases to update from -----------------------------------------------

def _releases(net, *tags, draft=(), prerelease=()):
    net.json(f'{API}/repos/{REPO}/releases?per_page=100&page=1', [
        {'tag_name': tag, 'id': number, 'draft': tag in draft, 'prerelease': tag in prerelease}
        for number, tag in enumerate(tags, start=1)])


@pytest.mark.parametrize(('version', 'expected'), [
    ('0.4.7', []),
    ('0.4.8', []),
    ('0.4.9', ['0.4.8']),
    ('0.4.10', ['0.4.8', '0.4.9']),
    ('0.4.11', ['0.4.8', '0.4.10']),
])
def test_a_build_updates_from_the_floor_and_the_release_before_it_but_never_from_an_older_one(
        net, monkeypatch, version, expected):
    monkeypatch.setattr(release_run, 'UPDATE_FLOOR', '0.4.8')
    _releases(net, 'v0.4.6', 'v0.4.7', 'v0.4.8', 'v0.4.9', 'v0.4.10')
    assert release_run.update_baselines(REPO, version, None) == expected


def test_only_a_final_daecore_release_is_a_start(net, monkeypatch):
    monkeypatch.setattr(release_run, 'UPDATE_FLOOR', '0.4.5')
    _releases(net, 'core-v0.4.8', 'v0.4.8rc1', 'v0.4.7', 'v0.4.6', 'v0.4.5', draft=['v0.4.7'], prerelease=['v0.4.6'])
    assert release_run.update_baselines(REPO, '0.4.9', None) == ['0.4.5']
    # A list without the floor cannot be complete, so nothing may be concluded from it.
    _releases(net, 'v0.4.7', 'v0.4.6')
    with pytest.raises(ReleaseRunError, match='does not list the release 0.4.5'):
        release_run.update_baselines(REPO, '0.4.9', None)


def _wheel_with_its_core_lock(tmp_path):
    return _zip({'daecore/_release/core.lock': _lock(tmp_path).read_bytes()})


def _floor(net, tmp_path, monkeypatch):
    """Make 0.3.1 the floor: PyPI serves its files and the repository keeps their record."""
    files = {name: data for name, data in _DISTRIBUTIONS.values()}
    files[_DISTRIBUTIONS['linux'][0]] = _wheel_with_its_core_lock(tmp_path)
    _index(net, files)
    _pypi_core(net, {**CORE_WHEELS, **CORE_SDIST})
    record = json.dumps({'artifacts': {name: {'filename': name, 'sha256': _sha(data)}
                                       for name, data in files.items()}}).encode()
    (tmp_path / 'record.json.xz').write_bytes(lzma.compress(record))
    monkeypatch.setattr(release_run, 'UPDATE_FLOOR', '0.3.1')
    monkeypatch.setattr(release_run, 'FLOOR_RECORD', tmp_path / 'record.json.xz')
    return files, record


def test_the_floor_needs_no_rehearsal_that_github_deletes(net, tmp_path, monkeypatch):
    files, record = _floor(net, tmp_path, monkeypatch)
    earlier = tmp_path / 'earlier'
    release_run.fetch_baseline(REPO, '0.3.1', earlier, None)
    assert {path.name: path.read_bytes() for path in (earlier / 'packages').iterdir()} == files
    assert (earlier / 'release-custody.json').read_bytes() == record
    assert sorted(path.name for path in (earlier / 'core').iterdir()) == sorted(CORE_WHEELS)
    assert not [url for url in net.requests if url.startswith(API)]


@pytest.mark.parametrize(('lost', 'problem'), [(False, 'different bytes'), (True, 'no longer serves')])
def test_a_floor_file_that_pypi_changed_or_lost_is_refused(net, tmp_path, monkeypatch, lost, problem):
    files, _ = _floor(net, tmp_path, monkeypatch)
    name = _DISTRIBUTIONS['sdist'][0]
    if lost:
        _index(net, {kept: data for kept, data in files.items() if kept != name})
    else:
        net.routes[f'https://files.example/{name}'] = b'other bytes'
    with pytest.raises(ReleaseRunError, match=f'{problem}.*{name}'):
        release_run.fetch_baseline(REPO, '0.3.1', tmp_path / 'earlier', None)


def test_any_other_start_is_the_build_its_rehearsal_proved(net, tmp_path, monkeypatch):
    monkeypatch.setattr(release_run, 'UPDATE_FLOOR', '0.3.0')
    monkeypatch.setitem(_DISTRIBUTIONS, 'linux', (_DISTRIBUTIONS['linux'][0], _wheel_with_its_core_lock(tmp_path)))
    _pypi_core(net, {**CORE_WHEELS, **CORE_SDIST})
    _rehearsed(net, tmp_path)
    net.json(f'{API}/repos/{REPO}/releases/tags/{TAG}', {'id': RELEASE_ID})
    net.json(f'{API}/repos/{REPO}/commits/{TAG}', {'sha': SHA})
    earlier = tmp_path / 'earlier'
    release_run.fetch_baseline(REPO, '0.3.1', earlier, None)
    assert json.loads((earlier / 'release-custody.json').read_bytes()) == _manifest()
    assert sorted(path.name for path in (earlier / 'core').iterdir()) == sorted(CORE_WHEELS)


def test_an_expired_previous_release_leaves_the_floor_and_says_so(net, tmp_path, monkeypatch, capsys):
    _floor(net, tmp_path, monkeypatch)
    _releases(net, 'v0.3.2', 'v0.3.1')
    # Only a build GitHub deleted may be left out: a release that cannot be read stops the run.
    with pytest.raises(ReleaseRunError, match='not found'):
        release_run.gather_baselines(REPO, '0.3.3', tmp_path / 'unread', None)
    net.json(f'{API}/repos/{REPO}/releases/tags/v0.3.2', {'id': 2})
    net.json(f'{API}/repos/{REPO}/commits/v0.3.2', {'sha': SHA})
    net.json(_page(f'/repos/{REPO}/actions/workflows/publish.yml/runs?event=release&head_sha={SHA}'), {'workflow_runs': []})
    assert release_run.gather_baselines(REPO, '0.3.3', tmp_path / 'earlier', None) == ['0.3.1']
    assert '::warning title=No update from 0.3.2 is tested::no rehearsal of v0.3.2' in capsys.readouterr().out

    def expired(*_args):
        raise release_run.NoRehearsal('no rehearsal')

    monkeypatch.setattr(release_run, 'core_wheels', expired)
    with pytest.raises(release_run.NoRehearsal):
        release_run.gather_baselines(REPO, '0.3.3', tmp_path / 'no-floor', None)


def test_the_kept_record_is_the_floor_as_it_was_published():
    record = json.loads(lzma.decompress(release_run.FLOOR_RECORD.read_bytes()))
    assert record['package'] == {'name': 'daecore', 'version': release_run.UPDATE_FLOOR}
    assert record['release'] == {'ineligible_reason': None, 'production_eligible': True,
                                 'release_tag': f'v{release_run.UPDATE_FLOOR}'}
    assert set(record['artifacts']) == {'sdist', 'linux', 'darwin', 'win32'}


def test_the_update_command_reports_the_starts_for_this_checkouts_version(monkeypatch, tmp_path, capsys):
    asked, found = [], ['0.4.8', '0.4.9']
    monkeypatch.setattr(release_run, 'gather_baselines', lambda *args: asked.append(args) or found)
    monkeypatch.setenv('GH_TOKEN', 'token')
    assert release_run.main(['update-baselines', '--repo', REPO, '--dest', str(tmp_path)]) == 0
    assert asked == [(REPO, build_release.package_version(), tmp_path, 'token')]
    assert capsys.readouterr().out == 'versions=["0.4.8", "0.4.9"]\n'
    found.clear()
    assert release_run.main(['update-baselines', '--repo', REPO, '--dest', str(tmp_path)]) == 0
    notice, versions = capsys.readouterr().out.splitlines()
    assert notice.startswith('::notice title=No update is tested::') and versions == 'versions=[]'


def test_the_receipt_is_deterministic_and_lists_only_distributions(tmp_path):
    dist = _dist(tmp_path, {**FILES, 'notes.txt': b'x', 'daecore-0.3.1.tar.gz.publish.attestation': b'{}'})
    first = release_run.write_receipt(tmp_path / 'a.json', package='daecore', tag=TAG, sha=SHA, release_id=1,
                                      repo=REPO, run_id=2, run_attempt=1, dist=dist)
    release_run.write_receipt(tmp_path / 'b.json', package='daecore', tag=TAG, sha=SHA, release_id=1,
                              repo=REPO, run_id=2, run_attempt=1, dist=dist)
    assert (tmp_path / 'a.json').read_bytes() == (tmp_path / 'b.json').read_bytes()
    assert sorted(first['files']) == sorted(FILES)


def test_the_commands_exist(capsys):
    with pytest.raises(SystemExit):
        release_run.main(['--help'])
    out = capsys.readouterr().out
    for command in ('gate', 'stable', 'receipt', 'fetch-rehearsal', 'readback', 'precheck', 'core-wheels',
                    'core-ready', 'update-baselines'):
        assert command in out
