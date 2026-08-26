"""Coverage for `daecore disable` / `daecore enable` / `daecore status`.

Memory lifecycle integration contract:

- Sentinel file at `$DAECORE_HOME/disabled` (user) or
  `<project>/.daecore/disabled` (project).
- The MCP launcher and relay check for the sentinel and fence tool
  calls while it is present.
- Memory store reads/writes unchanged — only the host-integration
  layer is gated.
- Idempotent: re-running disable on disabled scope is `noop`; same for
  enable on enabled scope.
- `--dry-run` reports intent without touching disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("control_plane_authority")

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.sentinel.lifecycle import (  # noqa: E402
    disable,
    enable,
    is_disabled,
    is_disabled_any,
    sentinel_path,
    status,
    user_daecore_home,
)


@pytest.fixture
def fake_daecore_home(monkeypatch, tmp_path):
    """Redirect `$DAECORE_HOME` so each test starts with an empty fake home.

    Using DAECORE_HOME (not Path.home patching) keeps the test honest:
    real users on the relocated-venv setup point DAECORE_HOME elsewhere,
    and the lifecycle module must honor it.
    """
    daecore_home = tmp_path / 'fake-daecore-home'
    daecore_home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(daecore_home))
    return daecore_home


def test_user_scope_round_trip(fake_daecore_home, tmp_path):
    """disable → enable on user-scope restores original state."""
    project = tmp_path / 'project'
    project.mkdir()
    sentinel = fake_daecore_home / 'disabled'
    assert not sentinel.exists()
    assert not is_disabled(scope='user')

    results = disable(scope='user', project_root=project)
    assert [r.status for r in results] == ['created']
    assert sentinel.exists()
    assert is_disabled(scope='user')

    results = enable(scope='user', project_root=project)
    assert [r.status for r in results] == ['removed']
    assert not sentinel.exists()
    assert not is_disabled(scope='user')


def test_project_scope_round_trip(fake_daecore_home, tmp_path):
    """Project-scope sentinel lives under `<project>/.daecore/disabled`."""
    project = tmp_path / 'project'
    project.mkdir()
    sentinel = project / '.daecore' / 'disabled'
    assert not sentinel.exists()

    disable(scope='project', project_root=project)
    assert sentinel.exists()
    assert is_disabled(scope='project', project_root=project)
    # User-scope independently OFF — project disable must not leak.
    assert not is_disabled(scope='user')

    enable(scope='project', project_root=project)
    assert not sentinel.exists()


def test_idempotent_disable(fake_daecore_home, tmp_path):
    """A second disable on the same scope is a noop, not an error."""
    project = tmp_path / 'project'
    project.mkdir()
    first = disable(scope='user', project_root=project)
    second = disable(scope='user', project_root=project)
    assert first[0].status == 'created'
    assert second[0].status == 'noop'


def test_idempotent_enable(fake_daecore_home, tmp_path):
    """Enabling an already-enabled scope is a noop."""
    project = tmp_path / 'project'
    project.mkdir()
    results = enable(scope='user', project_root=project)
    assert results[0].status == 'noop'


def test_dry_run_mode_is_retired(fake_daecore_home, tmp_path):
    # The lifecycle toggles apply or refuse; the observation mode left with
    # the CLI flag, so a stale dry_run caller fails loudly instead of
    # silently applying.
    project = tmp_path / 'project'
    project.mkdir()
    with pytest.raises(TypeError):
        disable(scope='user', project_root=project, dry_run=True)
    with pytest.raises(TypeError):
        enable(scope='user', project_root=project, dry_run=True)
    assert not (fake_daecore_home / 'disabled').exists()


def test_scope_all_with_project_root_disables_both(fake_daecore_home, tmp_path):
    """`--scope all` toggles both layers in one call when project root is supplied."""
    project = tmp_path / 'project'
    project.mkdir()
    results = disable(scope='all', project_root=project)
    statuses = {r.scope: r.status for r in results}
    assert statuses == {'user': 'created', 'project': 'created'}
    assert is_disabled_any(project_root=project)


def test_scope_all_without_root_raises(fake_daecore_home):
    """`scope='all'` with no project_root fails loud rather than silently
    disabling only user scope.

    The CLI always defaults project_root to CWD, so this guards the
    programmatic API — consistent with sentinel_path() and disable()'s
    documented contract.
    """
    with pytest.raises(ValueError):
        disable(scope='all', project_root=None)


def test_status_reports_both_scopes(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    report = status(project_root=project)
    assert report.user_disabled is False
    assert report.project_disabled is False
    assert report.daecore_home == fake_daecore_home

    disable(scope='user', project_root=project)
    report = status(project_root=project)
    assert report.user_disabled is True
    assert report.project_disabled is False
    assert any('disabled installation-wide' in note for note in report.notes)


def test_status_notes_no_memory_store_present(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    report = status(project_root=project)
    assert report.memory_store_present is False
    assert any('No memory store' in note for note in report.notes)


def test_status_detects_present_memory_store(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    store = fake_daecore_home / 'projects' / 'default' / 'store.enc'
    store.parent.mkdir(parents=True)
    store.write_bytes(b'encrypted')
    report = status(project_root=project)
    assert report.memory_store_present is True
    # No "No memory store" note when one is present.
    assert not any('No memory store' in note for note in report.notes)


def test_status_does_not_treat_unrelated_project_store_as_generated_memory(
    fake_daecore_home, tmp_path,
):
    """Only projects/default is the generated-memory authority."""
    project = tmp_path / 'project'
    project.mkdir()
    store_dir = fake_daecore_home / 'projects' / 'workspace-a'
    store_dir.mkdir(parents=True)
    (store_dir / 'store.enc').write_bytes(b'\x00encrypted-store-bytes')
    report = status(project_root=project)
    assert report.memory_store_present is False
    assert any('No memory store' in note for note in report.notes)


def test_is_disabled_any_short_circuits_on_user_scope(fake_daecore_home, tmp_path):
    """is_disabled_any is the hook + MCP gate. User scope alone trips it."""
    project = tmp_path / 'project'
    project.mkdir()
    disable(scope='user', project_root=project)
    # Project scope still enabled — but user scope alone is enough.
    assert is_disabled_any(project_root=project)


def test_disable_preserves_memory_store(fake_daecore_home, tmp_path):
    """The whole point: lifecycle toggle does NOT touch memory."""
    project = tmp_path / 'project'
    project.mkdir()
    store = fake_daecore_home / 'projects' / 'default' / 'store.enc'
    store.parent.mkdir(parents=True)
    store.write_bytes(b'must survive disable')

    disable(scope='user', project_root=project)
    assert store.read_bytes() == b'must survive disable'

    enable(scope='user', project_root=project)
    assert store.read_bytes() == b'must survive disable'


def test_sentinel_body_records_reason_and_timestamp(fake_daecore_home, tmp_path):
    """The sentinel is more than a flag — it records WHY for status output."""
    project = tmp_path / 'project'
    project.mkdir()
    disable(scope='user', project_root=project, reason='A/B testing without daecore')

    sentinel = fake_daecore_home / 'disabled'
    body = json.loads(sentinel.read_text(encoding='utf-8'))
    assert body['reason'] == 'A/B testing without daecore'
    assert 'disabled_at' in body
    assert body['_daecore_owned'] == 'lifecycle.disable-sentinel@1'


def test_sentinel_path_helper_respects_daecore_home(fake_daecore_home, tmp_path):
    project = tmp_path / 'project'
    project.mkdir()
    assert sentinel_path('user') == fake_daecore_home / 'disabled'
    assert sentinel_path('project', project) == project / '.daecore' / 'disabled'
    assert user_daecore_home() == fake_daecore_home


def test_invalid_scope_raises(fake_daecore_home, tmp_path):
    with pytest.raises(ValueError):
        sentinel_path('global')  # type: ignore[arg-type]
