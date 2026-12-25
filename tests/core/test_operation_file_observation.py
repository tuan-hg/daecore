"""Work metadata and live leases are observations, never release decisions."""
import pytest

from daecore.artifact_observation import ObservationBudget
from daecore.operation_files import observation, publication
from daecore.operation_files.work_area import WorkArea
from daecore.resources.artifacts import needs_attention


@pytest.mark.parametrize('state', ['ready', 'retained'])
def test_work_observation_preserves_payload_and_control_files(tmp_path, state):
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', state=state, reason='recorded dependency', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'preserve this snapshot')
        before = {path.name: path.read_bytes() for path in group.path.iterdir() if path.is_file()}
        observed, = observation.observe(area, ObservationBudget())
        assert observed.cleanup == ('deferred' if state == 'ready' else 'protected')
        assert observed.verification.state == 'metadata'
        assert observed.blockers
        assert {path.name: path.read_bytes() for path in group.path.iterdir() if path.is_file()} == before
    observed, = observation.observe(area, ObservationBudget())
    assert observed.cleanup == ('eligible' if state == 'ready' else 'protected')
    assert observed.size.reclaimable is None
    assert group.payload.read_bytes() == b'preserve this snapshot'


@pytest.mark.parametrize('name', ['unclassified.dump', '.unclassified.dump'])
def test_unrecognized_work_residue_is_visible_and_protected(tmp_path, name):
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', reason='establish owned work root'):
        pass
    residue = area.root / name
    residue.write_bytes(b'unknown recovery value')
    observed, = observation.observe(area, ObservationBudget())
    assert observed.path == str(residue)
    assert observed.compatibility == 'unknown' and observed.cleanup == 'protected'
    assert observed.blockers
    assert residue.read_bytes() == b'unknown recovery value'


def test_held_work_of_a_kind_this_release_never_creates_needs_attention(tmp_path):
    area = WorkArea(tmp_path)
    for kind, state in (('retired-tool', 'resumable'), ('retired-scan', 'ready'), ('checkpoint', 'retained')):
        with area.allocate(kind, state=state, reason='recorded dependency', cleanup_on_exit=False) as group:
            group.payload.write_bytes(b'preserve this copy')
    observed = {item.identity.rsplit('-', 1)[0]: item for item in observation.observe(area, ObservationBudget())}
    orphan, released, owned = observed['retired-tool'], observed['retired-scan'], observed['checkpoint']
    assert orphan.role == 'orphaned_work' and orphan.cleanup == 'protected'
    assert needs_attention(orphan) and 'retired-tool' in orphan.blockers[0]
    assert released.role == 'ready' and released.cleanup == 'eligible' and not needs_attention(released)
    assert owned.role == 'retained' and owned.cleanup == 'protected' and not needs_attention(owned)
    assert (tmp_path / 'work' / orphan.identity / 'payload').read_bytes() == b'preserve this copy'


def test_publication_staging_is_disclosed_without_claiming_release(tmp_path):
    area = WorkArea(tmp_path)
    with publication.staged_file(area) as staged:
        staged.write(b'publication in progress')
        observed, = observation.observe(area, ObservationBudget())
        assert observed.path == str(staged.path)
        assert observed.role == 'publication_staging' and observed.cleanup == 'retained'
        assert observed.size.reclaimable is None
        assert staged.path.read_bytes() == b'publication in progress'
