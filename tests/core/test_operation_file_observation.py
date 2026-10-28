"""Work metadata and live leases are observations, never release decisions."""
import pytest

from daecore.artifact_observation import ObservationBudget
from daecore.operation_files import WorkArea


@pytest.mark.parametrize('state', ['ready', 'retained'])
def test_work_observation_preserves_payload_and_control_files(tmp_path, state):
    area = WorkArea(tmp_path)
    with area.allocate('snapshot', state=state, reason='recorded dependency', cleanup_on_exit=False) as group:
        group.payload.write_bytes(b'preserve this snapshot')
        before = {path.name: path.read_bytes() for path in group.path.iterdir() if path.is_file()}
        observed, = area.observe_artifacts(ObservationBudget())
        assert observed.cleanup == ('deferred' if state == 'ready' else 'protected')
        assert observed.verification.state == 'metadata'
        assert observed.blockers
        assert {path.name: path.read_bytes() for path in group.path.iterdir() if path.is_file()} == before
    observed, = area.observe_artifacts(ObservationBudget())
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
    observed, = area.observe_artifacts(ObservationBudget())
    assert observed.path == str(residue)
    assert observed.compatibility == 'unknown' and observed.cleanup == 'protected'
    assert observed.blockers
    assert residue.read_bytes() == b'unknown recovery value'


def test_publication_staging_is_disclosed_without_claiming_release(tmp_path):
    area = WorkArea(tmp_path)
    with area.atomic_file() as staged:
        staged.write(b'publication in progress')
        observed, = area.observe_artifacts(ObservationBudget())
        assert observed.path == str(staged.path)
        assert observed.role == 'publication_staging' and observed.cleanup == 'retained'
        assert observed.size.reclaimable is None
        assert staged.path.read_bytes() == b'publication in progress'
