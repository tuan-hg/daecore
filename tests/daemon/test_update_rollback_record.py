"""An installed update repairs a rollback record that nothing else touches."""
from __future__ import annotations

import json

from daecore.daemon import runtime
from daecore.daemon.update import transaction
from tests.daemon.test_update_transaction import installation  # noqa: F401


def test_installing_a_version_replaces_a_damaged_rollback_record(installation):  # noqa: F811
    """Status tells people that installing a newer version ends the pause a damaged record causes."""
    item = installation
    (item.home / 'runtime' / 'current.rollback').write_bytes(b'')
    assert runtime.health().rollback_error
    transaction._execute(item.payload, item.directory)
    assert json.loads((item.directory / 'result.json').read_text())['status'] == 'committed'
    assert runtime.health().rollback_error is None
