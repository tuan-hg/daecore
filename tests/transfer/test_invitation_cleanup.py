"""Invitation cleanup records another version wrote prove no ownership of a receive file."""
from __future__ import annotations

import hashlib
import json

from daecore.transfer.invitation_cleanup import (
    collect_invitation_cleanup,
    retain_invitation_cleanup,
)


def test_another_versions_record_is_released_and_its_receive_file_kept(tmp_path):
    home = tmp_path / 'home'
    home.mkdir()
    receive = tmp_path / 'invitation.daecore-transfer'
    receive.write_bytes(b'invitation')
    request_id = 'a' * 64
    group = retain_invitation_cleanup(
        home, request_id=request_id, operation_id='b' * 32, journal_id='c' * 32,
        receive_file=receive, receive_file_sha256=hashlib.sha256(b'invitation').hexdigest(),
    )
    payload = group / 'payload'
    record = json.loads(payload.read_text(encoding='utf-8'))
    payload.write_text(json.dumps({**record, 'schema': record['schema'] + 1}), encoding='utf-8')

    result = collect_invitation_cleanup(home, request_id)[0]

    assert result.status == 'changed' and 'another Daecore version' in result.reason
    assert receive.read_bytes() == b'invitation'
    assert collect_invitation_cleanup(home, request_id)[0].status in {'removed', 'absent'}
    assert receive.read_bytes() == b'invitation'
