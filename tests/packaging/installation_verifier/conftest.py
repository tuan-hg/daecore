"""Keep verifier unit sandboxes inside pytest's already-owned temp roots."""
import pytest
from installation_verifier import sandbox


@pytest.fixture(autouse=True)
def _unit_sandbox_acl(monkeypatch):
    monkeypatch.setattr(
        sandbox,
        '_windows_user_sid',
        lambda: 'S-1-5-21-verifier-test',
    )
    monkeypatch.setattr(
        sandbox,
        '_restrict_windows_base',
        lambda _base, _sid: None,
    )
    def security(_base, *, descendants=False):
        value = {
            'owner_sid': 'S-1-5-21-verifier-test',
            'protected': True,
            'dacl_present': True,
            'rules': [
                {
                    'sid': sid,
                    'type': 'Allow',
                    'rights': 0x1F01FF,
                    'inherited': False,
                    'inheritance': 3,
                    'propagation': 0,
                }
                for sid in (
                    'S-1-5-21-verifier-test',
                    'S-1-5-18',
                    'S-1-5-32-544',
                )
            ],
        }
        return [value] if descendants else value

    monkeypatch.setattr(sandbox, '_windows_path_security', security)
