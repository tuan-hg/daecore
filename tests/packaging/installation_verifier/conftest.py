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
