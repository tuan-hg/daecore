"""Version ordering for daemon handoffs: an older caller is a downgrade, and a malformed one is refused."""
from daecore.daemon.version_policy import is_downgrade


class DowngradeRefusedTests:
    def test_older_target_is_downgrade(self):
        assert is_downgrade('0.0.9', '0.1.0') is True
        assert is_downgrade('0.1.0', '0.2.0') is True
        assert is_downgrade('1.0.0', '2.0.0') is True

    def test_same_version_is_not_downgrade(self):
        assert is_downgrade('0.1.0', '0.1.0') is False

    def test_newer_target_is_not_downgrade(self):
        assert is_downgrade('0.2.0', '0.1.0') is False
        assert is_downgrade('1.0.0', '0.9.9') is False

    def test_prerelease_suffix_handled(self):
        assert is_downgrade('1.0.0rc1', '1.0.0rc2') is True
        assert is_downgrade('1.0.0rc2', '1.0.0rc1') is False
        assert is_downgrade('1.0.0rc2', '1.0.0') is True
        assert is_downgrade('1.0.0', '1.0.0rc2') is False

    def test_malformed_target_fails_closed(self):
        assert is_downgrade('not-a-version', '1.0.0') is True
