"""`update-available` doctor check: compatibility-aware version compare, fail-soft.

INFO when a newer compatible release exists on PyPI (same major, and same minor
under 0.x) with the plain `daecore update` next-action; INFO with an explicit
`--source` next-action for a newer release that crosses a breaking boundary
(cross-major, or cross-minor under 0.x — the updater refuses those on its own);
OK for same-or-older; SKIP on any poll / parse failure. The status is never FAIL
or WARN, so this check can never move the doctor exit code — it is purely a
nudge, and the network poll must never fail a health run.

The check is also gated behind the same update-polling opt-in the daemon's
background updater uses (`auto_update.auto_update_enabled`): with polling
disabled — the out-of-the-box default — it must SKIP without ever calling
`poll_pypi_latest`, so a plain `daecore doctor` run never phones PyPI.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.daemon import auto_update  # noqa: E402
from daecore.daemon.auto_update import VersionPollResult  # noqa: E402
from daecore.doctor import checks  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_auto_update_env(monkeypatch):
    """Isolate every test from the ambient environment.

    `auto_update_enabled()` checks `DAECORE_AUTO_UPDATE` before it looks at
    config — if that var happened to be set in the runner's environment it
    would silently override the config-driven fixtures below.
    """
    monkeypatch.delenv('DAECORE_AUTO_UPDATE', raising=False)


def _config(*, auto: bool | None) -> SimpleNamespace:
    """Minimal config shape `auto_update_enabled` reads via getattr."""
    return SimpleNamespace(update=SimpleNamespace(auto=auto))


def _run(*, installed: str, poll: VersionPollResult, auto: bool | None = True):
    """Run the check with polling enabled by default (`auto=True`).

    The gating tests below override `auto` explicitly; every other case here
    exercises the post-gate version-compare logic, so it stays enabled.
    """
    config = _config(auto=auto)
    with patch.object(auto_update, '_current_package_version', return_value=installed), \
         patch.object(auto_update, 'poll_pypi_latest', return_value=poll):
        return checks._check_update_available(config)


def test_newer_same_major_is_info():
    finding = _run(installed='1.2.0', poll=VersionPollResult(latest_version='1.3.0'))
    assert finding.status == 'INFO'
    assert '1.3.0' in finding.message
    assert 'daecore update' in finding.message
    # Clarifies the version-number vs code-identity axis so the finding does not
    # read as contradictory with `daecore update` reporting "already current".
    assert 'already current' in finding.message


def test_same_version_is_ok():
    finding = _run(installed='1.2.0', poll=VersionPollResult(latest_version='1.2.0'))
    assert finding.status == 'OK'


def test_local_build_ahead_of_pypi_is_ok():
    # A dev/source build can be ahead of the published version — nothing to do.
    finding = _run(installed='1.3.0', poll=VersionPollResult(latest_version='1.2.0'))
    assert finding.status == 'OK'


def test_newer_major_is_info_with_explicit_next_action():
    # The bare updater refuses a breaking-version bump on its own, so a newer
    # major is surfaced with the EXPLICIT next-action rather than the plain
    # `daecore update` hint (which would refuse) — and never silently
    # claimed "current".
    finding = _run(installed='1.2.0', poll=VersionPollResult(latest_version='2.0.0'))
    assert finding.status == 'INFO'
    assert 'breaking version boundary' in finding.message
    assert '--source daecore==2.0.0' in finding.message


def test_newer_zerox_minor_is_breaking_with_explicit_next_action():
    # Under 0.x a minor bump is breaking, so the check surfaces it the same way
    # as a cross-major bump: INFO with the explicit `--source` next-action.
    finding = _run(installed='0.1.0', poll=VersionPollResult(latest_version='0.2.0'))
    assert finding.status == 'INFO'
    assert 'breaking version boundary' in finding.message
    assert '--source daecore==0.2.0' in finding.message


def test_poll_error_is_skip():
    finding = _run(
        installed='1.2.0',
        poll=VersionPollResult(latest_version=None, error='pypi-unreachable: timeout'),
    )
    assert finding.status == 'SKIP'


def test_poll_exception_is_skip():
    config = _config(auto=True)
    with patch.object(auto_update, '_current_package_version', return_value='1.2.0'), \
         patch.object(auto_update, 'poll_pypi_latest', side_effect=RuntimeError('boom')):
        finding = checks._check_update_available(config)
    assert finding.status == 'SKIP'


def test_never_fail_or_warn():
    # Exhaustive over the outcome classes: no input yields FAIL/WARN, so the
    # check can never move the doctor exit code.
    cases = [
        ('1.3.0', None), ('1.2.0', None), ('2.0.0', None),
        (None, 'pypi-unreachable'), ('not-a-version', None),
    ]
    for latest, error in cases:
        finding = _run(
            installed='1.2.0',
            poll=VersionPollResult(latest_version=latest, error=error),
        )
        assert finding.status in ('INFO', 'OK', 'SKIP'), (latest, error, finding.status)


# ---------------------------------------------------------------------------
# Update-polling opt-in gate: no-phone-home by default.
# ---------------------------------------------------------------------------

def test_disabled_by_default_is_skip_and_never_polls():
    """A config with no `[update]` section at all is the real-world default."""
    config = SimpleNamespace()  # no `update` attribute
    with patch.object(auto_update, 'poll_pypi_latest') as mock_poll:
        finding = checks._check_update_available(config)
    assert finding.status == 'SKIP'
    assert 'disabled' in finding.message.lower()
    mock_poll.assert_not_called()


def test_explicitly_disabled_is_skip_and_never_polls():
    config = _config(auto=False)
    with patch.object(auto_update, 'poll_pypi_latest') as mock_poll:
        finding = checks._check_update_available(config)
    assert finding.status == 'SKIP'
    assert '--auto on' in finding.message
    mock_poll.assert_not_called()


def test_enabled_polls_pypi_and_newer_version_is_info():
    config = _config(auto=True)
    poll = VersionPollResult(latest_version='9.9.9')
    with patch.object(auto_update, '_current_package_version', return_value='1.0.0'), \
         patch.object(auto_update, 'poll_pypi_latest', return_value=poll) as mock_poll:
        finding = checks._check_update_available(config)
    mock_poll.assert_called_once()
    assert finding.status == 'INFO'
    assert '9.9.9' in finding.message
