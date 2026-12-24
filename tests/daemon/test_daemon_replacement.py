"""Replacement requires matching PID observations and an authenticated drain."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from daecore.daemon import replacement, trust
from daecore.relay_support import identity, processes, protocol
from tests._helpers.daemon_tls import fixture_certificate

HOST, PORT = "127.0.0.1", 7424


@pytest.fixture
def home(monkeypatch, tmp_path) -> Path:
    home = tmp_path / "home"
    home.mkdir(parents=True)
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    return home


def _publish_recovery_pidfile(home: Path, *, start: str | None = None) -> Path:
    from daecore.daemon.pidfile import running_record, write_pidfile

    path = home / "daemon.pid"
    write_pidfile(path, running_record(tls_certificate=fixture_certificate(),
        pid=4321, host=HOST, port=PORT, started_at=1.0,
        version="0.1.0", runtime_fingerprint="older-runtime",
        python_executable=sys.executable, config=None, attach_token="test-attachment",
        process_start_token=start,
    ))
    return path


def _recoverable_daemon(home: Path, monkeypatch, *, start: str | None = None) -> Path:
    """Publish matching pidfile and public health observations for recovery."""
    pidfile = _publish_recovery_pidfile(home, start=start)
    monkeypatch.setattr(
        identity, "read_daemon_health",
        lambda *_args, **_kwargs: {"pid": 4321, "version": "0.1.0", "drain": {"state": "active"}},
    )
    monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: True)
    return pidfile


class RecoverUntrustedDaemonTests:
    def test_public_health_cannot_authorize_a_signal_without_the_secret_proof(self, home, monkeypatch, capsys):
        pidfile = _recoverable_daemon(home, monkeypatch)
        monkeypatch.setattr(trust, "serving_version", lambda: "0.2.0")
        monkeypatch.setattr(identity, "credential_header_detail", lambda *_a, **_k: (None, protocol.TICKET_UNPROVEN))
        signalled = []
        monkeypatch.setattr(replacement, "terminate", lambda pid, _start: signalled.append(pid) or False)

        assert replacement.recover_untrusted_daemon(HOST, PORT) is False
        assert signalled == []
        assert pidfile.is_file()
        [_replacing, note] = capsys.readouterr().err.splitlines()
        assert "could not be authenticated (the daemon identity challenge failed (unproven))" in note

    def test_requires_daecore_health(self, home, monkeypatch):
        monkeypatch.setattr(identity, "read_daemon_health", lambda *_a, **_k: {"ok": True})
        monkeypatch.setattr(
            replacement, "terminate",
            lambda pid, _start: pytest.fail("non-Daecore listener must not be terminated"),
        )

        assert replacement.recover_untrusted_daemon(HOST, PORT) is False

    def test_never_signals_from_a_pidfile_alone(self, home, monkeypatch):
        monkeypatch.setattr(identity, "read_daemon_health", lambda *_a, **_k: None)
        monkeypatch.setattr(
            trust, "owned_daemon_pid",
            lambda *_a, **_k: pytest.fail(
                "pidfile identity must not be consulted without live Daecore health"
            ),
        )
        monkeypatch.setattr(
            replacement, "terminate", lambda pid, _start: pytest.fail("an unobserved process was signalled"),
        )

        assert replacement.recover_untrusted_daemon(HOST, PORT) is False

    def test_never_signals_a_pid_health_does_not_own(self, home, monkeypatch):
        pidfile = _publish_recovery_pidfile(home)
        monkeypatch.setattr(
            identity, "read_daemon_health",
            lambda *_a, **_k: {"pid": 9876, "version": "0.1.0", "drain": {"state": "active"}},
        )
        monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: True)
        monkeypatch.setattr(
            replacement, "terminate", lambda _pid, _start: pytest.fail("stale pidfile process was signalled"),
        )

        assert replacement.recover_untrusted_daemon(HOST, PORT) is False
        assert pidfile.exists()

    def test_terminates_the_proven_daemon_and_clears_its_pidfile(self, home, monkeypatch):
        pidfile = _recoverable_daemon(home, monkeypatch)
        calls = []
        monkeypatch.setattr(trust, "serving_version", lambda: "0.2.0")
        monkeypatch.setattr(
            replacement, "request_replacement",
            lambda host, port, **_kwargs: calls.append(("replace", host, port)) or "unavailable",
        )
        monkeypatch.setattr(replacement, "terminate", lambda pid, _start: calls.append(("terminate", pid)) or True)
        monkeypatch.setattr(
            replacement, "wait_for_endpoint_down",
            lambda host, port: calls.append(("down", host, port)) or True,
        )

        # After authentication, an unanswered drain still permits termination
        # of the proven PID. A failed identity proof never reaches this path.
        assert replacement.recover_untrusted_daemon(HOST, PORT) is True
        assert calls == [("replace", HOST, PORT), ("terminate", 4321), ("down", HOST, PORT)]
        assert not pidfile.exists()

    def test_terminates_only_the_process_its_pidfile_named_before_the_drain(self, home, monkeypatch):
        """A draining daemon deletes its pidfile while it can still run."""
        start = processes.process_start_token(os.getpid())
        pidfile = _recoverable_daemon(home, monkeypatch, start=start)
        stopped = []
        monkeypatch.setattr(trust, "serving_version", lambda: "0.2.0")
        monkeypatch.setattr(replacement, "request_replacement", lambda *_a, **_k: pidfile.unlink() or "accepted")
        monkeypatch.setattr(replacement, "terminate", lambda pid, start: stopped.append((pid, start)) or True)
        monkeypatch.setattr(replacement, "wait_for_endpoint_down", lambda host, port: True)

        assert replacement.recover_untrusted_daemon(HOST, PORT) is True
        assert stopped == [(4321, start)]

    def test_claims_the_version_the_next_spawn_serves(self, home, monkeypatch):
        """Without the claim the daemon can only accept every replacement,
        including one that installs an older runtime."""
        _recoverable_daemon(home, monkeypatch)
        captured: dict = {}
        monkeypatch.setattr(trust, "serving_version", lambda: "9.9.9")
        monkeypatch.setattr(
            replacement, "request_replacement",
            lambda host, port, **kwargs: captured.update(kwargs) or "accepted",
        )
        monkeypatch.setattr(replacement, "terminate", lambda pid, _start: True)
        monkeypatch.setattr(replacement, "wait_for_endpoint_down", lambda host, port: True)

        assert replacement.recover_untrusted_daemon(HOST, PORT) is True
        assert (captured["expected_pid"], captured["target_version"]) == (4321, "9.9.9")

    def test_leaves_a_refusing_daemon_untouched(self, home, monkeypatch, capsys):
        """A refusal proves the running daemon is newer than the runtime the
        next spawn serves. Replacing it would downgrade the service."""
        pidfile = _recoverable_daemon(home, monkeypatch)
        monkeypatch.setattr(trust, "serving_version", lambda: "0.1.0")
        monkeypatch.setattr(replacement, "request_replacement", lambda *_a, **_k: "refused")
        monkeypatch.setattr(
            replacement, "terminate",
            lambda pid, _start: pytest.fail("a refused replacement must not signal the daemon"),
        )

        assert replacement.recover_untrusted_daemon(HOST, PORT) is False
        assert pidfile.exists()
        err = capsys.readouterr().err
        assert "newer than the active runtime" in err
        assert "daecore update" in err

    def test_requires_a_candidate_version(self, home, monkeypatch, capsys):
        _recoverable_daemon(home, monkeypatch)
        monkeypatch.setattr(trust, "serving_version", lambda: None)
        monkeypatch.setattr(
            replacement, "request_replacement",
            lambda *a, **k: pytest.fail("an unversioned candidate reached drain"),
        )
        monkeypatch.setattr(
            replacement, "terminate",
            lambda pid, _start: pytest.fail("an unversioned candidate was allowed to replace"),
        )

        assert replacement.recover_untrusted_daemon(HOST, PORT) is False
        assert "version could not be verified" in capsys.readouterr().err


class ServingVersionTests:
    def _pointed_target(self, home: Path, monkeypatch) -> Path:
        from tests._helpers.runtime_targets import make_runtime_target

        target = make_runtime_target(home, "daecore-2.0.0")
        (home / "runtime" / "current").write_text(str(target), encoding="utf-8")
        return target

    def test_names_the_runtime_the_pointer_selects(self, home, monkeypatch):
        target = self._pointed_target(home, monkeypatch)
        monkeypatch.setattr(
            "daecore.daemon.identity.runtime_version_for_install",
            lambda root: "2.0.0" if root == target.resolve() else None,
        )

        assert trust.serving_version() == "2.0.0"

    def test_uses_the_exact_active_receipt_when_metadata_is_unreadable(self, home, monkeypatch):
        from daecore.daemon.update import state as update_state

        target = self._pointed_target(home, monkeypatch)
        monkeypatch.setattr(
            "daecore.daemon.identity.runtime_version_for_install", lambda _root: None,
        )
        monkeypatch.setattr(
            update_state, "read_update_state",
            lambda: update_state.UpdateState(
                source_kind="published", installed_version="2.0.0",
                runtime_target=str(target),
            ),
        )

        assert trust.serving_version() == "2.0.0"

    def test_a_receipt_for_another_target_proves_nothing(self, home, monkeypatch):
        from daecore.daemon.update import state as update_state

        self._pointed_target(home, monkeypatch)
        monkeypatch.setattr(
            "daecore.daemon.identity.runtime_version_for_install", lambda _root: None,
        )
        monkeypatch.setattr(
            update_state, "read_update_state",
            lambda: update_state.UpdateState(
                source_kind="published", installed_version="2.0.0",
                runtime_target=str(home / "runtime" / "daecore-other"),
            ),
        )

        assert trust.serving_version() is None


class _FakeResponse:
    """What `urlopen` yields: a context manager exposing status and read()."""

    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, _size=None):
        return b'{"state": "drained", "triggered": true}'


def _pin_replace_transport(monkeypatch, outcome):
    """Answer the replacement POST with ``outcome``; collect the sent requests.

    ``outcome`` is either an HTTP status the daemon returns or an exception the
    transport raises. The ticket plumbing has its own tests, so the credential
    here is a pinned header and the proved secret is pinned too.
    """
    sent: list = []

    def fake_urlopen(request, timeout=None):
        sent.append(request)
        if isinstance(outcome, BaseException):
            raise outcome
        return _FakeResponse(outcome)

    monkeypatch.setattr(identity, "urlopen", fake_urlopen)
    monkeypatch.setattr(identity, "daemon_secret_for", lambda _host, _port, **_kwargs: "secret")
    monkeypatch.setattr(
        identity, "credential_header_detail",
        lambda _host, _port, _secret, *, timeout: ({"Authorization": "Bearer v1.ticket"}, "ok"),
    )
    return sent


class ReplacementRequestTests:
    @pytest.mark.parametrize("delay", ["health", "challenge"])
    def test_a_busy_daemon_can_still_prove_itself_before_the_only_post(self, home, monkeypatch, delay):
        _publish_recovery_pidfile(home)
        now = [0.0]
        calls = []

        def spend(seconds):
            now[0] += seconds

        monkeypatch.setattr(time, "monotonic", lambda: now[0])
        monkeypatch.setattr(time, "sleep", spend)
        monkeypatch.setattr(identity, "tcp_alive", lambda *a, **kw: True)

        def health(host, port, *, timeout):
            calls.append("health")
            if delay == "health" and not now[0]:
                spend(min(6.0, timeout))
                if now[0] < 6.0:
                    return None
            return {"pid": 4321, "version": "0.1.0", "drain": {"state": "active"}}

        def challenge(host, port, secret, *, timeout):
            calls.append("challenge")
            if delay == "challenge" and not now[0]:
                spend(timeout)
                return None, protocol.TICKET_TIMED_OUT
            assert now[0] + timeout <= 2 * trust.IDENTITY_PROOF_TIMEOUT_SEC
            return {"Authorization": "Bearer fixture"}, protocol.TICKET_OK

        monkeypatch.setattr(identity, "read_daemon_health", health)
        monkeypatch.setattr(identity, "credential_header_detail", challenge)
        monkeypatch.setattr(identity, "urlopen", lambda *a, **kw: calls.append("post") or _FakeResponse(200))
        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "accepted"
        expected = ["health", "challenge"] * (2 if delay == "challenge" else 1)
        assert calls == [*expected, "post"]

    def test_a_new_identity_after_a_late_challenge_cannot_authorize_the_drain(self, home, monkeypatch):
        _recoverable_daemon(home, monkeypatch)
        challenges = []

        def late(*args, **kwargs):
            challenges.append(True)
            (home / 'daemon.pid').unlink()
            return None, protocol.TICKET_TIMED_OUT

        monkeypatch.setattr(identity, 'credential_header_detail', late)
        monkeypatch.setattr(identity, 'urlopen', lambda *a, **kw: pytest.fail("unverified drain"))
        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "unproven"
        assert challenges == [True]

    @pytest.mark.parametrize("reason, attempts", [
        (protocol.TICKET_UNPROVEN, 1), (protocol.TICKET_MALFORMED, 1),
        (protocol.TICKET_NO_ROUTE, 1), (protocol.TICKET_UNREACHABLE, 2),
    ])
    def test_only_transport_failures_get_one_retry_and_no_unproved_post(self, home, monkeypatch, reason, attempts):
        _recoverable_daemon(home, monkeypatch)
        challenges = []

        def fail_challenge(*args, **kwargs):
            challenges.append(reason)
            return None, reason

        monkeypatch.setattr(identity, "credential_header_detail", fail_challenge)
        monkeypatch.setattr(identity, "urlopen", lambda *a, **kw: pytest.fail("unverified drain"))
        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "unproven"
        assert challenges == [reason] * attempts

    def test_accepts_a_success_status(self, monkeypatch):
        _pin_replace_transport(monkeypatch, 200)

        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "accepted"

    def test_reads_409_as_a_downgrade_refusal(self, monkeypatch):
        """409 is the daemon's own verdict on the candidate, not a delivery
        failure. Like an unproven identity, it prohibits termination."""
        _pin_replace_transport(
            monkeypatch,
            HTTPError("http://127.0.0.1:7424/admin/replace", 409, "conflict", None, None),
        )

        assert replacement.request_replacement(
            HOST, PORT, expected_pid=4321, target_version="0.0.1",
        ) == "refused"

    def test_reads_other_http_errors_as_unavailable(self, monkeypatch):
        _pin_replace_transport(
            monkeypatch,
            HTTPError("http://127.0.0.1:7424/admin/replace", 500, "boom", None, None),
        )

        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "unavailable"

    def test_carries_the_minted_ticket(self, monkeypatch):
        sent = _pin_replace_transport(monkeypatch, 200)

        replacement.request_replacement(HOST, PORT, expected_pid=4321)

        assert [request.get_header("Authorization") for request in sent] == ["Bearer v1.ticket"]

    def test_proves_identity_within_the_shared_proof_budget(self, monkeypatch):
        """A busy daemon gets the whole proof budget, not a lone frame read's second."""
        _pin_replace_transport(monkeypatch, 200)
        proofs = []
        monkeypatch.setattr(
            identity, "daemon_secret_for",
            lambda _host, _port, **kwargs: proofs.append(kwargs) or "secret",
        )

        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "accepted"
        assert proofs == [{"expected_pid": 4321, "timeout": 2 * trust.IDENTITY_PROOF_TIMEOUT_SEC}]

    def test_is_unproven_without_a_secret(self, monkeypatch):
        """No proved secret, no request: a squatter must never be asked to drain."""
        sent = _pin_replace_transport(monkeypatch, 200)
        monkeypatch.setattr(identity, "daemon_secret_for", lambda _host, _port, **_kwargs: None)

        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "unproven"
        assert sent == []

    def test_is_unproven_when_the_challenge_fails_and_only_the_caller_hears_why(self, monkeypatch, capsys):
        sent = _pin_replace_transport(monkeypatch, 200)
        monkeypatch.setattr(
            identity, "credential_header_detail",
            lambda _host, _port, _secret, *, timeout: (None, "unproven"),
        )
        reasons = []

        assert replacement.request_replacement(HOST, PORT, expected_pid=4321, explain=reasons.append) == "unproven"
        assert replacement.request_exit(HOST, PORT, expected_pid=4321) == "unproven"
        assert sent == []
        assert reasons == ["the daemon identity challenge failed (unproven)"]
        # A command tells its own row about this. A raw note beside it would tell the failure twice.
        assert capsys.readouterr().err == ""

    def test_a_successor_cannot_prove_the_captured_pid(self, home, monkeypatch):
        _recoverable_daemon(home, monkeypatch)
        monkeypatch.setattr(
            identity, "credential_header_detail",
            lambda *_a, **_k: pytest.fail("the successor must not be asked to drain"),
        )

        # The caller captured another PID before this daemon published its
        # pidfile. Even valid new credentials cannot authorize the old PID.
        assert replacement.request_replacement(HOST, PORT, expected_pid=9876) == "unproven"

    def test_reads_a_transport_failure_as_unavailable(self, monkeypatch):
        _pin_replace_transport(monkeypatch, URLError("connection refused"))

        assert replacement.request_replacement(HOST, PORT, expected_pid=4321) == "unavailable"

    def test_without_a_candidate_sends_a_plain_drain(self, monkeypatch):
        """Shutdowns and restorations replace the daemon with nothing, so they
        must not advertise a version the daemon would then compare against."""
        sent = _pin_replace_transport(monkeypatch, 200)

        replacement.request_replacement(HOST, PORT, expected_pid=4321)

        request = sent[0]
        assert request.full_url == "https://127.0.0.1:7424/admin/replace"
        assert request.get_method() == "POST"
        assert json.loads(request.data.decode("utf-8")) == {"schema": 1}

    def test_carries_the_supplied_candidate_version(self, monkeypatch):
        sent = _pin_replace_transport(monkeypatch, 200)

        replacement.request_replacement(HOST, PORT, expected_pid=4321, target_version="1.2.3")

        assert json.loads(sent[0].data.decode("utf-8")) == {"schema": 1, "target_version": "1.2.3"}

    def test_omits_an_empty_candidate_version(self, monkeypatch):
        """An unreadable distribution version resolves to a falsy value; sending
        it would be a claim the daemon cannot verify."""
        sent = _pin_replace_transport(monkeypatch, 200)

        replacement.request_replacement(HOST, PORT, expected_pid=4321, target_version="")

        assert json.loads(sent[0].data.decode("utf-8")) == {"schema": 1}

class StopDrainedDaemonTests:
    @pytest.mark.parametrize("outcome, answer", [
        (202, "accepted"), (409, "unavailable"), (URLError("connection reset"), "unanswered"),
    ])
    def test_an_exit_request_without_a_reply_reads_as_unanswered(self, monkeypatch, outcome, answer):
        _pin_replace_transport(monkeypatch, outcome)

        assert replacement.request_exit(HOST, PORT, expected_pid=4321) == answer

    # No reply may still mean the daemon received the request, so it gets the same grace.
    @pytest.mark.parametrize("answer", ["accepted", "unanswered"])
    def test_a_daemon_that_exits_on_request_is_never_signalled(self, monkeypatch, answer):
        monkeypatch.setattr(replacement, "request_exit", lambda host, port, **_kwargs: answer)
        monkeypatch.setattr(processes, "wait_for_process_exit", lambda pid, timeout_sec: True)
        monkeypatch.setattr(replacement, "terminate", lambda *_a: pytest.fail("a self-exiting daemon was signalled"))

        assert replacement.stop_drained_daemon(HOST, PORT, 4321, "start") is True

    @pytest.mark.parametrize("answer, lingers", [
        ("unavailable", False), ("unproven", False), ("accepted", True), ("unanswered", True),
    ])
    def test_a_daemon_that_did_not_exit_on_request_is_signalled(self, monkeypatch, answer, lingers):
        signalled = []
        monkeypatch.setattr(replacement, "request_exit", lambda host, port, **_kwargs: answer)
        monkeypatch.setattr(processes, "wait_for_process_exit", lambda pid, timeout_sec: not lingers)
        monkeypatch.setattr(replacement, "terminate", lambda pid, start: signalled.append((pid, start)) or True)

        assert replacement.stop_drained_daemon(HOST, PORT, 4321, "start") is True
        assert signalled == [(4321, "start")]
