"""Daemon identity: which listener this installation trusts.

Every test crosses the owner's interface (``daecore.daemon.trust``) with a real
pidfile on disk under an isolated home. The transport is the native-free relay's
public helpers, stubbed on the relay module; the runtime identity is the
identity module's public functions; process liveness is the relay's own public
predicate.
"""
from __future__ import annotations

import json
import os
import socket
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from daecore.daemon import trust
from daecore.daemon.pidfile import running_record, write_pidfile
from daecore.relay_support import identity, processes, protocol
from tests._helpers.daemon_tls import fixture_certificate
from tests._helpers.runtime_targets import make_runtime_target

HOST, PORT = "127.0.0.1", 7424


def _expected_python() -> str:
    python = Path(sys.executable)
    if os.name == "nt" and python.name.lower() == "python.exe":
        python = python.with_name("pythonw.exe")
    return str(python)


def _publish_pidfile(home: Path, **overrides) -> Path:
    """Write the schema-2 record a running daemon would publish for ``home``."""
    from daecore.config import authority_config_path

    fields = {
        "pid": 123,
        "host": HOST,
        "port": PORT,
        "started_at": 1.0,
        "version": "0.1.0",
        "runtime_fingerprint": "current",
        "python_executable": _expected_python(),
        "config": str(authority_config_path()),
        "attach_token": "test-attachment",
        "tls_certificate": fixture_certificate(),
    }
    fields.update(overrides)
    home.mkdir(parents=True, exist_ok=True)
    write_pidfile(home / "daemon.pid", running_record(**fields))
    return home / "daemon.pid"


def _health(**overrides) -> dict:
    payload = {
        "pid": 123,
        "version": "0.1.0",
        "runtime_fingerprint": "current",
        "drain": {"state": "active"},
    }
    payload.update(overrides)
    return payload


def _managed_target(home: Path, label: str = "daecore-0.2.0") -> tuple[Path, Path]:
    """An intact runtime target that ``runtime/current`` selects, with its interpreter."""
    target = make_runtime_target(home, label)
    (home / "runtime" / "current").write_text(str(target), encoding="utf-8")
    return target, target / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


@pytest.fixture
def home(monkeypatch, tmp_path) -> Path:
    home = tmp_path / "home"
    monkeypatch.setenv("DAECORE_HOME", str(home))
    monkeypatch.delenv("DAECORE_DAEMON_URL", raising=False)
    monkeypatch.setattr(identity, "tcp_alive", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: True)
    monkeypatch.setattr("daecore.daemon.identity.runtime_fingerprint", lambda: "current")
    return home


def _trusted(monkeypatch, health, **kwargs) -> bool:
    monkeypatch.setattr(identity, "read_daemon_health", lambda *_args, **_kwargs: health)
    return trust.daemon_trusted(HOST, PORT, explicit_url=False, **kwargs)


class OwnershipTests:
    def test_trusts_the_daemon_the_pidfile_and_health_prove(self, home, monkeypatch):
        _publish_pidfile(home)

        assert _trusted(monkeypatch, _health())

    def test_health_pid_must_name_the_pidfile_process(self, home, monkeypatch):
        _publish_pidfile(home)

        assert not _trusted(monkeypatch, _health(pid=456))
        assert not _trusted(monkeypatch, {})
        assert not _trusted(monkeypatch, None)

    @pytest.mark.parametrize("pid", [None, True, 0, -1, "4321"])
    def test_health_requires_one_positive_integer_process_id(self, home, monkeypatch, pid):
        _publish_pidfile(home)

        assert not _trusted(monkeypatch, _health(pid=pid))

    def test_rejects_a_daemon_from_another_python_environment(self, home, monkeypatch):
        wrong = home / "other-env" / ("python.exe" if os.name == "nt" else "python")
        _publish_pidfile(home, python_executable=str(wrong))

        assert not _trusted(monkeypatch, _health())

    def test_adopts_across_workspaces_in_global_mode(self, home, monkeypatch):
        # A registered installation still adopts the singleton whose pidfile
        # stamps the stable authority-path identity. Registry creation must not
        # silently switch the owner's side of that contract.
        home.mkdir(parents=True)
        (home / "workspaces.toml").write_text("registry_version = 3\n", encoding="utf-8")
        _publish_pidfile(home)

        assert _trusted(monkeypatch, _health())

    def test_rejects_the_old_daemon_after_the_runtime_pointer_flips(self, home, monkeypatch):
        _managed_target(home)
        monkeypatch.setattr(
            "daecore.daemon.identity.runtime_fingerprint_for_install", lambda _root: None,
        )
        _publish_pidfile(home, python_executable=sys.executable)

        assert not _trusted(monkeypatch, _health())

    def test_explicit_endpoint_is_trusted_on_tcp_alone(self, home, monkeypatch):
        monkeypatch.setattr(
            identity, "read_daemon_health",
            lambda *_a, **_k: pytest.fail("an explicit endpoint needs no health proof"),
        )

        assert trust.daemon_trusted("remote.example", 443, explicit_url=True)

    def test_a_closed_port_is_never_trusted(self, home, monkeypatch):
        _publish_pidfile(home)
        monkeypatch.setattr(identity, "tcp_alive", lambda *_args, **_kwargs: False)

        assert not _trusted(monkeypatch, _health())


class RuntimeIdentityTests:
    def test_rejects_a_stale_pidfile_fingerprint(self, home, monkeypatch):
        _publish_pidfile(home, runtime_fingerprint="stale")

        assert not _trusted(monkeypatch, _health())

    @pytest.mark.parametrize("fingerprint", ["stale", None])
    def test_rejects_health_that_does_not_carry_the_current_fingerprint(
        self, home, monkeypatch, fingerprint,
    ):
        _publish_pidfile(home)
        health = _health()
        if fingerprint is None:
            health.pop("runtime_fingerprint")
        else:
            health["runtime_fingerprint"] = fingerprint

        assert not _trusted(monkeypatch, health)

    def test_expected_fingerprint_follows_the_runtime_pointer(self, home, monkeypatch):
        """Trust the runtime the next spawn serves, not the importing checkout."""
        target, interp = _managed_target(home)
        monkeypatch.setattr(
            "daecore.daemon.identity.runtime_fingerprint", lambda: "checkout-fingerprint",
        )
        monkeypatch.setattr(
            "daecore.daemon.identity.runtime_fingerprint_for_install",
            lambda root: "managed-fingerprint" if Path(root) == target else None,
        )
        _publish_pidfile(home, python_executable=str(interp), runtime_fingerprint="managed-fingerprint")

        assert _trusted(monkeypatch, _health(runtime_fingerprint="managed-fingerprint"))
        assert not _trusted(monkeypatch, _health(runtime_fingerprint="checkout-fingerprint"))


class AdoptionTests:
    """Reconnect adoption accepts a different install of the same wire protocol."""

    @pytest.fixture(autouse=True)
    def _protocol_seven(self, monkeypatch):
        monkeypatch.setattr(protocol, "RELAY_PROTOCOL_VERSION", 7)

    def test_adopts_a_compatible_protocol_across_fingerprints(self, home, monkeypatch):
        # A post-update daemon has a DIFFERENT install fingerprint but the SAME
        # wire protocol. Adoption accepts it; the default path still rejects
        # it so a fresh relay keeps evicting a stale cross-version daemon.
        monkeypatch.setattr("daecore.daemon.identity.runtime_fingerprint", lambda: "relay-old")
        _publish_pidfile(home, runtime_fingerprint="daemon-new")
        health = _health(runtime_fingerprint="daemon-new", protocol_version=7)

        assert _trusted(monkeypatch, health, adopt_compatible=True)
        assert not _trusted(monkeypatch, health)

    @pytest.mark.parametrize("version", [8, True])
    def test_rejects_an_incompatible_or_malformed_protocol(self, home, monkeypatch, version):
        monkeypatch.setattr("daecore.daemon.identity.runtime_fingerprint", lambda: "relay-old")
        _publish_pidfile(home, runtime_fingerprint="daemon-new")
        health = _health(runtime_fingerprint="daemon-new", protocol_version=version)

        assert not _trusted(monkeypatch, health, adopt_compatible=True)

    def test_refuses_a_daemon_that_omits_its_protocol(self, home, monkeypatch):
        # Every Daecore daemon reports its protocol; one that omits it is not
        # adopted, even with the exact fingerprint.
        _publish_pidfile(home)

        assert not _trusted(monkeypatch, _health(), adopt_compatible=True)


class OwnedProcessTests:
    def test_owned_pid_binds_the_pidfile_to_the_health_observation(self, home, monkeypatch):
        _publish_pidfile(home)

        assert trust.owned_daemon_pid(HOST, PORT, health=_health()) == 123
        assert trust.owned_daemon_pid(HOST, PORT, health=_health(pid=456)) is None
        assert trust.owned_daemon_pid(HOST, PORT, health={}) is None
        assert trust.owned_daemon_pid(HOST, 9999) is None

    def test_owned_pid_requires_a_live_process(self, home, monkeypatch):
        _publish_pidfile(home)
        monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: False)

        assert trust.owned_daemon_pid(HOST, PORT) is None

    def test_pidfile_record_tolerates_a_missing_or_corrupt_file(self, home):
        assert trust.pidfile_record() is None
        home.mkdir(parents=True)
        (home / "daemon.pid").write_text("{not-json", encoding="utf-8")
        assert trust.pidfile_record() is None


class EndpointTests:
    """Without a pidfile, CLI starts use the port setup writes into every host."""

    @pytest.fixture
    def listener(self, monkeypatch):
        """Exercise startup through both bind boundaries without serving or workers."""
        from daecore.server import transport

        ports = SimpleNamespace(probed=[], served=[], lease=Mock())
        monkeypatch.setattr(
            "daecore.daemon.uninstall_transaction.recover_uninstall_transaction",
            lambda: SimpleNamespace(spawn_allowed=True),
        )
        monkeypatch.setattr(
            "daecore.daemon.uninstall_transaction.completed_uninstall_allows_install_start",
            lambda *_a, **_k: False,
        )
        monkeypatch.setattr(
            "daecore.daemon.automatic_recovery.attempt_automatic_maintenance_recovery",
            lambda **_k: SimpleNamespace(state=None),
        )
        for name in ("maintenance_artifact_spawn_refusal", "user_disabled_spawn_refusal",
                     "outdated_runtime_spawn_divergence"):
            monkeypatch.setattr(f"daecore.daemon.spawn_guard.{name}", lambda: None)
        monkeypatch.setattr(
            "daecore.lifecycle_gate.acquire_lifecycle_lease",
            lambda *_a, **_k: SimpleNamespace(lease=ports.lease),
        )
        for name in ("config_transaction.recover_config_transaction", "reattach.recover_reattach"):
            monkeypatch.setattr(
                f"daecore.workspace.{name}", lambda: SimpleNamespace(status="none", detail=""),
            )
        monkeypatch.setattr("daecore.daemon_lock.acquire_exclusive", lambda _path: nullcontext())
        monkeypatch.setattr("daecore.storage.database.ensure_active_store_fs", lambda *_a, **_k: None)
        monkeypatch.setattr(
            "daecore.security.key_material.bootstrap_master",
            lambda **_k: SimpleNamespace(key=b"k" * 32),
        )
        monkeypatch.setattr("daecore.daemon_process.start.validate_master", lambda *_a: None)
        monkeypatch.setattr("daecore.config.write_runtime_config_stamp", lambda _doc: True)
        monkeypatch.setattr("daecore.security.posture.publication_readers", lambda **_k: ())
        monkeypatch.setattr("daecore.setup.assurance_provider.managed_host_sandboxes", lambda: ())
        # Workers stay unstarted, but a bounded stderr note's writer must run:
        # it alone releases the note lock that every later note in this process needs.
        start = threading.Thread.start
        monkeypatch.setattr(threading.Thread, "start", lambda thread: (
            start(thread) if thread.name == "daecore-stderr-note" else None))
        probe = Mock()
        probe.bind.side_effect = lambda address: ports.probed.append(address[1])
        monkeypatch.setattr(socket, "socket", lambda *_a: probe)
        monkeypatch.setattr(transport, "run_http", lambda **kwargs: ports.served.append(kwargs["port"]))
        return ports

    def test_the_settings_port_answers_when_no_pidfile_or_override_does(self, home, monkeypatch):
        from tests._authority_fixtures import write_authority

        monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
        home.mkdir(parents=True)
        write_authority(home, top_level="[setup.daemon]\nport = 7431")

        assert trust.resolve_endpoint()[2] == 7431
        # The relay keeps its own ladder: hosts carry the port in their environment.
        assert identity.resolve_daemon_url(home)[2] == protocol.DEFAULT_DAEMON_PORT
        monkeypatch.setenv("DAECORE_DAEMON_PORT", "7432")
        assert trust.resolve_endpoint()[2] == 7432
        _publish_pidfile(home)
        assert trust.resolve_endpoint()[2] == PORT

    @pytest.mark.parametrize("unreadable", ["missing", "not_a_file"])
    def test_unresolvable_settings_leave_probes_on_the_default_port(self, home, monkeypatch, unreadable):
        # An established home whose settings cannot be read fails closed for
        # the daemon itself; finding where a daemon would listen must not.
        monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
        home.mkdir(parents=True)
        (home / "index.db").write_bytes(b"")
        if unreadable == "not_a_file":
            (home / "daecore.toml").mkdir()

        assert trust.resolve_endpoint()[2] == protocol.DEFAULT_DAEMON_PORT
        _publish_pidfile(home)
        assert trust.resolve_endpoint()[2] == PORT

    def test_serve_without_a_port_binds_the_configured_one(self, home, monkeypatch, listener):
        from daecore.cli.commands.serve import cmd_serve
        from tests._authority_fixtures import write_authority

        monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
        home.mkdir(parents=True)
        write_authority(home, top_level="[setup.daemon]\nport = 7431")
        def serve(port):
            cmd_serve(SimpleNamespace(host="127.0.0.1", port=port, pidfile=None, allow_remote=False))

        serve(None)
        monkeypatch.setattr(
            trust, "settings_daemon_port",
            lambda: pytest.fail("an explicit port must not look up the settings port"),
        )
        serve(7433)
        monkeypatch.setenv("DAECORE_DAEMON_PORT", "7432")
        serve(None)

        assert listener.probed == listener.served == [7431, 7433, 7432]

    @pytest.mark.parametrize("restored_by", ["configuration", "reattachment"])
    def test_serve_resolves_its_port_after_metadata_recovery(
        self, home, monkeypatch, listener, restored_by,
    ):
        from daecore.cli.commands.serve import cmd_serve
        from daecore.config import AuthorityMissingError
        from tests._authority_fixtures import write_authority

        monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
        (home / "memory").mkdir(parents=True)
        with pytest.raises(AuthorityMissingError):
            trust.settings_daemon_port()
        events = []

        def recover(name):
            def run():
                events.append(name)
                if name == restored_by:
                    write_authority(home, top_level="[setup.daemon]\nport = 7431")
                return SimpleNamespace(status="completed", detail="")
            return run

        monkeypatch.setattr(
            "daecore.workspace.config_transaction.recover_config_transaction", recover("configuration"),
        )
        monkeypatch.setattr("daecore.workspace.reattach.recover_reattach", recover("reattachment"))
        settings_port = trust.settings_daemon_port

        def resolved_port():
            assert events == ["configuration", "reattachment"]
            listener.lease.release.assert_not_called()
            events.append("port")
            return settings_port()

        def singleton_record(_path):
            assert events == ["configuration", "reattachment", "port"]
            return None

        monkeypatch.setattr(trust, "settings_daemon_port", resolved_port)
        monkeypatch.setattr("daecore.daemon.pidfile.read_pidfile", singleton_record)

        assert cmd_serve(SimpleNamespace()) is None
        assert listener.probed == listener.served == [7431]
        listener.lease.release.assert_called_once_with()

    @pytest.mark.parametrize("file_state", ["missing", "invalid"])
    def test_serve_refuses_an_unresolved_port_before_singleton_or_bind(
        self, home, monkeypatch, listener, capsys, file_state,
    ):
        from daecore import exit_codes
        from daecore.cli.commands.serve import cmd_serve

        monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
        (home / "memory").mkdir(parents=True)
        if file_state == "invalid":
            (home / "daecore.toml").write_bytes(b"schema_version = 2\n[setup.daemon]\nport = 'invalid'\n")
        monkeypatch.setattr(
            "daecore.daemon.pidfile.read_pidfile",
            lambda _path: pytest.fail("an unresolved port must stop before singleton inspection"),
        )

        assert cmd_serve(SimpleNamespace()) == exit_codes.FAILED
        assert listener.probed == listener.served == []
        listener.lease.release.assert_called_once_with()
        rendered = capsys.readouterr().err
        assert "could not load the configuration authority" in rendered
        assert "falling back" not in rendered

    def test_serve_refuses_an_invalid_boolean_before_listening(self, home, monkeypatch, listener, capsys):
        # The scheduler reads its pruning stop only after the listener is published,
        # where a refusal would leave a running daemon without housekeeping.
        from daecore import exit_codes
        from daecore.cli.commands.serve import cmd_serve
        from tests._authority_fixtures import write_authority

        monkeypatch.delenv("DAECORE_DAEMON_PORT", raising=False)
        monkeypatch.setenv("DAECORE_ARTIFACT_PRUNE_DISABLED", "yes")
        home.mkdir(parents=True)
        write_authority(home, top_level="[setup.daemon]\nport = 7431")

        assert cmd_serve(SimpleNamespace()) == exit_codes.FAILED
        assert listener.served == []
        rendered = capsys.readouterr().err
        assert "invalid environment variable" in rendered
        assert "DAECORE_ARTIFACT_PRUNE_DISABLED must be 1, 0, true or false" in rendered

    @pytest.mark.parametrize('test_launch', [False, True])
    def test_serve_only_validates_the_weak_boolean_in_a_test_launch(
        self, home, monkeypatch, listener, capsys, test_launch,
    ):
        from daecore.cli.commands.serve import cmd_serve
        from tests._authority_fixtures import write_authority

        monkeypatch.delenv('DAECORE_DAEMON_PORT', raising=False)
        monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', 'invalid')
        if not test_launch:
            monkeypatch.delenv('DAECORE_TEST_LAUNCH', raising=False)
        home.mkdir(parents=True)
        write_authority(home, top_level='[setup.daemon]\nport = 7431')

        result = cmd_serve(SimpleNamespace())
        if test_launch:
            assert result == 1
            assert listener.served == []
            assert 'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK must be' in capsys.readouterr().err
        else:
            assert result is None
            assert listener.served == [7431]
            assert 'invalid environment variable' not in capsys.readouterr().err


class ProofHealthTests:
    """Destructive control waits out a busy daemon before deciding it is unproven."""

    @pytest.fixture(autouse=True)
    def _instant_pauses(self, monkeypatch):
        monkeypatch.setattr(identity, "time", SimpleNamespace(monotonic=time.monotonic, sleep=lambda _s: None))

    def test_a_late_answer_is_waited_for_within_the_proof_budget(self, monkeypatch):
        answers = iter([None, None, {"service": "daecore", "pid": 4321}])
        budgets = []

        def busy_health(_host, _port, *, timeout, secret=None):
            budgets.append(timeout)
            return next(answers)

        monkeypatch.setattr(trust, "daemon_health", busy_health)
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: True)

        assert trust.proof_health(HOST, PORT) == {"service": "daecore", "pid": 4321}
        assert len(budgets) == 3
        assert budgets[0] == pytest.approx(trust.IDENTITY_PROOF_TIMEOUT_SEC, abs=0.5)

    def test_a_closed_port_ends_the_wait_at_once(self, monkeypatch):
        reads = []
        monkeypatch.setattr(trust, "daemon_health", lambda *_a, **_k: reads.append(1))
        monkeypatch.setattr(identity, "tcp_alive", lambda *_a, **_k: False)

        assert trust.proof_health(HOST, PORT) is None
        assert reads == [1]

    def test_a_slow_liveness_probe_stays_within_the_proof_budget(self, monkeypatch):
        now = [0.0]

        def spend(seconds):
            now[0] += seconds

        def refused_health(_host, _port, *, timeout, secret=None):
            spend(0.1)
            return None

        def slow_accept(_host, _port, timeout=2.0):
            # The listener accepts a connection only after two seconds.
            spend(min(timeout, 2.0))
            return timeout >= 2.0

        monkeypatch.setattr(identity, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=spend))
        monkeypatch.setattr(trust, "daemon_health", refused_health)
        monkeypatch.setattr(identity, "tcp_alive", slow_accept)

        assert trust.proof_health(HOST, PORT) is None
        # A last read may still use its 0.1-second minimum.
        assert now[0] <= trust.IDENTITY_PROOF_TIMEOUT_SEC + 0.1


class EndpointTakenTests:
    """A closed port can use up the whole wait, so the wait follows what is expected there."""

    @pytest.fixture
    def waits(self, home, monkeypatch):
        waits = []

        def closed(_host, _port, timeout=2.0):
            waits.append(timeout)
            return False

        monkeypatch.setattr(identity, "tcp_alive", closed)
        return waits

    def test_a_live_published_daemon_keeps_the_usual_wait(self, home, waits):
        _publish_pidfile(home)

        assert trust.endpoint_taken(HOST, PORT) is False
        assert waits == [2.0]

    def test_a_newer_runtime_daemon_keeps_the_usual_wait(self, home, waits):
        _publish_pidfile(home)
        record = json.loads((home / "daemon.pid").read_text(encoding="utf-8"))
        (home / "daemon.pid").write_text(json.dumps({**record, "schema": record["schema"] + 1}), encoding="utf-8")

        assert trust.endpoint_taken(HOST, PORT) is False
        assert waits == [2.0]

    def test_nothing_published_takes_the_short_wait(self, waits):
        assert trust.endpoint_taken(HOST, PORT) is False
        assert waits == [identity.UNPUBLISHED_PROBE_SEC]

    def test_a_process_that_is_gone_takes_the_short_wait(self, home, monkeypatch, waits):
        _publish_pidfile(home)
        monkeypatch.setattr(processes, "pid_is_alive", lambda _pid: False)

        assert trust.endpoint_taken(HOST, PORT) is False
        assert waits == [identity.UNPUBLISHED_PROBE_SEC]

    def test_a_daemon_published_elsewhere_takes_the_short_wait(self, home, waits):
        _publish_pidfile(home, port=PORT + 1)

        assert trust.endpoint_taken(HOST, PORT) is False
        assert waits == [identity.UNPUBLISHED_PROBE_SEC]

    def test_a_real_unpublished_listener_answers_inside_the_short_wait(self, monkeypatch, tmp_path):
        monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
        with socket.socket() as listener:
            listener.bind((HOST, 0))
            listener.listen(1)
            assert trust.endpoint_taken(HOST, listener.getsockname()[1]) is True
