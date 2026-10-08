"""Versioned pidfile schema — one writer, one parser, classified trust."""
from __future__ import annotations

import json
import threading

import pytest

from daecore.daemon import pidfile as pidfile_module
from daecore.daemon.pidfile import (
    PIDFILE_SCHEMA,
    STATE_DRAINING,
    STATE_RUNNING,
    STATE_SHUTDOWN_INCOMPLETE,
    mint_attach_token,
    parse_pidfile_document,
    read_pidfile,
    remove_pidfile,
    running_record,
    transition_state,
    write_pidfile,
)


def _record(**overrides) -> dict:
    base = dict(
        pid=4321,
        host='127.0.0.1',
        port=7424,
        started_at=1_700_000_000.0,
        tool_timeout_sec=30.0,
        version='0.2.0',
        runtime_fingerprint='fp-1',
        python_executable='C:/py/python.exe',
        config='C:/home/daecore.toml',
        attach_token='tok-abc',
        process_start_token='133000000000000000',
    )
    base.update(overrides)
    return running_record(**base)


class WriterTests:
    def test_running_record_carries_schema_state_and_token(self):
        record = _record()
        assert record['schema'] == PIDFILE_SCHEMA
        assert record['state'] == STATE_RUNNING
        assert record['attach_token'] == 'tok-abc'
        assert 'process_executable' not in record
        with_proc = _record(process_executable='C:/other/python.exe')
        assert with_proc['process_executable'] == 'C:/other/python.exe'

    def test_write_and_read_round_trip(self, tmp_path):
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record())
        parsed = read_pidfile(path)
        assert parsed is not None
        assert parsed.kind == 'current'
        assert parsed.trusted_schema is True
        assert parsed.schema == PIDFILE_SCHEMA
        assert parsed.state == STATE_RUNNING
        assert parsed.pid == 4321
        assert parsed.fields['host'] == '127.0.0.1'
        assert parsed.fields['attach_token'] == 'tok-abc'
        assert parsed.fields['process_start_token'] == '133000000000000000'
        # Atomic publication leaves no temp sibling behind, and the staging
        # name keeps the full suffix so it can never collide with the
        # heartbeat's `daemon.last_seen` staging under the same home.
        assert not (tmp_path / 'daemon.pid.tmp').exists()
        assert not (tmp_path / 'daemon.tmp').exists()

    def test_mint_attach_token_is_random_and_long(self):
        first, second = mint_attach_token(), mint_attach_token()
        assert first != second
        assert len(first) >= 32

    def test_failed_atomic_publication_preserves_the_predecessor(
        self, tmp_path, monkeypatch,
    ):
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record(pid=1111))
        before = path.read_bytes()
        monkeypatch.setattr(pidfile_module, 'atomic_write_bytes', lambda *_a: False)

        with pytest.raises(OSError, match='cannot atomically publish'):
            write_pidfile(path, _record(pid=2222))

        assert path.read_bytes() == before

    def test_concurrent_publishers_never_expose_partial_json(self, tmp_path):
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record(pid=1000))
        failures: list[BaseException | str] = []
        start = threading.Event()

        def _writer(offset: int) -> None:
            try:
                start.wait(timeout=5)
                for index in range(20):
                    write_pidfile(path, _record(pid=offset + index))
            except BaseException as exc:  # noqa: BLE001 untriaged  # pragma: no cover - asserted below
                failures.append(exc)

        threads = [
            threading.Thread(target=_writer, args=(base,))
            for base in (2000, 3000, 4000)
        ]
        for thread in threads:
            thread.start()
        start.set()
        while any(thread.is_alive() for thread in threads):
            try:
                raw = path.read_text(encoding='utf-8')
            except OSError:
                # A Windows observer can briefly deny a read while replace
                # completes.  The contract is that any bytes that are read
                # form one complete predecessor or successor document.
                continue
            parsed = parse_pidfile_document(raw)
            if parsed is None or parsed.kind != 'current':
                failures.append('reader observed a partial document')
                break
        for thread in threads:
            thread.join(timeout=10)

        assert failures == []
        assert not list(tmp_path.glob('.daemon.pid.*.tmp'))

    def test_remove_deletes_only_the_expected_generation(self, tmp_path):
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record(pid=1111))

        assert remove_pidfile(path, expected_pid=2222) is False
        assert read_pidfile(path).pid == 1111
        assert remove_pidfile(path, expected_pid=1111) is True
        assert not path.exists()

    def test_remove_refuses_an_unreadable_record(self, tmp_path):
        path = tmp_path / 'daemon.pid'
        path.write_text('{broken', encoding='utf-8')

        assert remove_pidfile(path, expected_pid=1111) is False
        assert path.read_text(encoding='utf-8') == '{broken'

class TransitionTests:
    def test_transition_preserves_every_identity_field(self, tmp_path):
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record())
        transition_state(path, STATE_DRAINING, pid=4321)
        parsed = read_pidfile(path)
        assert parsed.state == STATE_DRAINING
        assert parsed.fields['host'] == '127.0.0.1'
        assert parsed.fields['port'] == 7424
        assert parsed.fields['attach_token'] == 'tok-abc'
        transition_state(path, STATE_RUNNING, pid=4321)
        restored = read_pidfile(path)
        assert restored.state == STATE_RUNNING
        assert restored.fields['process_start_token'] == '133000000000000000'

    def test_transition_retries_a_transient_read_before_rewriting(
        self, tmp_path, monkeypatch,
    ):
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record())
        real_read = pidfile_module.read_pidfile
        attempts = iter([None, None])

        def _flaky_read(candidate):
            try:
                return next(attempts)
            except StopIteration:
                return real_read(candidate)

        monkeypatch.setattr(pidfile_module, 'read_pidfile', _flaky_read)
        transition_state(path, STATE_DRAINING, pid=4321)

        parsed = real_read(path)
        assert parsed.state == STATE_DRAINING
        assert parsed.fields['attach_token'] == 'tok-abc'
        assert parsed.fields['host'] == '127.0.0.1'

    def test_transition_never_replaces_an_existing_unreadable_record(
        self, tmp_path, monkeypatch,
    ):
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record())
        before = path.read_bytes()
        monkeypatch.setattr(pidfile_module, 'read_pidfile', lambda _path: None)

        with pytest.raises(OSError, match='absent or unreadable'):
            transition_state(path, STATE_DRAINING, pid=4321)

        assert path.read_bytes() == before

    def test_transition_with_foreign_pid_never_overwrites_the_successor(self, tmp_path):
        # A retiring daemon must not replace a successor's complete record
        # with its own pid or a tokenless diagnostic shape.
        path = tmp_path / 'daemon.pid'
        write_pidfile(path, _record(pid=1111))
        before = path.read_bytes()

        with pytest.raises(OSError, match='another process'):
            transition_state(path, STATE_SHUTDOWN_INCOMPLETE, pid=2222)

        assert path.read_bytes() == before

    def test_transition_on_missing_file_refuses_to_invent_an_identity(self, tmp_path):
        path = tmp_path / 'daemon.pid'
        with pytest.raises(OSError, match='absent or unreadable'):
            transition_state(path, STATE_DRAINING, pid=99)
        assert not path.exists()

    @pytest.mark.parametrize('document', ['99', '{"pid": 99}', '{"schema": 3, "pid": 99}'])
    def test_transition_refuses_noncurrent_contracts(self, tmp_path, document):
        path = tmp_path / 'daemon.pid'
        path.write_text(document, encoding='utf-8')
        before = path.read_bytes()

        with pytest.raises(OSError, match='cannot transition'):
            transition_state(path, STATE_DRAINING, pid=99)

        assert path.read_bytes() == before

    def test_transition_rejects_unknown_state(self, tmp_path):
        with pytest.raises(ValueError):
            transition_state(tmp_path / 'daemon.pid', 'sleeping', pid=1)


class ClassificationTests:
    def test_newer_schema_is_unsupported_but_surfaced(self):
        raw = json.dumps({'schema': PIDFILE_SCHEMA + 1, 'pid': 7})
        parsed = parse_pidfile_document(raw)
        assert parsed.kind == 'unsupported'
        assert parsed.trusted_schema is False
        assert parsed.pid == 7

    def test_current_running_identity_requires_endpoint_and_attach_token(self):
        complete = parse_pidfile_document(json.dumps(_record()))
        missing_token = parse_pidfile_document(json.dumps({
            **_record(),
            'attach_token': '',
        }))
        missing_host = parse_pidfile_document(json.dumps({
            **_record(),
            'host': '',
        }))

        assert complete.complete_current_identity is True
        assert missing_token.complete_current_identity is False
        assert missing_host.complete_current_identity is False

    @pytest.mark.parametrize('raw', [
        '', '   ', 'not json {', '[1, 2]', '"just a string"', 'null',
        json.dumps({'schema': 'two', 'pid': 7}),
        json.dumps({'schema': 1, 'pid': 7}),
        # Pre-schema shapes: no supported daemon writes a bare integer PID
        # or a dict without ``schema``, so a reader adopts neither.
        '  4242 \n', '0', '-1',
        json.dumps({'pid': 7, 'host': 'h', 'port': 1, 'state': 'draining'}),
    ])
    def test_malformed_and_unwritten_shapes_refuse(self, raw):
        assert parse_pidfile_document(raw) is None

    @pytest.mark.parametrize('pid', ['x', True, False, 0, -1])
    def test_current_schema_normalizes_an_untrusted_pid_to_none(self, pid):
        raw = json.dumps({'schema': PIDFILE_SCHEMA, 'pid': pid})
        parsed = parse_pidfile_document(raw)
        assert parsed is not None
        assert parsed.pid is None
        assert parsed.fields['pid'] is None

    def test_read_missing_file_is_none(self, tmp_path):
        assert read_pidfile(tmp_path / 'absent.pid') is None

    def test_read_invalid_utf8_is_malformed_not_an_exception(self, tmp_path):
        path = tmp_path / 'daemon.pid'
        path.write_bytes(b'\xff\xfe\x00')

        assert read_pidfile(path) is None


class CrossReaderTrustTests:
    """The named readers keep working against the one written schema."""

    def test_runtime_state_reader_sees_state_and_pid(self, tmp_path, monkeypatch):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon import runtime

        write_pidfile(tmp_path / 'daemon.pid', _record())
        assert runtime._read_pid_state() == (STATE_RUNNING, 4321)
        transition_state(tmp_path / 'daemon.pid', STATE_DRAINING, pid=4321)
        assert runtime._read_pid_state() == (STATE_DRAINING, 4321)

    def test_launcher_reader_resolves_endpoint_from_current_record(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        monkeypatch.delenv('DAECORE_DAEMON_URL', raising=False)
        from daecore.daemon import process_control as control

        write_pidfile(tmp_path / 'daemon.pid', _record())
        assert control.pidfile_record().kind == 'current'
        url, host, port, explicit = control.resolve_endpoint()
        assert (host, port, explicit) == ('127.0.0.1', 7424, False)

    def test_launcher_reads_a_pre_schema_document_as_no_record(
        self, tmp_path, monkeypatch,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon import process_control as control
        from daecore.relay_support import identity

        (tmp_path / 'daemon.pid').write_text(
            json.dumps({
                key: value for key, value in _record().items()
                if key != 'schema'
            }),
            encoding='utf-8',
        )
        monkeypatch.setattr(control, 'process_alive', lambda _pid: True)
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: True)
        monkeypatch.setattr(
            identity, 'read_daemon_health',
            lambda *_a, **_k: {'pid': 4321, 'version': 'test', 'drain': {}},
        )

        assert control.pidfile_record() is None
        assert not control.daemon_trusted('127.0.0.1', 7424, explicit_url=False)
        assert control.owned_daemon_pid(
            '127.0.0.1', 7424, health={'pid': 4321},
        ) is None

    @pytest.mark.parametrize('document', [
        lambda: {**_record(), 'schema': PIDFILE_SCHEMA + 1},
    ])
    def test_launcher_replaces_but_never_adopts_noncurrent_records(
        self, tmp_path, monkeypatch, document,
    ):
        monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
        from daecore.daemon import process_control as control
        from daecore.relay_support import identity

        (tmp_path / 'daemon.pid').write_text(
            json.dumps(document()), encoding='utf-8',
        )
        monkeypatch.setattr(control, 'process_alive', lambda _pid: True)
        monkeypatch.setattr(identity, 'tcp_alive', lambda *_a, **_k: True)
        monkeypatch.setattr(
            identity, 'read_daemon_health',
            lambda *_a, **_k: {'pid': 4321, 'version': 'test', 'drain': {}},
        )

        assert not control.daemon_trusted('127.0.0.1', 7424, explicit_url=False)
        assert control.owned_daemon_pid(
            '127.0.0.1', 7424, health={'pid': 4321},
        ) == 4321
