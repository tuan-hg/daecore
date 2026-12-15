"""Recheck local publication and transport trust on an already open pipe."""
from __future__ import annotations

import os
import socket
import ssl
from contextlib import contextmanager

import pytest

from tests._helpers import daemon_tls
from tests.relay.contract._peer import serving
from tests.relay.contract._process import WAIT, result


@contextmanager
def _other_writer(path):
    if os.name == 'nt':
        import ntsecuritycon
        import win32security as security

        flag = security.DACL_SECURITY_INFORMATION
        original = security.GetFileSecurity(str(path), flag).GetSecurityDescriptorDacl()
        acl = security.GetFileSecurity(str(path), flag).GetSecurityDescriptorDacl()
        # A synthetic SID exercises a foreign grant without opening the fixture to everyone.
        sid = security.ConvertStringSidToSid('S-1-5-21-111-222-333-1005')
        acl.AddAccessAllowedAceEx(security.ACL_REVISION, 0, ntsecuritycon.FILE_GENERIC_WRITE, sid)
        security.SetNamedSecurityInfo(str(path), security.SE_FILE_OBJECT, flag, None, None, acl, None)
        try:
            yield
        finally:
            security.SetNamedSecurityInfo(str(path), security.SE_FILE_OBJECT, flag, None, None, original, None)
    else:
        mode = path.stat().st_mode
        path.chmod(mode | 0o020)
        try:
            yield
        finally:
            path.chmod(mode)


@pytest.mark.parametrize('target', ['directory', 'record'])
def test_new_write_grant_stops_delivery_until_repaired(relay, target):
    with serving(relay) as peer, relay.connect(url=peer.url) as host:
        assert peer.current.acquired.wait(WAIT)
        assert peer.current.readiness_checked.wait(WAIT)
        assert host.call('tools/list', 1) == result(1, {'echo': 1})
        path = relay.home if target == 'directory' else relay.home / 'daemon.pid'
        with _other_writer(path):
            before = list(peer.requests)
            assert host.call('tools/call', 2, name='remember')['error']['code'] == -32000
            assert peer.requests == before
        assert host.call('tools/call', 3, name='recall') == result(3, {'echo': 3})
        assert [f['id'] for f in peer.matching('tools/call')] == [3]


def test_matching_pin_cannot_downgrade_to_tls12(relay, monkeypatch):
    # Set the versions before the listener wraps accepted sockets. Changing
    # just the certificate context inside a handler retains the original limits.
    certificate, context = daemon_tls.tls_context()
    context.minimum_version = context.maximum_version = ssl.TLSVersion.TLSv1_2
    monkeypatch.setattr(daemon_tls, 'tls_context', lambda: (certificate, context))
    with serving(relay) as peer:
        client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        # Only the control client must connect with the version the relay refuses.
        client.minimum_version = ssl.TLSVersion.TLSv1_2
        client.maximum_version = ssl.TLSVersion.TLSv1_2
        client.check_hostname = False
        client.load_verify_locations(cadata=certificate)
        with socket.create_connection(('127.0.0.1', peer.port), WAIT) as raw, client.wrap_socket(raw) as control:
            assert control.version() == 'TLSv1.2'
        with relay.connect(url=peer.url) as host:
            assert host.call('tools/call', 1, name='remember')['error']['code'] == -32000
            assert peer.requests == []
            context.maximum_version = ssl.TLSVersion.MAXIMUM_SUPPORTED
            context.minimum_version = ssl.TLSVersion.TLSv1_3
            assert host.call('tools/list', 2) == result(2, {'echo': 2})
        assert not peer.matching('tools/call')
