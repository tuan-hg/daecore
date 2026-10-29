"""Independent pinned transport for verifier probes; imports no candidate code."""
from __future__ import annotations

import json
import ssl
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, HTTPSHandler, ProxyHandler, build_opener

# The candidate's pidfile format, ``daecore.relay_support.protocol.PIDFILE_SCHEMA``.
# This transport imports no candidate code, so a test keeps this copy equal.
PIDFILE_SCHEMA = 3


def open_daemon_request(request, *, home: Path, timeout: float):
    with (home / 'daemon.pid').open('rb') as source:
        raw = source.read(65537)
    if len(raw) > 65536:
        raise OSError('daemon identity exceeds its size limit')
    record = json.loads(raw)
    target = urlparse(request.full_url)
    if (record.get('schema') != PIDFILE_SCHEMA or target.scheme != 'https'
            or target.hostname != record.get('host') or target.port != record.get('port')):
        raise OSError('daemon pin does not describe the probe endpoint')
    certificate = record.get('tls_certificate')
    if not isinstance(certificate, str) or not certificate or len(certificate) > 8192:
        raise OSError('daemon TLS identity is unavailable')
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False
    context.load_verify_locations(cadata=certificate)
    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None
    return build_opener(ProxyHandler({}), HTTPSHandler(context=context), NoRedirect()).open(request, timeout=timeout)
