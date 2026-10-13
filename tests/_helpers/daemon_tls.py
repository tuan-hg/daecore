"""Synthetic TLS material for local server fixtures, independent of any real home."""
from __future__ import annotations

import os
import ssl
import tempfile
from functools import cache
from pathlib import Path

from daecore.daemon.tls import generate_identity
from daecore.private_files import open_private


@cache
def fixture_certificate():
    """A real public certificate for identity-only fixtures with no listener."""
    return generate_identity()[0]


def tls_context():
    certificate, key = generate_identity()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    with tempfile.TemporaryDirectory(prefix='daemon-test-tls-') as directory:
        root = Path(directory)
        for name, payload in (('cert.pem', certificate.encode('ascii')), ('key.pem', key)):
            with os.fdopen(open_private(root / name), 'wb') as target:
                target.write(payload)
        context.load_cert_chain(root / 'cert.pem', root / 'key.pem')
    return certificate, context
