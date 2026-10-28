"""A fresh TLS identity for one daemon lifetime, never a machine trust-store entry."""
from __future__ import annotations

import ssl
from datetime import UTC, datetime, timedelta

from daecore import file_probe


def generate_identity() -> tuple[str, bytes]:
    """Return the public PEM certificate and private PEM key for this run."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'Daecore daemon')])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name)
        .public_key(key.public_key()).serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(key, algorithm=None)
    )
    return (
        certificate.public_bytes(serialization.Encoding.PEM).decode('ascii'),
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                          serialization.NoEncryption()),
    )


def server_config(app, *, host: str, port: int, certificate: str, private_key: bytes, log_level: str):
    """Load the server TLS context, then retire its private staging before bind."""
    import uvicorn

    from daecore.operation_files import WorkArea
    from daecore.paths import home

    area = WorkArea(home())
    with area.atomic_file() as cert, area.atomic_file() as key:
        cert.write(certificate.encode('ascii'))
        key.write(private_key)
        config = uvicorn.Config(
            app, host=host, port=port, log_level=log_level,
            ssl_certfile=str(cert.path), ssl_keyfile=str(key.path),
        )
        config.load()
        config.ssl.minimum_version = ssl.TLSVersion.TLSv1_3
    if file_probe.path_exists(cert.path) or file_probe.path_exists(key.path):
        raise OSError('daemon TLS staging could not be removed; listener was not started')
    return config


__all__ = ['generate_identity', 'server_config']
