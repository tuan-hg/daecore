"""A fresh TLS identity for one daemon lifetime, never a machine trust-store entry."""
from __future__ import annotations

import ssl
from datetime import UTC, datetime, timedelta

#: How long startup waits to remove the private key from disk before refusing to listen.
STAGING_REMOVAL_SECONDS = 10.0


def generate_identity() -> tuple[str, bytes]:
    """Return the public PEM certificate and private PEM key for this run."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = ed25519.Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'Daecore daemon')])
    # The system clock, not time_utils.utc_now: TLS checks the validity window against the operating system's
    # clock, so a clock set for a replay or a test would make the certificate invalid.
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

    from daecore._exclusive_lock import LockHeldError
    from daecore.operation_files.publication import staged_file
    from daecore.operation_files.results import WorkError
    from daecore.operation_files.work_area import WorkArea
    from daecore.paths import home

    area = WorkArea(home())
    with staged_file(area) as cert, staged_file(area) as key:
        cert.write(certificate.encode('ascii'))
        key.write(private_key)
        config = uvicorn.Config(
            app, host=host, port=port, log_level=log_level,
            ssl_certfile=str(cert.path), ssl_keyfile=str(key.path),
        )
        config.load()
        config.ssl.minimum_version = ssl.TLSVersion.TLSv1_3
        try:
            key.discard(timeout=STAGING_REMOVAL_SECONDS)
            cert.discard(timeout=STAGING_REMOVAL_SECONDS)
        except (OSError, WorkError, LockHeldError) as exc:
            raise OSError('daemon TLS staging could not be removed; listener was not started') from exc
    return config


__all__ = ['generate_identity', 'server_config']
