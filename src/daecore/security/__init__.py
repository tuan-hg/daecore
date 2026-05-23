"""Security primitives: keystore for at-rest encryption.

The encryption-at-rest flag is default-off (``DAECORE_ENCRYPT_AT_REST=0``).
The SQLCipher compatibility spike has a working ``sqlcipher3`` driver path;
the keystore and flag wiring are present before storage-side encryption is
implemented and enabled.
"""
