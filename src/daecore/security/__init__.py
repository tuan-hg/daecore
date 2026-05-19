"""Security primitives: keystore for at-rest encryption.

The encryption-at-rest flag is default-off (``DAECORE_ENCRYPT_AT_REST=0``)
until SQLCipher compatibility is proven across sqlite-vec, libsqlcipher, and
WAL mode.  The keystore and flag wiring are present before storage-side
encryption is enabled.
"""

