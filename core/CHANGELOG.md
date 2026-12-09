# Changelog

Changes to `daecore-core`, the compiled package that gives Daecore its
encrypted storage and keyword search, newest first. Each Daecore release
requires one exact version of it, so most readers want
[Daecore's changelog](https://github.com/tuan-hg/daecore/blob/main/CHANGELOG.md).

## 0.3.1

- The bundled storage engine is now SQLCipher 4.21.0, built on SQLite 3.54.1,
  with OpenSSL 3.5.10. It was SQLCipher 4.17.0, built on SQLite 3.53.3, with
  OpenSSL 3.5.8. The encrypted file format is unchanged.
- Fixed: the database driver could stop the process when a connection was
  closed while one of its statements was still alive. The driver is now
  sqlcipher3 0.6.5.

## 0.3.0 — first public release

The first public release, built for Daecore 0.3.0.
