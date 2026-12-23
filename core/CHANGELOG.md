# Changelog

Changes to `daecore-core`, the compiled package that gives Daecore its
encrypted storage and keyword search, newest first. Each Daecore release
requires one exact version of it, so most readers want
[Daecore's changelog](https://github.com/tuan-hg/daecore/blob/main/CHANGELOG.md).

## 0.3.2

- The bundled storage engine is now SQLCipher 4.22.0, built on SQLite 3.55.0.
  It was SQLCipher 4.21.0, built on SQLite 3.54.1. The encrypted file format is
  unchanged. Checking every page of a store takes about a quarter less time.
- The database driver is now sqlcipher3 0.7.0. Its errors carry SQLite's
  detailed code, for example which kind of lock stopped a write.
- New: the package can split text into the pieces that Daecore's search model
  reads, from the model's own `tokenizer.json`. It gives the same pieces as the
  `tokenizers` library and keeps about 6 MiB in memory, where the library keeps
  about 70. It refuses a file whose rules it does not follow.
- Writing the keyword index cuts and counts the words inside the package. They
  no longer pass through Python one by one, so a large group of passages takes
  about a third less time to write.
- Comparing a question with the stored passages uses wider processor
  instructions where the processor has them. On an x86-64 test machine the
  comparison took about half the time, with equal results.
- On Windows, the process that reads documents now refuses extensions from other
  programs, fonts that are not installed, wrong handles, and libraries from
  another computer or an untrusted program. It looks for libraries in System32
  first.
- The Windows code uses Microsoft's own `windows-sys` package. It used `winapi`,
  which is no longer maintained.
- The Linux package is about 4 MB smaller to download and 16 MB smaller on disk,
  because its two programs no longer carry debug data and symbol names.
- Every build now takes its build tools by exact version and hash from
  `build-tools.lock`, which the source archive includes.
- Updated Rust packages: `libsqlite3-sys` 0.41.0, the interface to SQLite that
  keyword search uses, `serde` 1.0.230 and, for Linux and macOS, `libc` 0.2.192.
- Fixed: building the package from source on Windows stopped with "'jimsh0.exe'
  is not recognized" in a shell that does not start programs from the current
  folder.

## 0.3.1

- The bundled storage engine is now SQLCipher 4.21.0, built on SQLite 3.54.1,
  with OpenSSL 3.5.10. It was SQLCipher 4.17.0, built on SQLite 3.53.3, with
  OpenSSL 3.5.8. The encrypted file format is unchanged.
- Fixed: the database driver could stop the process when a connection was
  closed while one of its statements was still alive. The driver is now
  sqlcipher3 0.6.5.
- `serde_json` is updated to 1.0.157, which fixes three published advisories,
  and `lz4_flex` to 0.14.2. No path in the core was found to reach the
  `serde_json` flaws.
- The package's PyPI page now links to Daecore on PyPI, and to the source,
  the issue tracker and this changelog.

## 0.3.0 — first public release

The first public release, built for Daecore 0.3.0.
