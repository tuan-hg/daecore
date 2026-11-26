# daecore-core

`daecore-core` is the compiled core of [Daecore](https://github.com/tuan-hg/daecore),
one memory for all your AI agents, stored locally and encrypted. Install Daecore
rather than this package: each Daecore release requires one exact core version.

It supplies, in one Python wheel:

- **Encrypted storage:** SQLCipher, an encrypted build of SQLite, with its Python
  driver.
- **Keyword search:** a Tantivy full-text index whose files live inside the
  encrypted database, never as plaintext files, scored with exact BM25.
- **The semantic search kernel:** exact Hamming distances over packed sign codes.
  Daecore scans the codes of every passage in a search's scope, then rescores the
  closest with more precise vectors.
- **Filters inside the database:** a read-only SQL table over compact match bits,
  so selection runs in SQL without a Python call per row.

Wheels are published for CPython 3.14 on Windows x64, Linux x64 and Apple silicon
macOS, and need no compiler. A source archive is available for other platforms.
Build instructions are in
[core/README.md](https://github.com/tuan-hg/daecore/blob/main/core/README.md).
