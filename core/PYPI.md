# daecore-core

`daecore-core` is the compiled core of [Daecore](https://pypi.org/project/daecore/),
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
- **The search model's tokenizer:** splits text into the word pieces the model
  reads. It gives the same pieces as the `tokenizers` library, in a few megabytes
  of memory.
- **Filters inside the database:** a read-only SQL table over compact match bits,
  so selection runs in SQL without a Python call per row.
- **The document decoder's sandbox:** starts the process that reads PDF, Word,
  PowerPoint and HTML files, confined by the operating system so that it reads
  only its own program files and cannot write files, reach the network or start
  another process. On Windows it runs in an AppContainer with no capabilities,
  which can still read what the system grants to every app, inside a job that
  limits its memory and allows one process. On Linux it ends with its parent,
  and once its document libraries are loaded a seccomp filter allows only the
  system calls decoding needs, under memory and CPU-time limits. On macOS a
  deny-by-default sandbox profile confines it. Every change tests this
  confinement on Windows, Linux and macOS.

Wheels are published for CPython 3.14 on Windows x64, Linux x64 and Apple silicon
macOS, and need no compiler. A source archive is available for other platforms.
Build instructions are in
[core/README.md](https://github.com/tuan-hg/daecore/blob/main/core/README.md),
and each release's changes in the
[core's changelog](https://github.com/tuan-hg/daecore/blob/main/core/CHANGELOG.md).
