# Parser fixtures

These fixtures are sample documents the readers and the packer are checked on. They
test known behavior, not general accuracy on unseen documents.

`corpus/clean/` holds representative Markdown documents, and `corpus/taxonomy/` adds
documents that once exposed a specific failure. The packer's tests cut every Markdown
and markup file here and check that each passage maps back to the file and that no
unit is lost.

The Markdown examples in `corpus/taxonomy/` and `corpus/clean/dated_incidents.md`
were written for this project. They describe Mossleaf, an invented static-site
generator; their events, names and dates are fictional.

`fidelity/` holds the authored set with its handwritten answer key,
[`fidelity/manifest.json`](fidelity/manifest.json): each case names what a reader must
find in its input, and what it may leave out.
