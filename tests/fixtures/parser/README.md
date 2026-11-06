# Parser fixtures

These fixtures check how `parser = "auto"` reads a document. Each fixture is parsed
twice, with the extractor for its labelled shape and with automatic selection, and
both must produce the same passages. They test known behavior, not general accuracy
on unseen documents.

`corpus/clean/` contains a representative example of each shape, labelled in
[`labels.jsonl`](labels.jsonl). `corpus/taxonomy/` adds specific failure cases, with
its own [labels](corpus/taxonomy/labels.taxonomy.jsonl). Each label names a fixture's
`file`, its expected `shape` and the `source_name` it is parsed under, and may add a
`note`.

The Markdown examples in `corpus/taxonomy/` and `corpus/clean/dated_incidents.md`
were written for this project to exercise parser shapes. They describe Mossleaf,
an invented static-site generator; their events, names and dates are fictional.

From a source checkout, `python -m tests._helpers.equivalence_corpus` compares the
clean set, and `tests/indexing/test_parser_equivalence.py` compares both sets.
