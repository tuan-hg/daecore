"""Per-template golden_set.example.jsonl files.

Each `<template-name>.example.jsonl` is a 5-7 entry illustrative golden
set shipped alongside the matching `templates/<name>.toml`. `daecore init`
copies the matching example into the user's repo at
`eval/golden_set.example.jsonl` so they have a starting point for
`daecore bootstrap-golden-set --interactive` (which produces the real
`golden_set.jsonl` used by `daecore eval` and optional LoRA training).

The example entries do NOT reference real files in the user's repo —
their `source_file` paths are placeholders. They exist to demonstrate
the JSON shape, the type taxonomy, and the level of specificity that
makes a question a good retrieval target.
"""
