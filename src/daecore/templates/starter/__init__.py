"""Starter-content seeds for `daecore init --auto` scaffold mode.

When the heuristic detects an empty/sparse workspace (< 5 markdown files
in candidate dirs), `daecore init --auto` writes starter `docs/` files
using these templates. Each file ships with a short comment plus 1-2
placeholder entries the user replaces.

After scaffolding, `daecore refresh` should index ~6-12 chunks (depending
on how many categories the user chose) — enough to validate the pipeline
end-to-end, not enough to LoRA-train against (training is deferred until
the user accumulates ~100+ real chunks).
"""
