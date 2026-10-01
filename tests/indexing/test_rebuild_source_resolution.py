from __future__ import annotations

from pathlib import Path


def test_rebuild_source_marks_activated_pointerless_state_for_global_repair(
    tmp_path, monkeypatch,
):
    from daecore.retrieval.build import global_build
    from daecore.storage import index_generations as generations

    base = tmp_path / "index.db"
    monkeypatch.setattr(
        generations,
        "resolve_index_path",
        lambda _base: (_ for _ in ()).throw(
            generations.GenerationActivationError("pointer unavailable")
        ),
    )

    source, repair_required = global_build._resolve_rebuild_source(Path(base))

    assert source == base
    assert repair_required is True


def test_rebuild_source_returns_the_served_generation_when_pointer_resolves(
    tmp_path, monkeypatch,
):
    from daecore.retrieval.build import global_build
    from daecore.storage import index_generations as generations

    base = tmp_path / "index.db"
    served = tmp_path / "index.db.gen-0007"
    monkeypatch.setattr(generations, "resolve_index_path", lambda _base: served)

    assert global_build._resolve_rebuild_source(base) == (served, False)
