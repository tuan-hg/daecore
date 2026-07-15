from __future__ import annotations

from types import SimpleNamespace


def test_spreading_activation_surfaces_one_hop_neighbors(tmp_path, monkeypatch):
    from daecore.memory import MemoryStore
    from daecore.retrieval.spreading_activation import spread_memory_results

    monkeypatch.setenv("DAECORE_SPREADING_ACTIVATION", "on")
    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    a = store.remember("Auth invariant", zone="auth")
    b = store.remember("Auth retry detail", zone="auth")
    store.reinforce_edges([a.id, b.id], weight_delta=0.5)

    results = spread_memory_results(
        store,
        [{"memory_id": a.id, "score": 0.8, "zone": "auth"}],
        max_results=2,
    )

    assert [item["memory_id"] for item in results] == [a.id, b.id]
    assert results[1]["spread"] is True


def test_spreading_activation_withholds_a_foreign_workspace_neighbor(tmp_path, monkeypatch):
    """An edge is free to cross workspaces, so the NEIGHBOR's origin set
    decides — never the seed's. A reader being allowed to see a record says
    nothing about what that record happens to be linked to, and without this
    every coactivation is a disclosure channel out of the reader's workspace.
    """
    from daecore.memory import MemoryStore
    from daecore.retrieval.spreading_activation import spread_memory_results

    monkeypatch.setenv("DAECORE_SPREADING_ACTIVATION", "on")
    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    a = store.remember("Auth invariant", zone="auth", workspace_id="ws-a")
    b = store.remember("Auth retry detail", zone="auth", workspace_id="ws-b")
    store.reinforce_edges([a.id, b.id], weight_delta=0.5)
    seed = [{"memory_id": a.id, "score": 0.8, "zone": "auth"}]

    contained = spread_memory_results(
        store, seed, max_results=2, workspace_filter=frozenset({"ws-a"}),
    )
    assert [item["memory_id"] for item in contained] == [a.id]

    # Vacuity guard: the edge is real and DOES spread for a reader whose
    # admit-set covers the neighbor — so the assertion above is containment
    # doing the work, not a missing edge.
    visible = spread_memory_results(
        store, seed, max_results=2, workspace_filter=frozenset({"ws-a", "ws-b"}),
    )
    assert [item["memory_id"] for item in visible] == [a.id, b.id]


def test_spreading_activation_respects_zone_fence(tmp_path, monkeypatch):
    from daecore.memory import MemoryStore
    from daecore.retrieval.spreading_activation import spread_memory_results

    monkeypatch.setenv("DAECORE_SPREADING_ACTIVATION", "on")
    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    a = store.remember("Auth invariant", zone="auth")
    b = store.remember("Storage detail", zone="storage")
    store.reinforce_edges([a.id, b.id], weight_delta=1.0)

    results = spread_memory_results(
        store,
        [{"memory_id": a.id, "score": 0.8, "zone": "auth"}],
        max_results=2,
    )

    assert [item["memory_id"] for item in results] == [a.id]


def test_spreading_activation_no_multi_hop(tmp_path, monkeypatch):
    """Spread is strictly 1-hop. A→B→C should surface only B.

    The pre-fix bug at line 30 used `source_id not in by_id` as the
    seed-membership test. Because `by_id` accumulated newly-surfaced
    neighbors, B (a hop-1 target) became a valid spread source on the
    next edge iteration and pulled in C — multi-hop. The fix captures
    `original_sources` at entry and gates all spread on that frozenset.
    """
    from daecore.memory import MemoryStore
    from daecore.retrieval.spreading_activation import spread_memory_results

    monkeypatch.setenv("DAECORE_SPREADING_ACTIVATION", "on")
    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    a = store.remember("Auth A", zone="auth")
    b = store.remember("Auth B", zone="auth")
    c = store.remember("Auth C", zone="auth")
    # A↔B is a strong edge; B↔C is also strong. Pre-fix code spread
    # from A to B (hop-1) AND from B to C (hop-2 masquerading as hop-1).
    store.reinforce_edges([a.id, b.id], weight_delta=1.0)
    store.reinforce_edges([b.id, c.id], weight_delta=1.0)

    results = spread_memory_results(
        store,
        [{"memory_id": a.id, "score": 0.8, "zone": "auth"}],
        max_results=5,
    )

    ids = [item["memory_id"] for item in results]
    assert a.id in ids
    assert b.id in ids, "Hop-1 neighbor must be surfaced"
    assert c.id not in ids, (
        "Hop-2 neighbor must not be surfaced; spreading is 1-hop"
    )


def test_spreading_activation_cfgt_fence_enforced(tmp_path, monkeypatch):
    """Edges that cross CFGT zone boundaries do not produce spread."""
    from daecore.memory import MemoryStore
    from daecore.retrieval.spreading_activation import spread_memory_results

    monkeypatch.setenv("DAECORE_SPREADING_ACTIVATION", "on")
    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    a = store.remember("Auth A", zone="auth")
    b = store.remember("Same-zone neighbor", zone="auth")
    c = store.remember("Cross-zone leak", zone="storage")
    store.reinforce_edges([a.id, b.id, c.id], weight_delta=1.0)

    results = spread_memory_results(
        store,
        [{"memory_id": a.id, "score": 0.9, "zone": "auth"}],
        max_results=5,
    )
    ids = [item["memory_id"] for item in results]
    assert a.id in ids
    assert b.id in ids, "Same-zone neighbor must be surfaced"
    assert c.id not in ids, "Cross-zone neighbor must NOT cross the CFGT fence"


def test_spreading_activation_1_5x_cap(tmp_path, monkeypatch):
    """Total surfacing must never exceed 1.5× the requested max_results."""
    from daecore.memory import MemoryStore
    from daecore.retrieval.spreading_activation import spread_memory_results

    monkeypatch.setenv("DAECORE_SPREADING_ACTIVATION", "on")
    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    seed = store.remember("Seed", zone="auth")
    neighbors = [
        store.remember(f"Neighbor {idx}", zone="auth") for idx in range(20)
    ]
    # Reinforce edges from seed to every neighbor. With max_results=4 the
    # 1.5× cap caps the total at 6 (4 + 2 spread). Without the cap, the
    # loop would surface every neighbor.
    for n in neighbors:
        store.reinforce_edges([seed.id, n.id], weight_delta=1.0)

    max_results = 4
    results = spread_memory_results(
        store,
        [{"memory_id": seed.id, "score": 0.9, "zone": "auth"}],
        max_results=max_results,
    )

    cap = max(max_results, int(max_results * 1.5))
    assert len(results) <= cap, f"len(results)={len(results)} exceeds cap {cap}"


def test_spreading_activation_rfdp_outcome_callback(tmp_path, monkeypatch):
    """`on_outcome` is plumbed through and invokable by downstream consumers.

    `spread_memory_results` does not invoke the callback itself
    (the "use" event has not happened yet); the test verifies the
    parameter is accepted and that the caller can record outcomes
    against the surfaced neighbors through the callback contract.
    """
    from daecore.memory import MemoryStore
    from daecore.retrieval.spreading_activation import spread_memory_results

    monkeypatch.setenv("DAECORE_SPREADING_ACTIVATION", "on")
    config = SimpleNamespace(memory_root=tmp_path / "memory", repo_root=tmp_path)
    store = MemoryStore(config)
    a = store.remember("Seed", zone="auth")
    b = store.remember("Neighbor", zone="auth")
    store.reinforce_edges([a.id, b.id], weight_delta=1.0)

    recorded: list[tuple[str, bool]] = []

    def on_outcome(memory_id: str, grounded: bool) -> None:
        recorded.append((memory_id, grounded))

    results = spread_memory_results(
        store,
        [{"memory_id": a.id, "score": 0.9, "zone": "auth"}],
        max_results=2,
        on_outcome=on_outcome,
    )

    spread_items = [item for item in results if item.get("spread")]
    assert spread_items, "test setup expected one spread-surfaced neighbor"
    spread = spread_items[0]

    # The callable must be plumbed through on each spread item.
    handle = spread.get("_rfdp_record_outcome")
    assert callable(handle)
    # Caller-driven recording: the contract supports caller-invoked
    # outcome events, both grounded=True and grounded=False.
    handle(spread["memory_id"], True)
    handle(spread["memory_id"], False)
    assert (spread["memory_id"], True) in recorded
    assert (spread["memory_id"], False) in recorded
    # Default outcome at spread time is `unobserved` — only the caller
    # decides when the event becomes observed.
    assert spread["rfdp_outcome"] == "unobserved"
