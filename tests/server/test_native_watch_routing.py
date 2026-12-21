"""Check live edit routing against the consent ledger before any source I/O."""
from __future__ import annotations

from pathlib import Path

from daecore.memory import native_import
from daecore.memory.native_providers import SOURCE_CLAUDE
from daecore.server.watch.native_sources import NativeSources
from daecore.sync.consent import grant_install_sources


def test_cold_event_routes_do_not_probe_even_an_unavailable_sibling(tmp_path, monkeypatch):
    roots = [tmp_path / name for name in ('healthy', 'missing')]
    roots[0].mkdir()
    sources = [native_import.NativeMemorySource(
        SOURCE_CLAUDE, path, (), f'imported:{SOURCE_CLAUDE}:test', workspace_id='ws-test', segment_key=path.name,
    ) for path in roots]
    grant_install_sources(sources, names={'ws-test': 'test'})
    observed = native_import.consented_native_memory_routes()
    assert {source.path: source.readable for source in observed} == {roots[0]: True, roots[1]: False}
    probes = []
    stat = Path.stat

    def record(path, **options):
        if path in roots:
            probes.append(path)
        return stat(path, **options)

    monkeypatch.setattr(Path, 'stat', record)
    routes = NativeSources()
    for source in observed:
        path = source.path / 'feedback_choice.md'
        route = routes.source_for(path)
        assert route.path == source.path and route.consent_key == source.consent_key
        assert route.workspace_id == source.workspace_id and route.segment_key == source.segment_key
        assert routes.takes(path) and not routes.takes(path.with_suffix('.bin'))
    assert not routes.takes(tmp_path / 'feedback_choice.md')
    assert probes == []
