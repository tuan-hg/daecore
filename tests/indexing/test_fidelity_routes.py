"""The authored fidelity set through every build route: each file stores exactly the passages its reader and the
packer give, its reader's facts pass the completeness check, and every unit reaches a passage."""
from __future__ import annotations

import json
import shutil
from contextlib import closing
from pathlib import Path
from unittest import mock

import pytest

from daecore.chunking.packer import pack_text
from daecore.chunking.record_packer import pack_records
from daecore.config import load_config
from daecore.documents.fidelity import check_completeness
from daecore.documents.readers import file_reader
from daecore.inference import passage_geometry
from daecore.retrieval import embedders, rebuild
from daecore.storage.index import connections, file_ledger
from daecore.storage.index.payloads import hydrate_text_rows
from daecore.workspace.registry import WorkspaceEntry, load_registry
from tests._helpers.watching import apply_file_turn
from tests._helpers.workspace_registry import register_workspace
from tests.indexing.test_file_ingest import _Embedder, _served

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

FIDELITY = Path(__file__).parents[1] / 'fixtures' / 'parser' / 'fidelity'
# A file the answer key reads under two option sets is built once, under the first.
CASES = list({case['input']: case for case in reversed(
    json.loads((FIDELITY / 'manifest.json').read_bytes())['cases'])}.values())[::-1]
_SEED = b'# Seed\n\nA note that makes the first build, before the authored files arrive.\n'


def _declarations() -> str:
    """Each file with options of its own in a declaration of its own, listed first, then every other file."""
    blocks = ['[workspace."ws-a".discovery]\nenabled = false\n']
    for number, case in enumerate(case for case in CASES if case['options']):
        name = Path(case['input']).name
        options = ''.join(f'{key} = {json.dumps(value)}\n' for key, value in sorted(case['options'].items()))
        blocks.append(f'[[workspace."ws-a".sources]]\nname = "options_{number}"\npath = "docs"\n'
                      f'files = ["{name}"]\n[workspace."ws-a".sources.parser_options]\n{options}')
    blocks.append('[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n')
    return '\n'.join(blocks)


def _workspace(tmp_path) -> Path:
    from tests._authority_fixtures import sync_authority_with_registry

    root = tmp_path / 'ws-a'
    (root / 'docs').mkdir(parents=True)
    (root / 'docs' / 'seed.md').write_bytes(_SEED)
    register_workspace(WorkspaceEntry('ws-a', 'ws-a', str(root), added_at='2026-12-01T00:00:00Z'))
    sync_authority_with_registry({'ws-a': _declarations()})
    return root


def _authored(root: Path) -> list[Path]:
    paths = []
    for case in CASES:
        target = root / 'docs' / Path(case['input']).name
        shutil.copyfile(FIDELITY / case['input'], target)
        paths.append(target)
    return paths


def _full_build(root: Path, **kwargs) -> None:
    with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
        rebuild.build_global_index(load_config(repo_root=root), load_registry(), **kwargs)


def _route(root: Path, route: str) -> None:
    """Index the authored files through one route, starting from an index that has not seen them."""
    if route == 'full':
        _authored(root)
        _full_build(root)
        return
    _full_build(root)
    paths = _authored(root)
    if route == 'workspace':
        with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
            rebuild.build_workspace_index(load_config(repo_root=root), load_registry(), 'ws-a')
        return
    config = _served(root)
    with mock.patch.object(embedders, 'make_embedder', return_value=_Embedder()):
        for path in paths:
            apply_file_turn(config, path)


@pytest.mark.parametrize('route', ['full', 'workspace', 'per-file'])
def test_every_authored_file_passes_the_completeness_check_on_each_route(tmp_path, route):
    root = _workspace(tmp_path)
    _route(root, route)
    geometry = passage_geometry.passage_geometry_for_config(_served(root))

    with closing(connections.open_db(load_config(repo_root=root).index_path)) as conn:
        for case in CASES:
            key = f"docs/{Path(case['input']).name}"
            reader = file_reader(key, declared=True)
            result = reader.read((root / key).read_bytes(), key, case['options'])
            check_completeness(result, case)
            stored = {(row['id'], row['content']) for row in hydrate_text_rows(conn, conn.execute(
                'SELECT id, content_ref FROM chunks WHERE source_path = ?', (key,)).fetchall())}
            row = file_ledger.read_file(conn, 'ws-a', key)
            seen = None if row is None else (row.verdict, row.reason)
            if result.disposition != 'parsed':
                # The route read the file and left it out for the reader's reason; an empty file is left out unread.
                expected = ('left_out', result.cause or result.disposition) if (root / key).stat().st_size else None
                assert not stored and seen == expected, key
                continue
            assert seen[0] == 'indexed', key
            pack = pack_records if reader.records else pack_text
            packed = pack(result, counter=geometry.counter, max_total_tokens=geometry.max_total_tokens,
                          workspace_id='ws-a', source_path=key)
            # The route stored exactly the packer's passages, and they reach every unit the reader kept.
            assert stored == {(p.passage_id, p.passage.text) for p in packed.passages}, key
            reached = {unit for p in packed.passages for unit in range(*p.unit_range)}
            # A heading with no text of its own reaches a passage through a frame that names it whole.
            named = {(r.origin, r.text) for p in packed.passages for r in p.passage.runs if r.role == 'heading path'}
            titles = {entry.span: entry.title + '\n' for entry in result.outline or ()}
            carried = {n for n, unit in enumerate(result.units) if (unit.span, titles.get(unit.span)) in named}
            assert reached | carried == set(range(len(result.units))), key
            assert all(result.units[n].kind == 'heading' for n in carried - reached), key
