"""Native source containment compares logical paths, including Windows aliases."""
import os

import pytest

from daecore.memory.native_import import discover_native_memory_sources


@pytest.mark.skipif(os.name != 'nt', reason='Windows extended-length paths')
def test_discovery_keeps_a_long_file_inside_its_native_source(tmp_path):
    # Two long folders pass 260 characters however short the temporary root is.
    home = tmp_path / ('nested-' * 20) / ('nested-' * 20)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    path = folder / 'raw_memories.md'
    path.write_text('A retained source observation.', encoding='utf-8')
    assert len(str(path)) > 260
    sources = discover_native_memory_sources(home)
    assert len(sources) == 1 and len(sources[0].files) == 1
    found = sources[0].files[0].path
    assert found.samefile(path) and found.is_relative_to(folder.resolve())
