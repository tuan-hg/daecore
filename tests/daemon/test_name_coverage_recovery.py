"""Retain earlier visibility while evaluating each completed scan's exclusions."""
from contextlib import closing
from pathlib import Path

from daecore.memory.name_state import ABSENCE_SECONDS
from daecore.memory.store import MemoryStore
from tests.daemon.test_name_state_recovery import NOW, git_root, roundtrip

pytest_plugins = ('tests.daemon.test_name_state_recovery',)


def test_harmless_ignore_edit_preserves_warning_and_later_hidden_code_only_suspends_it(
    prepared_workspace, canonical_store_authority,
):
    config, _, entry = prepared_workspace
    root = Path(entry.root_path)
    git_root(root)
    source = root / 'code.py'
    source.write_text('old_name = True\n')
    ignored = root / 'preview.html'
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        original, = next(iter(store.name_histories((record.id,)).values())).values()
        source.unlink()
        (root / '.gitignore').write_text('*.html\n')
        ignored.write_text('old_name is only document text')
        assert not roundtrip(config, store, record, 100)
        assert roundtrip(config, store, record, 100 + ABSENCE_SECONDS) == ['old_name']

    with closing(MemoryStore(config)) as store:
        history, = next(iter(store.name_histories((record.id,)).values())).values()
        assert history.coverage == original.coverage
        assert history.checked_coverage_hash != history.coverage_hash
        ignored.unlink()
        ignored.mkdir()
        (ignored / 'hidden.py').write_text('old_name = True\n')
        assert not roundtrip(config, store, record, 200 + ABSENCE_SECONDS)
        assert not roundtrip(config, store, record, 200 + 2 * ABSENCE_SECONDS)
        (ignored / 'hidden.py').unlink()
        ignored.rmdir()
        # With the hiding folder gone the name is still missing, so its interval resumes from its own date.
        assert roundtrip(config, store, record, 300 + 2 * ABSENCE_SECONDS) == ['old_name']
