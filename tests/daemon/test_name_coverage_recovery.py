"""A name already missing keeps its date, and its warning, whatever a later scan can no longer see."""
from contextlib import closing
from pathlib import Path

from daecore.memory.code_references.decisions import ABSENCE_SECONDS
from daecore.memory.store import MemoryStore
from tests._helpers.name_rounds import histories
from tests.daemon.test_name_state_recovery import NOW, git_root, roundtrip

pytest_plugins = ('tests.daemon.test_name_state_recovery',)


def test_an_ignore_edit_keeps_an_established_warning_whatever_it_hides_later(
    prepared_workspace, canonical_store_authority,
):
    config, _, entry = prepared_workspace
    root = Path(entry.root_path)
    git_root(root)
    source = root / 'old_name.py'
    source.touch()
    ignored = root / 'preview.html'
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `old_name.py`.', now=NOW).record
        assert not roundtrip(config, store, record, 1)
        source.unlink()
        (root / '.gitignore').write_text('*.html\n')
        ignored.write_text('old_name.py is only document text')
        assert not roundtrip(config, store, record, 100)
        assert roundtrip(config, store, record, 100 + ABSENCE_SECONDS) == ['old_name.py']

    with closing(MemoryStore(config)) as store:
        history, = next(iter(histories(store, (record.id,)).values())).values()
        # The row follows the scope of the check that judged it, so the next change compares with this one.
        assert history.coverage.digest == history.coverage_hash == history.checked_coverage_hash
        missing_since = history.missing_since
        ignored.unlink()
        ignored.mkdir()
        (ignored / 'old_name.py').touch()
        # The file now sits in a folder the ignore rules hide, outside what checks look at: the warning stays.
        assert roundtrip(config, store, record, 200 + ABSENCE_SECONDS) == ['old_name.py']
        history, = next(iter(histories(store, (record.id,)).values())).values()
        assert history.missing_since == missing_since
