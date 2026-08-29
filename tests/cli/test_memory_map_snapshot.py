"""Memory map builds every section from one store snapshot."""
import types


def test_memory_map_reads_records_and_edges_once(monkeypatch, tmp_path, capsys):
    from daecore.cli.memory_commands import common
    from daecore.cli.memory_commands.inventory import cmd_memory_map

    class CountingStore:
        backend = types.SimpleNamespace(store_path=tmp_path / 'store.enc')

        def __init__(self):
            self.record_reads = 0
            self.edge_reads = 0

        def list_records(self, *, include_inactive=False):
            self.record_reads += 1
            return []

        def list_edges(self):
            self.edge_reads += 1
            return []

    store = CountingStore()
    monkeypatch.setattr(common, '_memory_store', lambda _args: store)
    monkeypatch.setattr(
        'daecore.cli.common._load_config',
        lambda _args: types.SimpleNamespace(index_path=tmp_path / 'index.db'),
    )
    monkeypatch.setattr(
        'daecore.observability.query_log.summarize_retrieval_activity',
        lambda: {},
    )
    args = types.SimpleNamespace(
        type=None, tier=None, tier_mode=None, attention=None, workspace=None,
        all=False, limit=50, json=True,
    )

    assert cmd_memory_map(args) == 0
    capsys.readouterr()
    assert store.record_reads == 1
    assert store.edge_reads == 1


def test_record_restamp_debt_advertises_the_exact_recovery_command():
    from daecore.cli.memory_commands.inventory import _inventory_health_rows

    current = {
        'safety': {
            'classification_pending': 2,
            'legacy_content_truncated': 0,
        },
    }
    report = {
        'projection': {
            'projectable_records': 0,
            'indexed_rows': 0,
            'missing_from_index': 0,
            'extra_in_index': 0,
        },
    }

    rows = _inventory_health_rows(
        report,
        current,
        arrow='->',
        separator=' | ',
    )
    rendered = ' '.join(value for _status, _label, value in rows)

    assert '2 restamp pending' in rendered
    assert 'run daecore memory reclassify' in rendered
