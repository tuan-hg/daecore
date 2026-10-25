"""Observe the real memory provider through the public assurance assembly."""
from types import SimpleNamespace


def memory_faults(home, master_key):
    from daecore.assurance_runtime.builtin import build_builtin_catalog
    from daecore.assurance_runtime.provider_set import build_assurance_provider_set
    from daecore.config import ResourcesConfig

    catalog = build_builtin_catalog()
    providers = build_assurance_provider_set(
        home=home,
        config=SimpleNamespace(index_path=home / 'index.db', resources=ResourcesConfig()),
        master=SimpleNamespace(key=master_key), ledger=SimpleNamespace(), catalog=catalog,
        checkpoint_engine=SimpleNamespace(), integrity_owner=SimpleNamespace(), workspace_count=0,
    )
    provider = providers.campaign.require('memory.lifecycle.provider')
    health = catalog.health_contracts['memory.lifecycle.health']
    result = provider.observe_campaign(health, provider.plan(health), lambda _done, action=None: None)
    assert result.reason_code != 'memory_not_initialized', 'the memory store must be present'
    return {name: count for name, count in result.counts.items() if name.endswith('_faults')}
