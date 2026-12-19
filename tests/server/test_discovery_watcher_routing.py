"""Watch candidates and coverage when the installation has a hard refresh pending."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.server.watch import routing as watch_routing


@pytest.mark.parametrize("name", ["data.csv", "records.ndjson", "records.jsonl", "records.JSONL"])
def test_watcher_keeps_supported_events(name):
    assert watch_routing.is_corpus_event_candidate(Path(name)) is True


def test_repo_policy_file_is_not_a_corpus_event_candidate():
    # Repository `.daecoreignore` files are inert: the daemon's config
    # observer watches the configuration authority instead.
    assert watch_routing.is_corpus_event_candidate(Path(".daecoreignore")) is False


def test_a_pending_refresh_or_restart_is_recorded_once_while_coverage_retries(monkeypatch):
    from daecore.server.watch import events as watch_events

    events, pending = [], {'hard': True}
    monkeypatch.setattr(watch_events, 'append_reindex_event', events.append)
    monkeypatch.setattr('daecore.config.load_authority_document', lambda: object())
    monkeypatch.setattr('daecore.config.validate_authority_document', lambda doc, registry: None)
    monkeypatch.setattr('daecore.config.config_from_authority',
                        lambda doc, registry=None: SimpleNamespace(authority_geometry_hash='served'))
    monkeypatch.setattr('daecore.config.hard_refresh_required', lambda config: pending['hard'])
    monkeypatch.setattr('daecore.config.project_corpus_plane', lambda config, requested: config)
    monkeypatch.setattr(watch_routing, '_STAGED_ACTION', None)
    served = SimpleNamespace(authority_geometry_hash='served')

    for _ in range(3):
        assert watch_routing.automatic_corpus_config(served, None) is None
    assert [event['required_action'] for event in events] == ['daecore refresh']
    pending['hard'] = False
    assert watch_routing.automatic_corpus_config(served, None) is served
    # A refresh that becomes due again later is a new pending state.
    pending['hard'] = True
    assert watch_routing.automatic_corpus_config(served, None) is None
    assert [event['required_action'] for event in events] == ['daecore refresh', 'daecore refresh']
