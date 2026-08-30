from __future__ import annotations

from daecore.workspace.identity import root_key


def test_running_daemon_adds_a_new_native_watch_without_restart(
    monkeypatch,
    tmp_path,
):
    from daecore.server import watcher

    existing = tmp_path / 'existing'
    added = tmp_path / 'added'
    existing.mkdir()
    added.mkdir()
    scheduled = []

    class Observer:
        def schedule(self, handler, path, *, recursive):
            scheduled.append((handler, path, recursive))
            return f'watch:{path}'

        def unschedule(self, _watch):
            raise AssertionError('no active watch should be removed')

    handler = object()
    config = object()
    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(watcher._state._lifecycle_stopping, 'is_set', lambda: False)
    monkeypatch.setattr(watcher._state, '_native_watcher_started', True)
    monkeypatch.setattr(watcher._state, '_native_watcher_observer', Observer())
    monkeypatch.setattr(watcher._state, '_native_watcher_handler', handler)
    monkeypatch.setattr(watcher._state, '_native_watcher_root_config', config)
    monkeypatch.setattr(
        watcher._state,
        '_native_watcher_watches',
        {root_key(existing): 'watch:existing'},
    )
    monkeypatch.setattr(watcher._state, '_native_watcher_watch_count', 1)
    monkeypatch.setattr(
        watcher,
        '_resolve_native_watch_specs',
        lambda current: [(existing, True), (added, True)] if current is config else [],
    )

    watcher._ensure_native_watch_coverage()

    assert scheduled == [(handler, str(added), True)]
    assert watcher._state._native_watcher_watches == {
        root_key(existing): 'watch:existing',
        root_key(added): f'watch:{added}',
    }
    assert watcher._state._native_watcher_watch_count == 2
    assert watcher._state._native_watcher_requested_watch_count == 2


def test_first_consent_starts_the_native_observer_on_the_next_tick(
    monkeypatch,
):
    from daecore.server import watcher

    config = object()
    started = []
    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(watcher._state._lifecycle_stopping, 'is_set', lambda: False)
    monkeypatch.setattr(watcher._state, '_native_watcher_started', False)
    monkeypatch.setattr(watcher, '_get_config', lambda: config)
    monkeypatch.setattr(
        watcher,
        '_start_native_memory_watcher',
        lambda current: started.append(current),
    )

    watcher._ensure_native_watch_coverage()

    assert started == [config]


def test_failed_new_watch_stays_visible_as_partial_coverage(
    monkeypatch,
    tmp_path,
):
    from daecore.server import watcher

    root = tmp_path / 'new-source'
    root.mkdir()

    class Observer:
        def schedule(self, _handler, _path, *, recursive):
            assert recursive is True
            raise OSError('watch denied')

    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(watcher._state._lifecycle_stopping, 'is_set', lambda: False)
    monkeypatch.setattr(watcher._state, '_native_watcher_started', True)
    monkeypatch.setattr(watcher._state, '_native_watcher_observer', Observer())
    monkeypatch.setattr(watcher._state, '_native_watcher_handler', object())
    monkeypatch.setattr(watcher._state, '_native_watcher_root_config', object())
    monkeypatch.setattr(watcher._state, '_native_watcher_watches', {})
    monkeypatch.setattr(watcher._state, '_native_watcher_watch_count', 0)
    monkeypatch.setattr(watcher, '_append_native_watcher_failed', lambda _error: None)
    monkeypatch.setattr(
        watcher,
        '_resolve_native_watch_specs',
        lambda _config: [(root, True)],
    )

    watcher._ensure_native_watch_coverage()

    assert watcher._state._native_watcher_watch_count == 0
    assert watcher._state._native_watcher_requested_watch_count == 1


def test_disconnected_native_root_is_unscheduled_without_a_restart(
    monkeypatch,
    tmp_path,
):
    from daecore.server import watcher

    retained = tmp_path / 'retained'
    removed = tmp_path / 'removed'
    retained.mkdir()
    removed.mkdir()
    removed_watches = []

    class Observer:
        def schedule(self, _handler, _path, *, recursive):
            raise AssertionError('every desired watch already exists')

        def unschedule(self, watch):
            removed_watches.append(watch)

    config = object()
    monkeypatch.setattr(watcher, '_automatic_sync_enabled', lambda: True)
    monkeypatch.setattr(watcher._state._lifecycle_stopping, 'is_set', lambda: False)
    monkeypatch.setattr(watcher._state, '_native_watcher_started', True)
    monkeypatch.setattr(watcher._state, '_native_watcher_observer', Observer())
    monkeypatch.setattr(watcher._state, '_native_watcher_handler', object())
    monkeypatch.setattr(watcher._state, '_native_watcher_root_config', config)
    monkeypatch.setattr(
        watcher._state,
        '_native_watcher_watches',
        {
            root_key(retained): 'watch:retained',
            root_key(removed): 'watch:removed',
        },
    )
    monkeypatch.setattr(
        watcher,
        '_resolve_native_watch_specs',
        lambda current: [(retained, True)] if current is config else [],
    )

    watcher._ensure_native_watch_coverage()

    assert removed_watches == ['watch:removed']
    assert watcher._state._native_watcher_watches == {
        root_key(retained): 'watch:retained',
    }
    assert watcher._state._native_watcher_watch_count == 1
    assert watcher._state._native_watcher_requested_watch_count == 1
