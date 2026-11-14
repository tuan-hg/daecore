"""Link walks: breadth-first pages, their limits and completion states, and cursors that restart honestly."""

from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext

import pytest

from daecore.server.reads.continuations import ContinuationCache, CursorRestart
from daecore.server.reads.link_walks import (
    Expanded,
    Link,
    PageLimits,
    SnapshotRetired,
    Step,
    WalkLimits,
    WalkRequest,
    WalkRootError,
    walk_page,
)


class Graph:
    """A fixed graph: each item's outgoing links in order; a target starting
    with ``!`` is skipped as stale."""

    def __init__(self, edges, *, text=0, revision=0):
        self.edges = edges
        self.text = text
        self.revision = revision
        self.expansions = []

    def reading(self):
        return nullcontext()

    def root(self, spec):
        if spec not in self.edges and not any(spec in targets for targets in self.edges.values()):
            raise WalkRootError('not_found', 'root is not available here')
        return spec, 'document'

    def phases(self, item, kind):
        return ('out',) if self.edges.get(item) else ()

    def expand(self, item, kind, phase, resume, *, examine):
        self.expansions.append(item)
        targets = self.edges[item]
        start = resume or 0
        chunk = targets[start:start + examine]
        steps = tuple(
            Step(start + offset + 1, skipped='stale') if target.startswith('!')
            else Step(start + offset + 1, link=Link('points_to', item, target, occurrence=('body', 'v1', start + offset)))
            for offset, target in enumerate(chunk)
        )
        end = start + len(chunk)
        return Expanded(steps, len(chunk), end if end < len(targets) else None)

    def kind(self, item):
        return 'document'

    def present(self, reached):
        return {'id': reached.item, 'text': 'x' * self.text}

    def present_link(self, link):
        return (link.source, link.kind, link.target)

    def root_part(self, root, item):
        return None

    def attention(self, link):
        return None

    def links_revision(self):
        return self.revision


def _page(graph, request, *, cursor=None, cache, epoch='e', generation='g', **options):
    options.setdefault('limits', PageLimits(items=20))
    return walk_page(
        request, cursor=cursor, open_graph=lambda: nullcontext(graph), epoch=epoch, generation=generation,
        cache=cache, **options,
    )


def _walk(graph, request, *, cache=None, **options):
    """Every page of one walk: the items reached, in order, and the pages."""
    cache = cache if cache is not None else ContinuationCache()
    pages, cursor = [], None
    for _ in range(200):
        page = _page(graph, request, cursor=cursor, cache=cache, **options)
        pages.append(page)
        cursor = page.cursor
        if cursor is None:
            return [reached for page in pages for reached in page.items], pages
    pytest.fail('the walk never finished')


def _star(count, *, prefix='t'):
    return {'root': [f'{prefix}{index:04d}' for index in range(count)]}


def test_one_shortest_path_per_item_ties_to_the_lower_id():
    graph = Graph({
        'a': ['x', 'c2', 'c1', 'd'],
        'c1': ['y'], 'c2': ['y', 'z'], 'd': ['z', 'a'],
    })
    items, _pages = _walk(graph, WalkRequest('a', max_depth=2))
    reached = {item.item: item for item in items}
    assert [item.item for item in items] == ['a', 'x', 'c2', 'c1', 'd', 'y', 'z']
    assert reached['x'].path == ('a', 'x')
    # c1, c2 and d are all a's children: the lower id reaches y and z first,
    # and the root is never reached again through d.
    assert reached['y'].path == ('a', 'c1', 'y')
    assert reached['z'].path == ('a', 'c2', 'z')
    assert [item.depth for item in items] == [0, 1, 1, 1, 1, 2, 2]


def test_a_root_is_one_named_item():
    for root in ('', '   ', None, ('a',), ['a'], ['a', 'b'], 7):
        with pytest.raises(ValueError, match='one id or workspace path'):
            WalkRequest(root)


def test_occurrences_and_closing_links_survive_paging_without_repeating_the_same_assertion():
    body = Link('points_to', 'a', 'b', occurrence=('body', 'v1', 1))
    note = Link('points_to', 'a', 'b', occurrence=('note', 'v1', 1))
    closing = Link('points_to', 'b', 'a', occurrence=('body', 'v1', 1))

    class Occurrences(Graph):
        def expand(self, item, kind, phase, resume, *, examine):
            links = (body, note) if item == 'a' else (body, closing)
            start = resume or 0
            end = min(len(links), start + examine)
            return Expanded(tuple(Step(index + 1, links[index], reaches='b' if item == 'a' else 'a')
                                  for index in range(start, end)), end - start, end if end < len(links) else None)

    items, pages = _walk(Occurrences({'a': ['b'], 'b': ['a']}), WalkRequest('a'), limits=PageLimits(links=1))
    assert [item.item for item in items] == ['a', 'b']
    assert [link for page in pages for link in page.links] == [('a', 'points_to', 'b'),
                                                               ('a', 'points_to', 'b'), ('b', 'points_to', 'a')]
    assert pages[-1].counts == {'points_to': {'out': 2}} and pages[-1].levels == (1, 1)


def test_walk_aliases_survive_a_later_collision_and_a_closing_link():
    from daecore.server.packets import shortened_references

    root = 'doc_' + '0' * 64
    first = 'doc_' + 'a' * 16 + 'b' * 48
    later = 'doc_' + 'a' * 16 + 'c' * 48

    def measure(page):
        return len(json.dumps(shortened_references(page.payload(), page.aliases)).encode('utf-8'))

    _items, pages = _walk(Graph({root: [first, later], later: [first]}), WalkRequest(root),
                         limits=PageLimits(items=2), measure_page=measure)
    replies = [shortened_references(page.payload(), page.aliases) for page in pages]
    name = replies[0]['items'][1]['id']
    assert replies[-1]['links'][-1] == (replies[-1]['items'][0]['id'], 'points_to', name)
    assert replies[-1]['items'][0]['id'] != name


def test_each_page_limit_ends_a_page_and_the_pages_together_hold_the_whole_walk():
    graph = Graph(_star(300), text=100)
    whole, _pages = _walk(graph, WalkRequest('root'), limits=PageLimits(
        items=10_000, links=10_000, bytes=10_000_000, visited=10_000, examined=10_000,
    ), ceilings=WalkLimits(visited=10_000, examined=10_000))
    for limits, per_page in (
        (PageLimits(items=20), 20),
        (PageLimits(links=7, items=100), 7),
        (PageLimits(bytes=1_500, items=100, links=1_000), None),
        (PageLimits(examined=16, items=100, links=1_000), 16),
        (PageLimits(visited=7, items=100, links=1_000), 7),
    ):
        items, pages = _walk(graph, WalkRequest('root'), limits=limits, ceilings=WalkLimits(examined=10_000))
        assert [item.item for item in items] == [item.item for item in whole]
        assert [page.status for page in pages] == ['partial'] * (len(pages) - 1) + ['complete']
        # The root takes a place on the first page.
        if per_page is not None:
            assert max(len(page.items) for page in pages[1:]) == per_page
        assert all(len(json.dumps(page.payload(), ensure_ascii=False).encode('utf-8')) <= limits.bytes for page in pages)


def test_the_byte_budget_includes_links_metadata_and_the_cursor():
    graph = Graph({'a': ['b']}, text=1_000)
    items, pages = _walk(graph, WalkRequest('a'), limits=PageLimits(bytes=2_000))
    assert [item.item for item in items] == ['a', 'b']
    assert len(pages) == 2
    assert all(len(json.dumps(page.payload()).encode('utf-8')) <= 2_000 for page in pages)
    assert [link for page in pages for link in page.links] == [('a', 'points_to', 'b')]


def test_a_page_of_multibyte_text_is_bounded_in_bytes():
    """Chinese text takes three UTF-8 bytes a character, so a page holds a third as many."""
    class Chinese(Graph):
        def present(self, reached):
            return {'id': reached.item, 'text': '字' * self.text}

    graph = Chinese(_star(40), text=100)
    items, pages = _walk(graph, WalkRequest('root'), limits=PageLimits(bytes=4_000, items=100, links=1_000))
    assert len(items) == 41 and len(pages) > 1
    for page in pages:
        assert len(json.dumps(page.payload(), ensure_ascii=False).encode('utf-8')) <= 4_000


def test_a_walk_ceiling_ends_it_as_limit_reached_never_complete():
    graph = Graph(_star(100))
    items, pages = _walk(graph, WalkRequest('root'), ceilings=WalkLimits(examined=40))
    assert pages[-1].status == 'limit_reached' and pages[-1].cursor is None
    assert 1 < len(items) < 101
    chain = {f'n{index}': [f'n{index + 1}'] for index in range(10)}
    _items, pages = _walk(Graph(chain), WalkRequest('n0', max_depth=3), ceilings=WalkLimits(visited=2))
    assert pages[-1].status == 'limit_reached'


@pytest.mark.parametrize('count,ceiling', [(1, 2), (10, 2), (600, 512)])
def test_leaf_results_and_roots_each_spend_one_visited_place(count, ceiling):
    items, pages = _walk(Graph(_star(count)), WalkRequest('root'),
                         ceilings=WalkLimits(visited=ceiling, examined=10_000))
    assert len(items) == ceiling
    assert pages[-1].status == 'limit_reached' and pages[-1].cursor is None


def test_repeated_targets_and_later_expansions_do_not_spend_another_visited_place():
    graph = Graph({'root': ['a', 'a', 'b'], 'a': ['b', 'c'], 'b': ['c']})
    items, pages = _walk(graph, WalkRequest('root', max_depth=3),
                         limits=PageLimits(visited=2), ceilings=WalkLimits(visited=5))
    assert [item.item for item in items] == ['root', 'a', 'b', 'c']
    assert pages[-1].status == 'complete'
    assert all(len(page.items) <= 2 for page in pages)


def test_the_requested_depth_bounds_the_walk_and_skips_are_counted():
    graph = Graph({'r': ['a', '!gone', 'b'], 'a': ['c'], 'c': ['d']})
    items, pages = _walk(graph, WalkRequest('r', max_depth=2))
    assert [item.item for item in items] == ['r', 'a', 'b', 'c']
    assert [item.depth for item in items] == [0, 1, 1, 2]
    assert pages[-1].status == 'complete'
    assert sum(page.skipped.get('stale', 0) for page in pages) == 1


def test_a_root_the_reader_cannot_see_is_refused():
    with pytest.raises(WalkRootError):
        _page(Graph({'r': ['a']}), WalkRequest('hidden'), cache=ContinuationCache())


@pytest.fixture
def partial():
    """A walk left after its first page, with its cache."""
    cache = ContinuationCache()
    graph = Graph(_star(60))
    request = WalkRequest('root')
    first = _page(graph, request, cache=cache)
    assert first.status == 'partial' and first.cursor
    return graph, request, cache, first


def test_the_cursor_continues_only_its_own_walk_at_its_latest_page(partial):
    graph, request, cache, first = partial
    second = _page(graph, request, cursor=first.cursor, cache=cache)
    assert second.page == 2 and not {item.item for item in second.items} & {item.item for item in first.items}
    with pytest.raises(CursorRestart) as stale:
        _page(graph, request, cursor=first.cursor, cache=cache)
    assert stale.value.code == 'cursor_stale'
    with pytest.raises(CursorRestart) as other:
        _page(graph, WalkRequest('root', max_depth=3), cursor=second.cursor, cache=cache)
    assert other.value.code == 'invalid_cursor'
    with pytest.raises(CursorRestart) as forged:
        _page(graph, request, cursor=second.cursor[:-4] + 'AAAA', cache=cache)
    assert forged.value.code == 'invalid_cursor'


@pytest.mark.parametrize(('change', 'code'), [
    ({'epoch': 'changed'}, 'scope_changed'),
    ({'generation': 'rebuilt'}, 'generation_retired'),
])
def test_a_changed_scope_or_retired_generation_restarts_the_walk(partial, change, code):
    graph, request, cache, first = partial
    with pytest.raises(CursorRestart) as restart:
        _page(graph, request, cursor=first.cursor, cache=cache, **change)
    assert restart.value.code == code
    # The walk is gone: even the original access cannot continue it.
    with pytest.raises(CursorRestart):
        _page(graph, request, cursor=first.cursor, cache=cache)


def test_an_expired_or_evicted_walk_restarts():
    now = [0.0]
    cache = ContinuationCache(entries=1, lifetime=900, clock=lambda: now[0])
    graph = Graph(_star(60))
    request = WalkRequest('root')
    first = _page(graph, request, cache=cache)
    now[0] = 901
    with pytest.raises(CursorRestart) as expired:
        _page(graph, request, cursor=first.cursor, cache=cache)
    assert expired.value.code == 'cursor_expired'
    older = _page(graph, request, cache=cache)
    # A cache of one walk evicts the older walk for the newer.
    _page(graph, request, cache=cache)
    with pytest.raises(CursorRestart) as evicted:
        _page(graph, request, cursor=older.cursor, cache=cache)
    assert evicted.value.code == 'cursor_expired'
    assert len(cache) == 1


@pytest.mark.parametrize('heading_chars', [20_000, 40_000])
def test_the_cache_counts_saved_text_and_stops_a_walk_that_cannot_fit(heading_chars):
    from daecore.storage.index.citation_reading import CitationReading

    class SavedReading(Graph):
        def expand(self, item, kind, phase, resume, *, examine):
            if resume is not None:
                return Expanded((), 0)
            return Expanded((), 1, {'reading': CitationReading('current', heading=('字' * heading_chars,))})

    cache = ContinuationCache(max_bytes=64 << 10)
    graph, request = SavedReading({'root': ['a']}), WalkRequest('root')
    first = _page(graph, request, cache=cache, limits=PageLimits(examined=1))
    assert [item.item for item in first.items] == ['root']
    if heading_chars == 40_000:
        assert first.status == 'limit_reached' and first.cursor is None and len(cache) == 0
        # Capacity exhaustion must not disable later, smaller walks.
        smaller = _page(Graph(_star(30)), request, cache=cache)
        assert smaller.status == 'partial' and smaller.cursor and len(cache) == 1
    else:
        assert first.status == 'partial' and first.cursor and len(cache) == 1
        second = _page(graph, request, cache=cache, limits=PageLimits(examined=1))
        assert second.status == 'partial' and len(cache) == 1
        with pytest.raises(CursorRestart) as expired:
            _page(graph, request, cursor=first.cursor, cache=cache)
        assert expired.value.code == 'cursor_expired'
        assert _page(graph, request, cursor=second.cursor, cache=cache).status == 'complete'


def test_changed_links_are_reported_from_the_page_that_sees_them_on(partial):
    graph, request, cache, first = partial
    assert not first.links_changed
    graph.revision += 1
    second = _page(graph, request, cursor=first.cursor, cache=cache)
    graph.revision -= 1
    third = _page(graph, request, cursor=second.cursor, cache=cache)
    assert second.links_changed and third.links_changed


def test_a_scoped_link_keeps_its_exact_target_as_a_required_witness():
    class Scoped(Graph):
        def expand(self, item, kind, phase, resume, *, examine):
            if item == 'root':
                return Expanded((Step(1, Link('cites', 'peer', 'document'), reaches='peer'),), 2)
            return super().expand(item, kind, phase, resume, examine=examine)

    graph = Scoped({'root': ['peer'], 'peer': ['leaf'], 'document': []})
    request, cache = WalkRequest('root', max_depth=2), ContinuationCache()
    first = _page(graph, request, cache=cache, limits=PageLimits(items=2))
    assert [item.item for item in first.items] == ['root', 'peer']
    assert first.items[-1].path == ('root', 'peer'), 'naming the exact target does not traverse it'
    del graph.edges['document']
    graph.revision += 1
    with pytest.raises(CursorRestart) as restart:
        _page(graph, request, cursor=first.cursor, cache=cache)
    assert restart.value.code == 'path_changed'


@pytest.mark.parametrize('when', ['opening', 'closing'])
def test_a_retired_snapshot_reads_the_page_again_and_twice_restarts(partial, when):
    graph, request, cache, first = partial
    opened = []

    @contextmanager
    def flaky(fail):
        opened.append(fail)
        if fail and when == 'opening':
            raise SnapshotRetired()
        yield graph
        if fail and when == 'closing':
            raise SnapshotRetired()

    with pytest.raises(CursorRestart) as busy:
        walk_page(
            request, cursor=first.cursor, open_graph=lambda: flaky(True), epoch='e', generation='g', cache=cache,
            limits=PageLimits(items=20),
        )
    assert busy.value.code == 'retrieval_changed'
    # Neither failed read may consume the cursor or mutate the saved frontier.
    failures = iter([True, False])
    page = walk_page(
        request, cursor=first.cursor, open_graph=lambda: flaky(next(failures)), epoch='e',
        generation='g', cache=cache, limits=PageLimits(items=20),
    )
    assert page.page == 2 and page.status == 'partial' and opened == [True, True, True, False]
    assert [item.item for item in page.items] == graph.edges['root'][19:39]


def test_a_graph_that_stops_making_progress_is_refused():
    class Stuck(Graph):
        def expand(self, item, kind, phase, resume, *, examine):
            return Expanded((), 0, 'same')

    graph = Stuck({'root': ['a']})
    with pytest.raises(RuntimeError, match='no progress'):
        _walk(graph, WalkRequest('root'))


def test_an_item_that_cannot_fit_an_empty_page_is_skipped_without_blocking_later_items():
    class LargeItem(Graph):
        def present(self, reached):
            return {'id': reached.item, 'text': 'x' * (30_000 if reached.item == 'large' else 10)}

    items, pages = _walk(LargeItem({'root': ['large', 'small']}), WalkRequest('root'))
    assert [item.item for item in items] == ['root', 'small']
    assert pages[-1].status == 'complete'
    assert sum(page.skipped.get('oversized', 0) for page in pages) == 1
    assert all(sum(len(json.dumps(item.presentation, ensure_ascii=False)) for item in page.items) <= 24_000
               for page in pages)


def test_an_item_too_large_for_any_page_still_spends_its_visited_place():
    class LargeItem(Graph):
        def present(self, reached):
            return {'id': reached.item, 'text': 'x' * (30_000 if reached.item == 'large' else 10)}

    items, pages = _walk(LargeItem({'root': ['large', 'small', 'later']}), WalkRequest('root'),
                         ceilings=WalkLimits(visited=3, examined=10_000))
    assert [item.item for item in items] == ['root', 'small']
    assert sum(page.skipped.get('oversized', 0) for page in pages) == 1
    assert pages[-1].status == 'limit_reached'


def test_the_attention_list_keeps_the_most_serious_link_problems():
    statuses = {'t0': 'moved', 't1': 'unresolved', 't2': 'moved', 't3': 'changed', 't4': 'moved', 't5': 'gone'}

    class Problems(Graph):
        def attention(self, link):
            return {'status': statuses[link.target], 'target': link.target}

    _items, pages = _walk(Problems({'root': list(statuses)}), WalkRequest('root'))
    assert [problem['status'] for problem in pages[-1].attention] == ['gone', 'changed', 'unresolved', 'moved', 'moved']
    assert pages[-1].attention_total == 6


def test_an_oversized_route_does_not_hide_a_later_route_that_fits():
    class LargeRoute(Graph):
        def present(self, reached):
            long_route = reached.item == 'target' and reached.path[-2] == 'a'
            return {'id': reached.item, 'text': 'x' * (30_000 if long_route else 10)}

    graph = LargeRoute({'root': ['a', 'b'], 'a': ['target'], 'b': ['target']})
    items, pages = _walk(graph, WalkRequest('root', max_depth=2), ceilings=WalkLimits(visited=5))
    assert [item.item for item in items] == ['root', 'a', 'b', 'target']
    assert items[-1].path == ('root', 'b', 'target')
    assert sum(page.skipped.get('oversized', 0) for page in pages) == 1
    assert pages[-1].status == 'complete'


@pytest.mark.parametrize('targets', [25, 60])
def test_concurrent_uses_of_one_cursor_cannot_publish_two_next_pages(targets):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)

    class RacingGraph(Graph):
        racing = False

        def expand(self, *args, **kwargs):
            if self.racing:
                barrier.wait(timeout=10)
            return super().expand(*args, **kwargs)

    graph, request, cache = RacingGraph(_star(targets)), WalkRequest('root'), ContinuationCache()
    first = _page(graph, request, cache=cache)
    graph.racing = True
    with ThreadPoolExecutor(max_workers=2) as workers:
        jobs = [workers.submit(_page, graph, request, cursor=first.cursor, cache=cache) for _ in range(2)]
        results, refusals = [], []
        for job in jobs:
            try:
                results.append(job.result(timeout=15))
            except CursorRestart as exc:
                refusals.append(exc.code)
    assert len(results) == 1 and len(refusals) == 1
    assert refusals[0] in ('cursor_stale', 'cursor_expired')
    assert results[0].page == 2


def test_failed_older_request_cannot_discard_a_newer_continuation(partial):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    graph, request, cache, first = partial
    entered, release = Event(), Event()

    class Unavailable(Graph):
        def root(self, spec):
            entered.set()
            assert release.wait(10)
            raise WalkRootError('stale_id', 'the earlier snapshot cannot use this root')

    with ThreadPoolExecutor(max_workers=1) as workers:
        failed = workers.submit(_page, Unavailable(graph.edges), request, cursor=first.cursor, cache=cache)
        try:
            assert entered.wait(10)
            second = _page(graph, request, cursor=first.cursor, cache=cache)
        finally:
            release.set()
        with pytest.raises(CursorRestart) as restart:
            failed.result(timeout=10)
        assert restart.value.code == 'path_changed'
    third = _page(graph, request, cursor=second.cursor, cache=cache)
    assert third.page == 3 and third.items


@pytest.mark.parametrize('slow', ['root', 'availability', 'expansion', 'presentation'])
def test_a_page_ends_when_its_time_runs_out(slow):
    now = [0.0]

    class Slow(Graph):
        roots_read = 0

        def root(self, spec):
            self.roots_read += 1
            if (slow == 'root' and self.roots_read == 1) or (slow == 'availability' and self.roots_read > 1):
                now[0] += 28.0
            return super().root(spec)

        def expand(self, *args, **kwargs):
            if slow == 'expansion':
                now[0] += 28.0
            return super().expand(*args, **kwargs)

        def present(self, reached):
            if slow == 'presentation':
                now[0] += 10.0
            return super().present(reached)

    graph, request, cache = Slow(_star(10)), WalkRequest('root'), ContinuationCache()
    first = _page(graph, request, cache=cache, clock=lambda: now[0])
    assert first.status == 'partial' and first.cursor
    assert len(first.items) == (0 if slow == 'root' else 2 if slow == 'presentation' else 1)
    # Stopping mid-batch must leave the remaining results available.
    items, cursor = list(first.items), first.cursor
    while cursor is not None:
        page = _page(Graph(graph.edges), request, cursor=cursor, cache=cache)
        items.extend(page.items)
        cursor = page.cursor
    assert [item.item for item in items] == ['root', *graph.edges['root']]


@pytest.mark.parametrize('targets', [25, 60])
def test_rejected_response_does_not_consume_the_cursor(targets):
    graph, request, cache = Graph(_star(targets)), WalkRequest('root'), ContinuationCache()
    first = _page(graph, request, cache=cache)

    def refuse(_page):
        raise ValueError('the response does not fit')

    with pytest.raises(ValueError, match='does not fit'):
        _page(graph, request, cursor=first.cursor, cache=cache, validate_page=refuse)
    second = _page(graph, request, cursor=first.cursor, cache=cache)
    assert second.page == 2
    assert [item.item for item in second.items] == graph.edges['root'][19:39]
    assert second.status == ('complete' if targets == 25 else 'partial')


def test_an_oversized_continuation_keeps_its_results_and_consumes_only_an_accepted_response():
    class LargePosition(Graph):
        def expand(self, item, kind, phase, resume, *, examine):
            return Expanded((Step(1, Link('points_to', item, 'next')),), 1, 'x' * 100_000)

    request, cache = WalkRequest('root'), ContinuationCache(max_bytes=64 << 10)
    first = _page(Graph(_star(60)), request, cache=cache)
    graph = LargePosition({'root': ['next']})

    def refuse(page):
        assert page.status == 'limit_reached' and page.cursor is None
        assert [item.item for item in page.items] == ['next']
        raise ValueError('the response does not fit')

    with pytest.raises(ValueError, match='does not fit'):
        _page(graph, request, cursor=first.cursor, cache=cache,
              limits=PageLimits(examined=1), validate_page=refuse)
    page = _page(graph, request, cursor=first.cursor, cache=cache, limits=PageLimits(examined=1))
    assert page.status == 'limit_reached' and page.cursor is None
    assert page.page == 2 and [item.item for item in page.items] == ['next'] and len(cache) == 0
    with pytest.raises(CursorRestart) as expired:
        _page(graph, request, cursor=first.cursor, cache=cache)
    assert expired.value.code == 'cursor_expired'
