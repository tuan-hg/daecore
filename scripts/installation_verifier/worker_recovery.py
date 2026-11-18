"""A promoted service that loses its model workers recovers them on the next search.

On an accelerated lane, after the candidate is promoted and resident, the
verifier ends the sandbox daemon's model-worker processes from outside, as a
crash would, then runs one search with no retry. Its text was never searched
before, so neither the query-vector cache nor the rerank score cache can answer
it: the query embedder and the reranker must both run on the new workers. That
search must be fully ranked and find the seeded content, and health must show
both models serving again on the configured provider from a newer worker
generation, with no standing failure or open recovery. A CPU fallback answering
instead would leave the configured provider's last success on the old
generation, so it cannot pass. Repeating the search from before the kill must
then return the same results in the same order.

This proves recovery from worker loss between calls. It does not reproduce a
live worker whose device context broke during a call.
"""
from __future__ import annotations

from pathlib import Path

from installation_verifier import runner, sandbox
from installation_verifier.profiles import WORKER_RECOVERY_SCENARIO as SCENARIO

QUERY = 'zarvintel quorum drift replicas'
# No other step sends this text, so no cache holds its vector or rerank scores.
FRESH_QUERY = 'marbeck coefficient shard imbalance'
FRESH_TOKEN = 'marbeck'
# The two statuses of a search whose whole candidate head the reranker scored.
FULLY_RANKED = frozenset({'confident', 'low_confidence_best_available'})
ROUTES = (('embedder', 'query_embedding'), ('reranker', 'reranking'))
_WORKER_LIBRARY = 'onnxruntime'
_EXIT_TIMEOUT_SEC = 15.0


def search_result(payload: dict | None) -> tuple[str | None, list[str], list[str]]:
    """A search reply's selection status, item references in order, and notice codes."""
    if not isinstance(payload, dict):
        return None, [], []
    items = payload.get('items') if isinstance(payload.get('items'), list) else []
    notices = payload.get('notices') if isinstance(payload.get('notices'), list) else []
    selection = payload.get('selection') if isinstance(payload.get('selection'), dict) else {}
    return (selection.get('status') if isinstance(selection.get('status'), str) else None,
            [str(item.get('reference')) for item in items if isinstance(item, dict)],
            [str(notice.get('code')) for notice in notices if isinstance(notice, dict)])


def _mentions(payload: dict | None, token: str) -> bool:
    items = payload.get('items') if isinstance(payload, dict) and isinstance(payload.get('items'), list) else []
    return any(isinstance(item, dict) and token in str(item.get('excerpt') or '').casefold() for item in items)


def _degraded(notices: list[str]) -> list[str]:
    return [code for code in notices if code == 'corpus_embedder_unavailable' or 'rerank' in code]


def route_evidence(status: dict | None) -> dict[str, dict]:
    """Each judged route's configured provider, state, recovery and latest outcomes, from ``status --json``."""
    models = ((status or {}).get('daemon') or {}).get('models') or {}
    evidence = {}
    for group, route in ROUTES:
        entry = models.get(group) if isinstance(models.get(group), dict) else {}
        outcomes = ((entry.get('outcomes') or {}).get(route)) or {}
        evidence[route] = {
            'configured': (entry.get('configured_routes') or {}).get(route),
            'state': entry.get('state'),
            'recovery': entry.get('recovery'),
            'success': outcomes.get('success'),
            'failure': outcomes.get('failure'),
        }
    return evidence


def _generation(outcome) -> int | None:
    session = outcome.get('session') if isinstance(outcome, dict) else None
    value = session.get('worker_generation') if isinstance(session, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def recovery_problems(before_status, after_status, before_search, judged_search, repeated_search) -> list[str]:
    """Why the searches after the kill do not prove a full recovery, or nothing.

    ``after_status`` is read right after the judged search, so the newer
    generations it shows come from that search's own inference.
    """
    problems = []
    before_rank, before_items, _ = search_result(before_search)
    judged_rank, judged_items, judged_notices = search_result(judged_search)
    repeated_rank, repeated_items, repeated_notices = search_result(repeated_search)
    if not before_items or before_rank not in FULLY_RANKED:
        problems.append(f'the search before the kill was not fully ranked: {before_rank}, '
                        f'{len(before_items)} results')
    if judged_rank not in FULLY_RANKED:
        problems.append(f'the first search after the kill was not fully ranked: {judged_rank}')
    if not judged_items or not _mentions(judged_search, FRESH_TOKEN):
        problems.append(f'the first search after the kill did not find the seeded {FRESH_TOKEN} content')
    for label, notices in (('first search after the kill', judged_notices), ('repeated search', repeated_notices)):
        if degraded := _degraded(notices):
            problems.append(f'the {label} was degraded: {", ".join(degraded)}')
    if repeated_items != before_items:
        problems.append('the repeated search returned different results or order')
    if repeated_rank != before_rank:
        problems.append(f'the repeated search changed ranking status from {before_rank} to {repeated_rank}')
    before, after = route_evidence(before_status), route_evidence(after_status)
    for route, now in after.items():
        configured, earlier = now['configured'], _generation(before[route]['success'])
        success = now['success'] if isinstance(now['success'], dict) else {}
        if earlier is None:
            problems.append(f'{route} had no worker success before the kill')
        if success.get('provider') != configured:
            problems.append(f'{route} last served on {success.get("provider")}, not the configured {configured}')
        if earlier is not None and (_generation(success) or 0) <= earlier:
            problems.append(f'{route} has not served from a newer worker generation')
        failure = now['failure'] if isinstance(now['failure'], dict) else {}
        if failure.get('provider') == configured:
            problems.append(f'{route} still holds a failure on {configured}: {failure.get("code")}')
        if now['recovery'] is not None or now['state'] != 'ready':
            problems.append(f'{route} is {now["state"]} with recovery {now["recovery"]}')
    return problems


def model_worker_trees(box: sandbox.Sandbox) -> list[list]:
    """The sandbox daemon's model-worker process trees, each root first.

    Only children of the daemon this sandbox's pidfile and health identify,
    whose executable lies inside the sandbox and whose process tree has the
    model runtime loaded, are model workers. Anything that cannot be read is
    refused rather than guessed, so nothing outside the sandbox is touched.
    """
    import psutil  # noqa: PLC0415

    identity = sandbox.owned_daemon_health(box)
    if identity is None:
        raise RuntimeError('the sandbox daemon is not identified by its pidfile and health')
    root = box.root.resolve()

    def inside(process) -> bool:
        # A console host or other system helper is never a model worker.
        return Path(process.exe()).resolve().is_relative_to(root)

    trees = []
    for child in psutil.Process(identity['pid']).children(recursive=False):
        if not inside(child):
            continue
        # A virtual environment's interpreter can be a launcher with the real worker beneath it.
        tree = [child, *(process for process in child.children(recursive=True) if inside(process))]
        if any(_WORKER_LIBRARY in Path(mapped.path).name.lower()
               for process in tree for mapped in process.memory_maps(grouped=True)):
            trees.append(tree)
    return trees


def _end(trees: list[list]) -> dict:
    import psutil  # noqa: PLC0415

    processes = [process for tree in trees for process in tree]
    for process in processes:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    _gone, alive = psutil.wait_procs(processes, timeout=_EXIT_TIMEOUT_SEC)
    return {'ended_pids': sorted(process.pid for process in processes), 'still_alive': [p.pid for p in alive]}


def exercise(drive) -> bool:
    """Search, end the model workers, search fresh text, repeat the first search, and judge the recovery."""
    first = drive.run('search', QUERY, '--json', timeout=180)
    status_before = drive.run('status', '--json', timeout=120)
    evidence: dict[str, object] = {}
    problems: list[str] = []
    after = status_after = repeated = None
    try:
        trees = model_worker_trees(drive.box)
    except (OSError, RuntimeError, ValueError) as exc:
        trees, problems = [], [f'the model workers could not be identified: {exc}']
    if not problems and not trees:
        problems.append('the resident daemon had no model worker to end')
    if not problems:
        ended = _end(trees)
        evidence['workers'] = {'trees': len(trees), **ended}
        if ended['still_alive']:
            problems.append(f'model worker processes survived: {ended["still_alive"]}')
    if not problems:
        # The judged call: the first search after the loss, with no verifier retry.
        after = drive.run('search', FRESH_QUERY, '--json', timeout=180)
        status_after = drive.run('status', '--json', timeout=120)
        repeated = drive.run('search', QUERY, '--json', timeout=180)
        problems = recovery_problems(runner.json_object(status_before), runner.json_object(status_after),
                                     runner.json_object(first), runner.json_object(after),
                                     runner.json_object(repeated))
    for outcome in (first, status_before, after, status_after, repeated):
        if problems and outcome is not None:
            drive.retain_for_diagnosis(outcome)
    return runner.check(
        drive, SCENARIO, not problems,
        passed='after its model workers ended, the next search ran fully ranked on new workers '
               'on the configured provider, and the earlier search returned the same results',
        failed='the service did not recover its model workers with full results',
        data={**evidence, 'problems': problems,
              'routes_after': route_evidence(runner.json_object(status_after)) if status_after else None},
    )


__all__ = ['FRESH_QUERY', 'FRESH_TOKEN', 'FULLY_RANKED', 'QUERY', 'SCENARIO', 'exercise', 'model_worker_trees',
           'recovery_problems', 'route_evidence']
