"""Crash drills over the durable boundaries of generational index publication.

A build installs a new index by writing a whole generation file beside the
served one and then rewriting a tiny pointer. Every durability claim that
scheme makes — the pointer is never torn, serving never breaks, a rebuild
always heals — is a claim about what a machine looks like after it stops in the
middle. Fault-injection tests cannot make that claim: they raise an exception
and the interpreter still unwinds, closes files and flushes buffers, so what
they observe is an orderly abort.

These drills kill the builder outright. Each one arms one named crashpoint
(``daecore.testing.crashpoints``), runs a real build in a child process, and
that child dies inside ``commit_generation`` or ``prune_generations`` via
``os._exit`` — no unwinding, no ``finally``, no flush, and no release of
anything the process held except what the OS reclaims. The parent then reads
the wreckage with tools that do not belong to the code under test: the pointer
is parsed as raw bytes, generation files are listed from the directory, and
the index is opened through the ordinary reader.

Every drill checks the same four invariants at its boundary, because these are
what an operator experiences after a power cut:

  1. the pointer is either the old generation or the new one, never a torn or
     partial file, and it never names a generation that is not on disk;
  2. a reader can still open and query the served index;
  3. a subsequent ordinary build completes and serves a valid index — which
     also proves the crashed process left no wedged generation lease;
  4. the candidate and quarantine debris left behind does not make that next
     build refuse.

Cost control: model inputs and embeddings are controlled, the corpus is three
small documents, and one published home is copied per drill. Real encryption,
publication, abrupt process death and recovery remain under test.

Isolation: every child runs with ``DAECORE_HOME``,
``DAECORE_MODELS_HOME`` and the platform control-plane roots redirected under
the session temp directory, and with every other ``DAECORE_*`` variable
stripped from its environment, so no drill can observe or touch a real
installation. Encryption uses the explicitly permitted deterministic test key.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

import pytest

from daecore.storage.index import connections
from daecore.storage.index.pointer import (
    GenerationActivationError,
    read_pointer,
    resolve_index_path,
)
from tests._helpers.processes import PROCESS_START
from tests.e2e._drill_harness import assert_crashed, describe

pytestmark = pytest.mark.e2e

_SRC = str(Path(__file__).resolve().parents[2] / 'src')

# Read off disk rather than imported from the module under test: a drill that
# borrowed the producer's own path helpers could not tell a renamed artifact
# from a correct one.
_POINTER_SUFFIX = '.pointer.json'
_ACTIVATION_SUFFIX = '.generations-activated.json'
_GENERATION_INFIX = '.gen-'

# Enough repetitions to expose an accumulating flip defect, few enough to keep
# the drill inside a normal end-to-end budget (one child build each).
_KILL_LOOP_ITERATIONS = 10

# One published generation, through the same build core `absorb` and `refresh`
# both call. Argument: the workspace root. Everything host-dependent is pinned
# so the only variable between runs is which crashpoint is armed.
_PUBLISH_ONE_GENERATION = textwrap.dedent(
    """
    import os
    import sys
    from pathlib import Path

    import numpy as np
    import pytest

    from daecore.config import load_config
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import (
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES,
        INTERNAL_OPERATION_TYPES,
    )
    from daecore.operations.runtime import operation_scope
    from daecore.retrieval import embedders, rebuild
    from daecore.retrieval.build import residency as build_residency
    from tests._helpers.memory_capacity import roomy_build_memory
    from daecore.workspace.registry import (
        Registry,
        WorkspaceEntry,
        load_registry,
    )
    from tests._helpers.workspace_registry import save_registry
    from daecore.workspace.filesystem import root_identity

    repo = Path(sys.argv[1])

    # The residency gate probes live VRAM/RAM and would otherwise decide
    # differently on every host; a fixed roomy reading keeps the build shape
    # identical between the seed run and every drill run.
    build_residency.capture_build_memory = roomy_build_memory


    class _ConstantEmbedder:
        # Real vector plumbing, no model: these drills measure durability, and
        # a genuine embedder would dominate their runtime without changing a
        # single publication step.

        def embed(self, texts, batch_size=None, parallel=None):
            return [np.ones(768, dtype=np.float32) for _ in texts]

        def close(self):
            # No native allocation: only the real build's lifetime is exercised.
            pass


    embedders.make_embedder = lambda *_a, **_k: _ConstantEmbedder()
    from tests._helpers.build_contract import install_controlled_embedder_assets

    install_controlled_embedder_assets(Path(os.environ['DAECORE_MODELS_HOME']), pytest.MonkeyPatch())

    entry = WorkspaceEntry(
        workspace_id='ws-drill',
        display_name='drill',
        root_path=str(repo),
        root_identity=root_identity(repo),
        added_at='2026-01-01T00:00:00Z',
    )
    # A drill clones the home and may clone its corpus into a different
    # directory. Bind the isolated fixture to that directory explicitly;
    # copying bytes is not a production proof of filesystem identity.
    save_registry(Registry(workspaces=(entry,)))

    # The configuration authority pairs the registration with its stanza;
    # the drill's declared source lives there, not in a repo-local file.
    from daecore.paths import home

    (home() / 'daecore.toml').write_text(
        'schema_version = 2\\n\\n'
        '[workspace."ws-drill"]\\n\\n'
        '[[workspace."ws-drill".sources]]\\n'
        'name = "docs"\\n'
        'path = "docs"\\n'
        'files = ["*.md"]\\n',
        encoding='utf-8',
    )
    config = load_config()

    # Provision the home's key material BEFORE anything opens a database,
    # mirroring the production install flow. Without this, a mid-build store
    # bootstrap can mint a sealed key AFTER the index key was resolved through
    # a weaker tier, leaving one home encrypted under two different keys.
    with operation_scope(
        INTERNAL_OPERATION_TYPES['key-material-provision'],
        initiator=Initiator.INTERNAL,
    ):
        from daecore.security import key_material
        key_material.bootstrap_master()

    if len(sys.argv) > 2:
        from daecore.cli.entry import main

        sys.argv = ['daecore', 'refresh', '--all']
        try:
            main()
        except SystemExit as done:
            if done.code:
                raise
        print('PUBLISHED', flush=True)
        raise SystemExit(0)

    with operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['projection-outbox'],
        initiator=Initiator.SCHEDULER,
    ):
        result = rebuild.build_global_index(config, load_registry())

    incomplete = result.get('publication_incomplete')
    if incomplete:
        print('PUBLICATION-INCOMPLETE ' + str(incomplete), flush=True)
        raise SystemExit(3)
    print('PUBLISHED chunks=' + str(result.get('chunk_count')), flush=True)
    """
)

_CORPUS = {
    'pointer.md': (
        '# Pointer publication\n\n'
        'A generation is installed by rewriting a small pointer file, so the '
        'visible result of an interrupted install is either the previous '
        'generation or the next one.\n'
    ),
    'recovery.md': (
        '# Recovery\n\n'
        'A rebuild after an interrupted install allocates a fresh generation '
        'and heals the installation without ever serving a stale file.\n'
    ),
    'reader.md': (
        '# Readers\n\n'
        'A reader resolves the pointer and opens the generation it names, so '
        'serving continues across an install that never finished.\n'
    ),
}


@dataclass(frozen=True)
class DrillSession:
    """Session-shared, expensive-to-build inputs for every drill."""

    repo: Path
    models_home: Path
    control_home: Path
    seed_home: Path


# --- child driver -----------------------------------------------------------

def _run_build(
    home: Path,
    session: DrillSession,
    *,
    crash_at: str | None = None,
    timeout: float = 600.0,
    refresh: bool = False,
) -> subprocess.CompletedProcess:
    """Publish one generation into *home* in a child, optionally armed to die."""
    # Start from a DAECORE-free environment: an operator variable inherited
    # from the developer's shell (a pinned index path, a classifier bundle, an
    # encryption opt-in) would silently change what the drill exercises.
    env = {k: v for k, v in os.environ.items() if not k.startswith('DAECORE_')}
    env['DAECORE_TEST_LAUNCH'] = os.environ['DAECORE_TEST_LAUNCH']
    env['PYTHONPATH'] = os.pathsep.join(
        value for value in (_SRC, env.get('PYTHONPATH')) if value
    )
    # Encryption is mandatory; the drill deliberately authorizes the
    # machine-derived key tier so the child never depends on a host TPM or
    # OS keychain (the deterministic analog of the retired plaintext opt-out).
    env['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = '1'
    # The seed build runs from a session fixture, before the suite's per-test
    # fixture turns the keyring database off, so the child turns it off itself.
    # Otherwise it writes to the real OS keychain; on a hosted Mac that call
    # blocked until the drill's wait ran out.
    env['PYTHON_KEYRING_BACKEND'] = 'keyring.backends.null.Keyring'
    env['DAECORE_HOME'] = str(home)
    env['DAECORE_MODELS_HOME'] = str(session.models_home)
    # The lifecycle/operation control plane lives outside DAECORE_HOME by
    # design, so it needs its own redirect or a drill would write user-wide
    # state.
    if os.name == 'nt':
        env['LOCALAPPDATA'] = str(session.control_home / 'local-app-data')
    else:
        env.pop('XDG_RUNTIME_DIR', None)
        env['XDG_STATE_HOME'] = str(session.control_home / 'xdg-state')
    if crash_at is not None:
        env['DAECORE_CRASHPOINT'] = f'drill:{crash_at}'
    # A child that hangs prints every thread's stack and exits before this wait ends, so the failure
    # shows where it stopped instead of a timeout.
    watchdog = f'import faulthandler\nfaulthandler.dump_traceback_later({timeout - 30:.0f}, exit=True)\n'
    return subprocess.run(
        [sys.executable, '-c', PROCESS_START + watchdog + _PUBLISH_ONE_GENERATION, str(session.repo),
         *(['refresh'] if refresh else [])],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _assert_published(done: subprocess.CompletedProcess) -> None:
    assert done.returncode == 0, describe(done)
    assert 'PUBLISHED' in done.stdout, describe(done)


# --- on-disk observation ----------------------------------------------------

def _pointer_payload(base: Path) -> dict | None:
    """Parse the pointer FILE; ``None`` when no pointer exists.

    Torn content fails here, which is the point: the file is read as bytes and
    decoded independently of the writer, so a partial write cannot be laundered
    through the producer's own tolerant reader.
    """
    pointer = base.with_name(base.name + _POINTER_SUFFIX)
    if not pointer.exists():
        return None
    raw = pointer.read_bytes()
    assert raw, f'{pointer.name} exists but is empty — a torn pointer'
    try:
        payload = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as exc:
        raise AssertionError(f'torn pointer {raw!r}: {exc}') from exc
    assert isinstance(payload, dict), f'pointer is not an object: {payload!r}'
    assert 'generation' in payload and 'filename' in payload, (
        f'pointer is missing its identifying fields: {payload!r}'
    )
    named = base.with_name(str(payload['filename']))
    assert named.exists(), (
        f'pointer names a generation that is not on disk: {named.name}'
    )
    return payload


def _pointer_generation(base: Path) -> int | None:
    payload = _pointer_payload(base)
    return None if payload is None else int(payload['generation'])


def _generations_on_disk(base: Path) -> set[int]:
    prefix = base.name + _GENERATION_INFIX
    found = set()
    for candidate in base.parent.glob(prefix + '*'):
        tail = candidate.name[len(prefix):]
        if tail.isdigit():
            found.add(int(tail))
    return found


def _query_served_index(base: Path) -> int:
    """Open and query through the ordinary reader; returns the corpus rows."""
    conn = connections.open_db(base)
    try:
        return conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE memory_id IS NULL"
        ).fetchone()[0]
    finally:
        conn.close()


def _assert_serving_survived(base: Path, *, expected_generation: int) -> None:
    """Invariants 1 and 2: an intact pointer and a queryable index."""
    assert _pointer_generation(base) == expected_generation
    assert _query_served_index(base) > 0, (
        'the served index answered no corpus rows after the crash'
    )


# --- session fixtures -------------------------------------------------------

@pytest.fixture(scope='session')
def drill_session(tmp_path_factory: pytest.TempPathFactory) -> DrillSession:
    """Publish one encrypted home and share its controlled model inputs."""
    root = tmp_path_factory.mktemp('crash-drills')
    repo = root / 'repo'
    docs = repo / 'docs'
    docs.mkdir(parents=True)
    for name, body in _CORPUS.items():
        (docs / name).write_text(body, encoding='utf-8')
    session = DrillSession(
        repo=repo,
        models_home=root / 'models',
        control_home=root / 'control',
        seed_home=root / 'seed-home',
    )
    session.seed_home.mkdir()

    published = _run_build(session.seed_home, session)
    _assert_published(published)
    base = session.seed_home / 'index.db'
    assert _pointer_generation(base) == 1, (
        f'the seed home must serve exactly generation 1: {describe(published)}'
    )
    return session


@pytest.fixture
def served_home(
    tmp_path: Path,
    drill_session: DrillSession,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """A private copy of the published home, already serving generation 1."""
    home = tmp_path / 'home'
    shutil.copytree(drill_session.seed_home, home)
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(drill_session.models_home))
    return home


@pytest.fixture
def unbuilt_home(
    tmp_path: Path,
    drill_session: DrillSession,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """An empty home: the first-ever install, before any pointer exists."""
    home = tmp_path / 'fresh-home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(drill_session.models_home))
    return home


# --- drills -----------------------------------------------------------------


@pytest.mark.parametrize(
    'boundary',
    (
        'build-pre-manifest',
        'ledger-file-before-commit',
        'search-text-catalog-committed',
        'ledger-file-committed',
        'build-corpus-complete',
        'build-memory-projection-committed',
        'build-finalized',
        'generation-verified-pre-marker',
    ),
)
def test_kernel_crash_keeps_the_old_generation_and_next_build_recovers(
    boundary: str,
    served_home: Path,
    drill_session: DrillSession,
) -> None:
    """Process death during candidate work never exposes the candidate."""
    # Force at least one vector miss so the embed checkpoint is reachable on a
    # home whose serving generation would otherwise satisfy every vector.
    local_repo = served_home.parent / 'repo'
    shutil.copytree(drill_session.repo, local_repo)
    local_session = DrillSession(
        repo=local_repo,
        models_home=drill_session.models_home,
        control_home=drill_session.control_home,
        seed_home=drill_session.seed_home,
    )
    source = local_repo / 'docs' / next(iter(_CORPUS))
    original = source.read_text(encoding='utf-8')
    source.write_text(original + '\nA durability-drill revision.\n', encoding='utf-8')
    crashed = _run_build(served_home, local_session, crash_at=boundary, refresh=True)
    assert_crashed(crashed, boundary)
    _assert_serving_survived(served_home / 'index.db', expected_generation=1)

    recovered = _run_build(served_home, local_session, refresh=True)
    _assert_published(recovered)
    assert (_pointer_generation(served_home / 'index.db') or 0) > 1


@pytest.mark.parametrize(
    'boundary',
    ('ledger-publication-switched',),
)
def test_post_flip_crash_keeps_the_new_generation_and_completion_is_resumable(
    boundary: str,
    served_home: Path,
    drill_session: DrillSession,
) -> None:
    """Once the pointer moves, recovery completes forward without rollback."""
    crashed = _run_build(served_home, drill_session, crash_at=boundary, refresh=True)
    assert_crashed(crashed, boundary)
    assert (_pointer_generation(served_home / 'index.db') or 0) > 1
    assert _query_served_index(served_home / 'index.db') > 0

    recovered = _run_build(served_home, drill_session, refresh=True)
    _assert_published(recovered)
    assert _query_served_index(served_home / 'index.db') > 0

@pytest.fixture
def stranded_home(unbuilt_home: Path, drill_session: DrillSession) -> Path:
    """A first install killed between the activation marker and the pointer."""
    crashed = _run_build(
        unbuilt_home, drill_session, crash_at='activation-marker-published',
    )
    assert_crashed(crashed, 'activation-marker-published')
    return unbuilt_home


def test_crash_after_the_activation_marker_refuses_a_legacy_fallback(
    stranded_home: Path,
) -> None:
    """The first install dies between the marker and the pointer: fail closed.

    Behavior under drill: the irreversible activation marker is published
    before the pointer, so a machine that stops in that window has a marker and
    no pointer. Reads must refuse outright rather than resolve to the
    pre-generations ``index.db``.

    Why the window matters: before generations existed, the index lived at the
    bare path. If a crash here let resolution fall back to that path, an
    installation whose real content is in a generation file would silently
    serve a stale database — the exact silent-staleness class the marker was
    introduced to close. The drill plants such a file after the crash, since
    the invariant is about how the resolver treats the state, not about how the
    state arose.

    Defect it catches: publishing the marker after the pointer, or not at all.
    Why a suite without it misses that: with a pointer present every resolution
    succeeds regardless of the marker, so only a crash inside this window can
    tell the two orderings apart.
    Killing mutation: delete the ``_write_activation_marker(base)`` call from
    ``commit_generation``. Verified — the durability assertion fails first, and
    with it relaxed the behavioural claim fails too: ``read_pointer`` answers
    ``None`` instead of refusing, so the first ``pytest.raises`` reports DID
    NOT RAISE and the planted legacy database becomes servable.
    """
    base = stranded_home / 'index.db'

    marker = base.with_name(base.name + _ACTIVATION_SUFFIX)
    assert marker.exists(), 'the activation marker must already be durable'
    assert _pointer_payload(base) is None, 'no pointer may have been installed'

    # A pre-generations installation would have left exactly this file behind.
    sqlite3.connect(str(base)).close()
    with pytest.raises(GenerationActivationError):
        read_pointer(base)
    with pytest.raises(GenerationActivationError):
        resolve_index_path(base)


def test_rebuild_heals_an_installation_stranded_before_the_pointer(
    stranded_home: Path, drill_session: DrillSession,
) -> None:
    """A full rebuild must be able to publish out of the fail-closed state.

    Behavior under drill: failing closed protects readers, but it must not be
    terminal — the whole point of allocating past the highest generation ever
    seen is that a rebuild can install a verified pointer over the wreckage.
    The operator remedy the CLI prints for this failure (`refresh --all` ->
    build_global_index) resolves the serving path before allocating; that read
    guards the activation error and substitutes the bare base, so the rebuild
    proceeds and heals the pointer.

    Defect it catches: a build entry point that dies on the same fail-closed
    read it is the remedy for. A first cutover killed in that window would
    leave an installation that refuses every read AND a rebuild that refuses
    to run, with no documented way out.
    Why a suite without it misses that: the allocation path does heal this
    state and is unit-tested doing so, so the gap only appears when a whole
    build runs against a home in that condition.
    Killing mutation: drop the ``except GenerationActivationError`` guard on
    the serving-path resolution in ``global_build.resolve_rebuild_source`` — the child
    build dies with that error instead of publishing, and the healed-pointer
    assertions fail.
    """
    base = stranded_home / 'index.db'

    recovered = _run_build(stranded_home, drill_session)
    _assert_published(recovered)
    assert _pointer_generation(base) is not None
    assert _query_served_index(base) > 0


def test_crash_at_the_marker_on_an_established_install_keeps_serving(
    served_home: Path, drill_session: DrillSession,
) -> None:
    """The same boundary, once the marker is already durable: nothing is lost.

    Behavior under drill: the marker is written once and never rewritten, so on
    every build after the first this boundary sits between an unchanged marker
    and the pointer. A crash here must be a non-event — the live pointer still
    names the previous generation, serving continues, and a rebuild publishes
    over the abandoned candidate.

    This is also what bounds the defect above: the unrecoverable case is the
    first cutover specifically, not a crash in this window generally.

    Defect it catches: installing the pointer before the irreversible marker.
    That ordering is what makes a crash anywhere in this window fail closed
    rather than resolve to a stale legacy file, and it is asserted here from
    the far side — at this boundary the pointer must still be the OLD one.
    Why a suite without it misses that: both orderings publish the same two
    files and end in the same state, so only an interruption between them can
    tell which came first.
    Killing mutation: swap the two publications in ``commit_generation`` so the
    pointer is installed before ``_write_activation_marker``. The crash then
    finds the pointer already advanced to generation 2 and the
    serving-generation assertion fails. The first-cutover drill above catches
    the same swap from the other side: it would find a pointer where it asserts
    none can exist.
    """
    base = served_home / 'index.db'

    crashed = _run_build(
        served_home, drill_session, crash_at='activation-marker-published',
    )
    assert_crashed(crashed, 'activation-marker-published')

    _assert_serving_survived(base, expected_generation=1)
    assert 2 in _generations_on_disk(base), (
        'the abandoned candidate should still be on disk after the crash'
    )

    recovered = _run_build(served_home, drill_session)
    _assert_published(recovered)
    served = _pointer_generation(base)
    assert served is not None and served > 1
    assert _query_served_index(base) > 0


def test_crash_while_the_pointer_write_is_open_leaves_the_old_pointer_whole(
    served_home: Path, drill_session: DrillSession,
) -> None:
    """The publisher dies with the pointer write open: nothing is half-written.

    Behavior under drill: the new pointer is staged into a scratch file that
    the live pointer's readers never see, so a crash between opening that file
    and writing its bytes leaves the served pointer untouched and byte-for-byte
    complete. Generation 1 keeps serving; the unserved candidate and the empty
    scratch file are inert debris; the next build publishes over them.

    This is the drill that distinguishes staging from overwriting, and it is
    the only one that can: an in-place write is observable solely while the
    handle is open and truncated. Verified — with the pointer staged in place,
    the crash-at-the-flip and crash-before-the-prune drills both still pass,
    because by then the bytes are whole again.

    Defect it catches: writing the pointer in place. Why a suite without it
    misses that: an in-place write that completes is indistinguishable from an
    atomic install, so only an interruption inside the write window exposes it.
    Killing mutation: stage into the live pointer by setting
    ``tmp = pp`` in ``commit_generation``. ``O_TRUNC`` then empties the served
    pointer and the crash leaves it zero-length, so the torn-pointer check
    fails on empty bytes.
    """
    base = served_home / 'index.db'

    crashed = _run_build(
        served_home, drill_session, crash_at='pointer-stage-open',
    )
    assert_crashed(crashed, 'pointer-stage-open')

    _assert_serving_survived(base, expected_generation=1)
    assert 2 in _generations_on_disk(base), (
        'the unserved candidate should still be on disk after the crash'
    )

    recovered = _run_build(served_home, drill_session)
    _assert_published(recovered)
    served = _pointer_generation(base)
    assert served is not None and served > 1, 'the rebuild must advance serving'
    assert _query_served_index(base) > 0


def test_crash_after_the_pointer_is_durable_but_before_the_flip(
    served_home: Path, drill_session: DrillSession,
) -> None:
    """The next pointer is on stable storage but was never installed.

    Behavior under drill: the staged pointer is flushed before the rename, so
    a crash in the window between them leaves a fully durable copy of the NEXT
    pointer beside a live pointer that still names the PREVIOUS generation.
    Serving must follow the live pointer, not the staged bytes.

    Defect it catches: installing the pointer before its bytes are durable, and
    resolution that treats a staged file as a candidate pointer. Why a suite
    without it misses that: outside this window the staged file never coexists
    with a different live pointer, so nothing else can tell them apart.
    Killing mutation: issue the rename inside the staging block, ahead of the
    ``os.fsync`` — the pointer is then installed while its bytes may never have
    reached disk, the crash finds it already advanced to generation 2, and the
    serving-generation assertion fails. A resolver that globbed for
    pointer-shaped files is caught by the second assertion instead: it would
    hand the reader a JSON file to open as a database.
    """
    base = served_home / 'index.db'

    crashed = _run_build(
        served_home, drill_session, crash_at='pointer-tmp-fsynced',
    )
    assert_crashed(crashed, 'pointer-tmp-fsynced')

    staged = [path for path in (served_home / 'work').glob('atomic-file-*.tmp')
              if json.loads(path.read_bytes()).get('generation') == 2]
    assert staged, 'the staged pointer should have survived the crash'
    _assert_serving_survived(base, expected_generation=1)

    recovered = _run_build(served_home, drill_session)
    _assert_published(recovered)
    served = _pointer_generation(base)
    assert served is not None and served > 1
    assert _query_served_index(base) > 0


def test_crash_between_the_flip_and_its_readback_serves_the_new_generation(
    served_home: Path, drill_session: DrillSession,
) -> None:
    """The flip landed but the publisher never returned: the new one serves.

    Behavior under drill: the rename is the commit point. A crash immediately
    after it — before the readback that confirms the installed bytes, before
    the receipt is cleared, before publication is attested — must still leave a
    whole pointer naming a generation that verifies and answers queries. The
    previous generation must survive too, since nothing pruned it and it is the
    one-cycle rollback artifact.

    Defect it catches: a build that writes over the generation it is serving,
    or one whose flip leaves the reader with nothing usable. Why a suite
    without it misses that: a build that runs to completion tidies up behind
    itself, so only a crash at the commit point shows what the flip alone
    guarantees.
    Killing mutation: allocate from ``ptr.generation`` instead of
    ``ptr.generation + 1`` in ``begin_generation``. The build then clears and
    rewrites the file it is currently serving and republishes generation 1, so
    the serving-generation assertion fails — and between the unlink and the
    rebuild there is a window with a pointer naming nothing.
    """
    base = served_home / 'index.db'

    crashed = _run_build(
        served_home, drill_session, crash_at='pointer-replace-mid',
    )
    assert_crashed(crashed, 'pointer-replace-mid')

    _assert_serving_survived(base, expected_generation=2)
    assert 1 in _generations_on_disk(base), (
        'the predecessor generation must survive as the rollback artifact'
    )

    recovered = _run_build(served_home, drill_session)
    _assert_published(recovered)
    assert _pointer_generation(base) == 3
    assert _query_served_index(base) > 0


def test_crash_before_the_prune_leaves_only_reclaimable_debris(
    served_home: Path, drill_session: DrillSession,
) -> None:
    """Publication completed; only the reclamation pass was lost.

    Behavior under drill: pruning is deliberately the last thing a build does,
    after the pointer is installed and publication is attested, so a crash in
    front of it can only ever leak disk. Serving is on the new generation, and
    the next build's own prune catches up on the debris.

    Defect it catches: reclaiming superseded generations before the pointer is
    committed, and a prune that cannot catch up on debris a previous run left.
    Why a suite without it misses that: prune is a no-op on a tidy home, so an
    ordering inversion is invisible unless a crash freezes the state between
    the two steps.
    Killing mutation: run the prune ahead of ``commit_generation`` in the
    build. The crash then lands before the flip, serving is still generation 1,
    and the serving-generation assertion fails. Making prune skip a home whose
    newest generation is unserved kills it from the other end: the debris
    survives the recovery build and the bounded-generation-count assertion
    fails.
    """
    base = served_home / 'index.db'

    crashed = _run_build(
        served_home, drill_session, crash_at='generation-prune-pre',
    )
    assert_crashed(crashed, 'generation-prune-pre')

    _assert_serving_survived(base, expected_generation=2)
    assert 1 in _generations_on_disk(base), (
        'the superseded generation is still on disk — nothing pruned it'
    )

    recovered = _run_build(served_home, drill_session)
    _assert_published(recovered)
    assert _pointer_generation(base) == 3
    assert _query_served_index(base) > 0
    assert len(_generations_on_disk(base)) <= 3, (
        'the next build must reclaim the debris the crashed one left'
    )


def test_repeated_crashes_at_the_flip_never_tear_the_pointer(
    served_home: Path, drill_session: DrillSession,
) -> None:
    """Kill the publisher at the flip over and over; serving never degrades.

    Behavior under drill: the commit point is crossed and killed repeatedly in
    one home. After every single interruption the pointer is a whole file
    naming a generation that exists, serving has advanced by exactly one, and
    the index still answers queries. Nothing accumulates that stops the next
    attempt: each crashed child died holding the generation lease, so every
    iteration also proves the lease is released by process death rather than by
    cleanup code the crash skipped.

    Defect it catches: damage that only appears under repetition — debris that
    makes the Nth build refuse its candidate, a lease that survives its owner,
    a generation number that stops advancing and lets a build overwrite the
    file being served. Why a suite without it misses that: a single crash
    leaves at most one candidate and one lease, and each of those is
    individually harmless.
    Killing mutation: allocate the next generation from the highest file on
    disk instead of from the pointer, or leave the lease file locked on exit.
    Either stalls the sequence and the strict advance assertion fails.
    """
    base = served_home / 'index.db'
    assert _pointer_generation(base) == 1

    for iteration in range(1, _KILL_LOOP_ITERATIONS + 1):
        crashed = _run_build(
            served_home, drill_session, crash_at='pointer-replace-mid',
        )
        assert_crashed(crashed, f'pointer-replace-mid (iteration {iteration})')

        served = _pointer_generation(base)
        assert served == iteration + 1, (
            f'iteration {iteration}: serving must advance by exactly one, '
            f'got generation {served}'
        )
        assert _query_served_index(base) > 0, (
            f'iteration {iteration}: the index stopped answering queries'
        )

    recovered = _run_build(served_home, drill_session)
    _assert_published(recovered)
    assert _pointer_generation(base) == _KILL_LOOP_ITERATIONS + 2
    assert _query_served_index(base) > 0
