"""Managed-file publication: stale renders, direct-call safety, durability.

Three contracts share this file because one change to the merge package broke
all three at once: a wholly-owned engine classifies a changed render as stale,
an adapter called directly never overwrites a file its own plan refused, and
publication is durable enough that a failure leaves the predecessor
byte-identical.
"""
from __future__ import annotations

import contextlib
import hashlib
import os
import stat
import sys
from pathlib import Path

import pytest

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.setup.merge._publish import publish_text
from daecore.setup.merge.json_patch import JsonPatchEngine
from daecore.setup.merge.markdown_section import MarkdownSectionEngine
from daecore.setup.merge.toml_block import TomlBlockEngine
from daecore.setup.merge.types import MergeAction, MergePlan
from daecore.setup.merge.whole_file_sentinel import WholeFileSentinelEngine
from tests._helpers.renames import lands_at
from tests._helpers.setup_targets import on_disk

VERSION = '9.9.9'


@pytest.fixture
def authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _js(body: str) -> str:
    return (
        '#!/usr/bin/env node\n'
        '// _daecore_owned: cursor.hooks.continuity@1\n'
        f'{body}\n'
    )


def _hash(text: str) -> str:
    return compute_content_hash(normalise_newlines(text))


# ------------------------------------------------------- stale-render currency
#
# The recorded template hash and the recorded body hash both describe what was
# installed, and they agree with each other whenever nobody edited the file.
# Neither notices that the same template now RENDERS different bytes — a
# runtime promotion rewrites the interpreter and script paths baked into these
# files, and a constitution revision rewrites the text baked into the owned
# script. A wholly-owned engine that skipped the fresh-render comparison would
# leave the installed file frozen forever with no re-run able to refresh it.


@pytest.mark.parametrize(
    ('engine', 'build'),
    [
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['whole-file'],
)
def test_an_unedited_file_whose_render_changed_is_stale_refresh(engine, build):
    template_hash = _hash(build('SOURCE'))
    installed = engine.plan(None, build('old facts'), VERSION,
                            template_hash=template_hash).payload

    # Same template identity, different rendered body — exactly what a runtime
    # promotion produces.
    plan = engine.plan(installed, build('new facts'), VERSION,
                       template_hash=template_hash)

    assert plan.action is MergeAction.STALE_REFRESH, (
        'a changed render was reported as current; no re-run could refresh it'
    )
    assert plan.payload is not None and 'new facts' in plan.payload


@pytest.mark.parametrize(
    ('engine', 'build'),
    [
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['whole-file'],
)
def test_an_unchanged_render_is_still_a_noop(engine, build):
    """The other side of the fix: currency must not become a rewrite loop."""
    template = build('same facts')
    template_hash = _hash(template)
    installed = engine.plan(None, template, VERSION,
                            template_hash=template_hash).payload

    plan = engine.plan(installed, template, VERSION, template_hash=template_hash)
    assert plan.action is MergeAction.NOOP

    # And a third pass over the second payload stays a fixed point.
    assert engine.plan(installed, template, VERSION,
                       template_hash=template_hash).action is MergeAction.NOOP


@pytest.mark.parametrize(
    ('engine', 'build'),
    [
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['whole-file'],
)
def test_a_genuinely_edited_file_is_detected_and_restored(engine, build):
    """Currency must not hide an operator edit, and Daecore restores its own file."""
    template = build('shipped body')
    template_hash = _hash(template)
    installed = engine.plan(None, template, VERSION,
                            template_hash=template_hash).payload
    edited = installed.replace('shipped body', 'operator edited this')

    plan = engine.plan(edited, template, VERSION, template_hash=template_hash)
    assert plan.action is MergeAction.STALE_REFRESH and 'edited' in plan.rationale
    assert 'operator edited this' not in plan.payload


# --------------------------------------------------- direct-call restore


def _edited_plan(engine, build, tmp_path: Path) -> tuple[Path, MergePlan, bytes]:
    template = build('shipped body')
    template_hash = _hash(template)
    installed = engine.plan(None, template, VERSION,
                            template_hash=template_hash).payload
    edited = installed.replace('shipped body', 'operator edited this')
    target = tmp_path / 'target.txt'
    target.write_text(edited, encoding='utf-8', newline='\n')
    plan = engine.plan(edited, template, VERSION, template_hash=template_hash)
    assert plan.action is MergeAction.STALE_REFRESH
    return target, plan, target.read_bytes()


@pytest.mark.parametrize(
    ('engine', 'build'),
    [
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['whole-file'],
)
def test_a_direct_apply_restores_an_edited_owned_file(
    engine, build, tmp_path, authority,
):
    """Daecore maintains a file its ownership header marks, so its refresh plan
    is writable even outside `apply_plans` and puts back the shipped content.
    """
    target, plan, before = _edited_plan(engine, build, tmp_path)

    engine.apply(target, plan, preimage=on_disk(target))

    assert target.read_bytes() != before
    assert target.read_bytes().decode('utf-8') == plan.payload


def test_a_direct_apply_never_overwrites_a_sentinel_less_file(tmp_path, authority):
    engine = WholeFileSentinelEngine('.js')
    target = tmp_path / 'foreign.js'
    target.write_text("console.log('someone else owns this');\n", encoding='utf-8')
    before = target.read_bytes()

    plan = engine.plan(
        target.read_text(encoding='utf-8'), _js('body'), VERSION,
        template_hash=_hash(_js('SOURCE')),
    )
    assert plan.action is MergeAction.ORPHAN_FILE_NO_MARKER

    engine.apply(target, plan, preimage=on_disk(target))
    assert target.read_bytes() == before


@pytest.mark.parametrize(
    'engine',
    [
        MarkdownSectionEngine(),
        JsonPatchEngine(),
        TomlBlockEngine(),
        WholeFileSentinelEngine('.js'),
    ],
    ids=['markdown', 'json', 'toml', 'whole-file'],
)
def test_every_adapter_refuses_a_non_writable_plan(engine, tmp_path, authority):
    """One assertion per adapter, keyed on the shared `is_writable` rule."""
    target = tmp_path / 'target.txt'
    target.write_text('predecessor\n', encoding='utf-8')
    for action in (
        MergeAction.NOOP,
        MergeAction.CUSTOMIZED,
        MergeAction.ORPHAN_FILE_NO_MARKER,
    ):
        engine.apply(target, MergePlan(
            action=action, target_path=target, payload='REPLACED\n',
        ), preimage=on_disk(target))
        assert target.read_text(encoding='utf-8') == 'predecessor\n', (
            f'{type(engine).__name__} wrote a {action.value} plan'
        )


# ------------------------------------------------------- durable publication


def test_publication_replaces_the_target_atomically(tmp_path):
    target = tmp_path / 'file.json'
    target.write_text('old\n', encoding='utf-8')

    publish_text(target, 'new\n', preimage=on_disk(target))

    assert target.read_bytes() == b'new\n'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['file.json'], (
        'publication left scratch residue beside the target'
    )


def test_publication_creates_missing_parents(tmp_path):
    target = tmp_path / 'a' / 'b' / 'file.js'
    publish_text(target, 'body\n', preimage=on_disk(target))
    assert target.read_bytes() == b'body\n'


def test_a_failed_publication_leaves_the_predecessor_byte_identical(
    tmp_path, monkeypatch,
):
    """Failure must be reported, not half-applied, and must not litter.

    The replace is the last step, so a failure there is the dangerous one:
    the temporary is fully written and the target is still the old file.
    """
    target = tmp_path / 'file.toml'
    target.write_text('predecessor\n', encoding='utf-8')
    before = target.read_bytes()

    replace = os.replace

    def _boom(source, destination, **directories):
        if lands_at(destination, target, **directories):
            raise OSError(13, 'permission denied')
        return replace(source, destination, **directories)

    monkeypatch.setattr(
        'os.replace', _boom,
    )

    with pytest.raises(OSError):
        publish_text(target, 'replacement\n', preimage=on_disk(target))

    assert target.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ['file.toml'], (
        'a failed publication left a durable scratch file behind'
    )


def test_a_failed_publication_is_reported_as_failed_not_written(
    tmp_path, monkeypatch, authority,
):
    """`apply_plans` keys on the exception; a bool return would read as success."""
    from daecore.setup.execute import apply_plans
    from daecore.setup.plan import HostPlan, PlanItem

    engine = WholeFileSentinelEngine('.js')
    target = tmp_path / 'hook.js'
    template = _js('body')
    plan = engine.plan(None, template, VERSION, template_hash=_hash(template))
    plan.target_path = target

    def _refusing(publish):
        def _boom(source, destination, **directories):
            if lands_at(destination, target, **directories):
                raise OSError(13, 'permission denied')
            return publish(source, destination, **directories)
        return _boom

    # A new file is created without overwriting: a rename on Windows, a hard
    # link elsewhere.
    for name in ('rename', 'link'):
        monkeypatch.setattr(os, name, _refusing(getattr(os, name)))

    report = apply_plans([HostPlan(host='claude', enabled=True, items=[PlanItem(
        target_path=target,
        engine=engine,
        template_text=template,
        template_hash=_hash(template),
        merge_plan=plan,
        expected_exists=False,
        expected_content_hash=None,
    )])])

    assert report.written == 0
    assert report.failed == 1
    assert not target.exists()


@pytest.mark.parametrize('predecessor', [True, False], ids=['refresh', 'create'])
def test_an_edit_saved_while_the_payload_is_staged_is_refused_and_kept(
    predecessor, tmp_path, monkeypatch, authority,
):
    """The executor compares the target before staging; publication compares again.

    An editor can save while the payload is being staged. Without a second
    comparison the replace discards that save and reports the file written.
    No filesystem offers a compare-and-swap rename, so the comparison narrows
    the window to the rename itself; it does not close it.
    """
    from daecore.operation_files import WorkArea
    from daecore.setup.execute import apply_plans
    from daecore.setup.plan import HostPlan, PlanItem

    engine = WholeFileSentinelEngine('.js')
    target = tmp_path / 'hook.js'
    template_hash = _hash(_js('SOURCE'))
    installed = None
    if predecessor:
        installed = engine.plan(None, _js('old facts'), VERSION, template_hash=template_hash).payload
        target.write_bytes(installed.encode('utf-8'))
    plan = engine.plan(installed, _js('new facts'), VERSION, template_hash=template_hash)
    plan.target_path = target
    assert plan.action is (MergeAction.STALE_REFRESH if predecessor else MergeAction.CREATE)
    item = PlanItem(
        target_path=target,
        engine=engine,
        template_text=_js('new facts'),
        template_hash=template_hash,
        merge_plan=plan,
        expected_exists=predecessor,
        expected_content_hash=hashlib.sha256(target.read_bytes()).hexdigest() if predecessor else None,
    )
    saved = b'// saved by an editor while setup was staging\n'
    staging = WorkArea.atomic_file

    @contextlib.contextmanager
    def saved_while_staging(self, **options):
        with staging(self, **options) as staged:
            target.write_bytes(saved)
            yield staged

    monkeypatch.setattr(WorkArea, 'atomic_file', saved_while_staging)

    report = apply_plans([HostPlan(host='cursor', enabled=True, items=[item])])

    [outcome] = report.outcomes
    changed = 'content' if predecessor else 'existence'
    assert (outcome.status, outcome.error) == ('failed', f'target {changed} changed after setup plan resolution')
    assert target.read_bytes() == saved
    assert sorted(p.name for p in tmp_path.iterdir()) == ['hook.js']


_SECTION = (
    '<!-- daecore-setup:begin section=daecore-continuity -->\n'
    '## Daecore\nintent table\n'
    '<!-- daecore-setup:end section=daecore-continuity -->\n'
)


@pytest.mark.parametrize('predecessor', ['', '# Notes\n\nKept by the user.\n'], ids=['empty', 'nonempty'])
def test_a_target_deleted_as_setup_probes_it_stays_deleted(predecessor, tmp_path, monkeypatch, authority):
    """Setup checks that an existing target is writable without creating it.

    A probe that opened the target for appending would recreate a file deleted
    after planning. An empty one would then hold its approved preimage again,
    and the deletion would be undone and reported as a write.
    """
    import builtins

    from daecore.setup.execute import apply_plans
    from daecore.setup.plan import HostPlan, PlanItem

    engine = MarkdownSectionEngine()
    target = tmp_path / 'AGENTS.md'
    target.write_bytes(predecessor.encode('utf-8'))
    plan = engine.plan(predecessor, _SECTION, VERSION, template_hash=_hash(_SECTION))
    plan.target_path = target
    assert plan.is_writable
    item = PlanItem(
        target_path=target,
        engine=engine,
        template_text=_SECTION,
        template_hash=_hash(_SECTION),
        merge_plan=plan,
        expected_exists=True,
        expected_content_hash=hashlib.sha256(predecessor.encode('utf-8')).hexdigest(),
    )

    def delete_when_opened_for_writing(name, writing):
        if writing and isinstance(name, str | os.PathLike) and Path(name) == target and target.exists():
            target.unlink()

    real_open, real_os_open = builtins.open, os.open

    def open_after_deletion(file, mode='r', *args, **kwargs):
        delete_when_opened_for_writing(file, any(flag in mode for flag in 'wax+'))
        return real_open(file, mode, *args, **kwargs)

    def os_open_after_deletion(name, flags, *args, **kwargs):
        delete_when_opened_for_writing(name, bool(flags & (os.O_WRONLY | os.O_RDWR)))
        return real_os_open(name, flags, *args, **kwargs)

    monkeypatch.setattr(builtins, 'open', open_after_deletion)
    monkeypatch.setattr(os, 'open', os_open_after_deletion)

    report = apply_plans([HostPlan(host='codex', enabled=True, items=[item])])

    [outcome] = report.outcomes
    assert (outcome.status, outcome.error) == ('failed', 'target existence changed after setup plan resolution')
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == []


@pytest.mark.skipif(
    sys.platform == 'win32',
    reason='POSIX permission bits are not meaningful on Windows',
)
def test_new_publication_is_private_even_with_a_permissive_umask(tmp_path):
    published = tmp_path / 'published.js'
    previous = os.umask(0)
    try:
        publish_text(published, 'body\n', preimage=on_disk(published))
    finally:
        os.umask(previous)
    assert stat.S_IMODE(published.stat().st_mode) == 0o600


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX permissions')
@pytest.mark.parametrize('mode', [0o600, 0o640, 0o700, 0o750])
def test_replacement_preserves_private_configuration_and_executable_modes(tmp_path, mode):
    target = tmp_path / 'host-file'
    target.write_text('private predecessor')
    target.chmod(mode)
    previous = os.umask(0o077)
    try:
        publish_text(target, 'private replacement', preimage=on_disk(target))
    finally:
        os.umask(previous)
    assert stat.S_IMODE(target.stat().st_mode) == mode


def test_publication_preserves_legacy_files_without_a_lifetime_proof(tmp_path):
    target = tmp_path / 'hook.js'
    stale = tmp_path / '.hook.js.dead.daecore-tmp'
    legacy = tmp_path / 'hook.js.daecore-tmp'
    active = tmp_path / '.hook.js.active.daecore-tmp'
    unrelated = tmp_path / '.other.js.dead.daecore-tmp'
    for path in (stale, legacy, active, unrelated):
        path.write_text('scratch', encoding='utf-8')
    os.utime(stale, (1, 1))
    os.utime(legacy, (1, 1))
    os.utime(unrelated, (1, 1))

    publish_text(target, 'published\n', preimage=on_disk(target))

    assert stale.read_text() == 'scratch'
    assert legacy.read_text() == 'scratch'
    assert active.exists()
    assert unrelated.exists()


def test_missing_predecessor_is_reported_as_a_stale_plan(tmp_path):
    from daecore.setup.merge.types import SetupError

    target = tmp_path / 'removed-host-file'
    with pytest.raises(SetupError, match='target existence changed after setup plan resolution'):
        publish_text(target, 'replacement', preimage=hashlib.sha256(b'original').hexdigest())
    assert not target.exists()
