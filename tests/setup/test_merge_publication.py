"""Managed-file publication: stale renders, direct-call safety, durability.

Three contracts share this file because one change to the merge package broke
all three at once: the wholly-owned engines classify a changed render the same
way, an adapter called directly never overwrites a file its own plan refused,
and publication is durable enough that a failure leaves the predecessor
byte-identical.
"""
from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.setup.merge import (
    JsonPatchEngine,
    MarkdownSectionEngine,
    MdcEngine,
    MergeAction,
    MergePlan,
    TomlBlockEngine,
    WholeFileSentinelEngine,
)
from daecore.setup.merge._publish import publish_text

VERSION = '9.9.9'


@pytest.fixture
def authority():
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.setup', initiator=Initiator.CLI):
        yield


def _mdc(body: str) -> str:
    return (
        '---\n'
        'description: Daecore evidence routing\n'
        'globs: ["**/*"]\n'
        'alwaysApply: true\n'
        '_daecore_owned: cursor.rules.memory-layer@1\n'
        '---\n'
        '\n'
        '<!-- daecore-setup:begin section=daecore-memory-layer -->\n'
        f'{body}\n'
        '<!-- daecore-setup:end section=daecore-memory-layer -->\n'
    )


def _js(body: str) -> str:
    return (
        '#!/usr/bin/env node\n'
        '// _daecore_owned: claude.hooks.session-start-banner@1\n'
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
# files. `WholeFileSentinelEngine` compared the fresh render too; `MdcEngine`
# did not, so a Cursor rule could stay frozen forever.


@pytest.mark.parametrize(
    ('engine', 'build'),
    [
        (MdcEngine(), _mdc),
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['mdc', 'whole-file'],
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
        (MdcEngine(), _mdc),
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['mdc', 'whole-file'],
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
        (MdcEngine(), _mdc),
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['mdc', 'whole-file'],
)
def test_a_genuinely_edited_file_is_still_customized(engine, build):
    """Currency must not swallow an operator edit."""
    template = build('shipped body')
    template_hash = _hash(template)
    installed = engine.plan(None, template, VERSION,
                            template_hash=template_hash).payload
    edited = installed.replace('shipped body', 'operator edited this')

    plan = engine.plan(edited, template, VERSION, template_hash=template_hash)
    assert plan.action is MergeAction.CUSTOMIZED


# --------------------------------------------------- direct-call write refusal


def _customized_plan(engine, build, tmp_path: Path) -> tuple[Path, MergePlan, bytes]:
    template = build('shipped body')
    template_hash = _hash(template)
    installed = engine.plan(None, template, VERSION,
                            template_hash=template_hash).payload
    edited = installed.replace('shipped body', 'operator edited this')
    target = tmp_path / 'target.txt'
    target.write_text(edited, encoding='utf-8', newline='\n')
    plan = engine.plan(edited, template, VERSION, template_hash=template_hash)
    assert plan.action is MergeAction.CUSTOMIZED
    return target, plan, target.read_bytes()


@pytest.mark.parametrize(
    ('engine', 'build'),
    [
        (MdcEngine(), _mdc),
        (WholeFileSentinelEngine('.js'), _js),
    ],
    ids=['mdc', 'whole-file'],
)
def test_a_direct_apply_never_overwrites_a_customized_file(
    engine, build, tmp_path, authority,
):
    """Only the executor may convert an APPROVED customized plan into a write.

    A plan alone does not prove an operator agreed to lose their edits, so an
    engine invoked outside `apply_plans` must refuse. Four of the five engines
    keyed only on NOOP and would have written the payload.
    """
    target, plan, before = _customized_plan(engine, build, tmp_path)

    engine.apply(target, plan)

    assert target.read_bytes() == before, (
        'a direct engine.apply() replaced operator-edited content that its '
        'own plan marked customized'
    )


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

    engine.apply(target, plan)
    assert target.read_bytes() == before


@pytest.mark.parametrize(
    'engine',
    [
        MarkdownSectionEngine(),
        JsonPatchEngine(),
        TomlBlockEngine(),
        MdcEngine(),
        WholeFileSentinelEngine('.js'),
    ],
    ids=['markdown', 'json', 'toml', 'mdc', 'whole-file'],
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
        ))
        assert target.read_text(encoding='utf-8') == 'predecessor\n', (
            f'{type(engine).__name__} wrote a {action.value} plan'
        )


# ------------------------------------------------------- durable publication


def test_publication_replaces_the_target_atomically(tmp_path):
    target = tmp_path / 'file.json'
    target.write_text('old\n', encoding='utf-8')

    publish_text(target, 'new\n')

    assert target.read_bytes() == b'new\n'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['file.json'], (
        'publication left scratch residue beside the target'
    )


def test_publication_creates_missing_parents(tmp_path):
    target = tmp_path / 'a' / 'b' / 'file.js'
    publish_text(target, 'body\n')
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

    def _boom(source, destination):
        raise OSError(13, 'permission denied')

    monkeypatch.setattr(
        'daecore.setup.merge._publish._replace_with_retry', _boom,
    )

    with pytest.raises(OSError):
        publish_text(target, 'replacement\n')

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

    def _boom(source, destination):
        raise OSError(13, 'permission denied')

    monkeypatch.setattr(
        'daecore.setup.merge._publish._replace_with_retry', _boom,
    )

    report = apply_plans([HostPlan(host='claude', enabled=True, items=[PlanItem(
        target_path=target,
        engine=engine,
        template_text=template,
        template_hash=_hash(template),
        merge_plan=plan,
        scope='user',
        expected_exists=False,
        expected_content_hash=None,
    )])])

    assert report.written == 0
    assert report.failed == 1
    assert not target.exists()


@pytest.mark.skipif(
    sys.platform == 'win32',
    reason='POSIX permission bits are not meaningful on Windows',
)
def test_publication_uses_the_same_mode_as_an_ordinary_write(tmp_path):
    """A hook published owner-only would stop the host from running it.

    `tempfile.mkstemp` creates 0600, so adopting a generic atomic-write helper
    would silently narrow every managed file. The control file is written the
    way the engines used to write, in the same directory under the same umask.
    """
    control = tmp_path / 'control.js'
    control.write_text('body\n', encoding='utf-8', newline='\n')
    published = tmp_path / 'published.js'

    publish_text(published, 'body\n')

    assert stat.S_IMODE(os.stat(published).st_mode) == stat.S_IMODE(
        os.stat(control).st_mode
    )


def test_publication_reclaims_only_stale_scratch_for_its_target(tmp_path):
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

    publish_text(target, 'published\n')

    assert not stale.exists()
    assert not legacy.exists()
    assert active.exists()
    assert unrelated.exists()
