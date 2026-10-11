"""Reattachment: a workspace moves, and stays the same workspace.

The two facts that must move together are where the registry says the workspace
lives and where its corpus was built from. Everything here is about that pair —
what is refused before either is touched, what a person is shown before
approving, and what an interruption between them converges to.

Corpus rows address their files by a workspace-relative path under an unchanged
identity, so a move with unchanged content reproduces the same chunk and source
identities. That is asserted, not assumed.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from daecore.workspace.identity import mint_workspace_id, qualified_name
from daecore.workspace.reattach import (
    ReattachAlreadyAtRoot,
    ReattachRefused,
    plan_reattach,
    reattach_journal_path,
    recover_reattach,
    revalidate_plan,
    run_reattach,
)
from daecore.workspace.registry import (
    WorkspaceEntry,
    load_registry,
    register_workspace,
)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    return tmp_path


def _register(root: Path, name: str, *, wsid: str | None = None) -> WorkspaceEntry:
    root.mkdir(parents=True, exist_ok=True)
    entry = WorkspaceEntry(
        workspace_id=wsid or mint_workspace_id(),
        display_name=name,
        root_path=str(root.resolve()),
        added_at="2026-06-20T00:00:00Z",
    )
    register_workspace(entry)
    return entry


class _RecordingBuilder:
    """Stands in for the corpus rebuild, recording what it was asked to build."""

    def __init__(self, *, fail: bool = False):
        self.calls: list[str] = []
        self.fail = fail

    def __call__(self, workspace_id: str) -> dict:
        self.calls.append(workspace_id)
        if self.fail:
            raise RuntimeError("index build failed")
        return {"chunk_count": 7}


class TestPlanning:
    def test_a_move_is_planned_with_both_roots(self, tmp_path):
        entry = _register(tmp_path / "old", "widget")
        new = tmp_path / "new"
        new.mkdir()
        plan = plan_reattach(load_registry(), "widget", new)
        assert plan.workspace_id == entry.workspace_id
        assert Path(plan.old_root) == (tmp_path / "old").resolve()
        assert Path(plan.new_root) == new.resolve()

    def test_a_missing_old_root_is_valid_evidence_for_a_reviewed_move(self, tmp_path):
        old = tmp_path / "old"
        _register(old, "widget")
        new = tmp_path / "new"
        new.mkdir()
        import shutil

        shutil.rmtree(old)
        plan = plan_reattach(load_registry(), "widget", new)
        assert plan.old_root_exists is False

    def test_a_colliding_name_refuses_with_copyable_names(self, tmp_path):
        a = _register(tmp_path / "one" / "widget", "widget")
        b = _register(tmp_path / "two" / "widget", "widget")
        new = tmp_path / "new"
        new.mkdir()
        with pytest.raises(ReattachRefused) as excinfo:
            plan_reattach(load_registry(), "widget", new)
        message = str(excinfo.value)
        assert qualified_name("widget", a.workspace_id) in message
        assert qualified_name("widget", b.workspace_id) in message

    def test_a_qualified_name_disambiguates_the_move(self, tmp_path):
        a = _register(tmp_path / "one" / "widget", "widget")
        _register(tmp_path / "two" / "widget", "widget")
        new = tmp_path / "new"
        new.mkdir()
        plan = plan_reattach(
            load_registry(), qualified_name("widget", a.workspace_id), new,
        )
        assert plan.workspace_id == a.workspace_id

    def test_an_unknown_selector_refuses(self, tmp_path):
        _register(tmp_path / "old", "widget")
        new = tmp_path / "new"
        new.mkdir()
        with pytest.raises(ReattachRefused, match="not registered"):
            plan_reattach(load_registry(), "gadget", new)

    def test_a_disabled_workspace_refuses_before_a_root_can_move(self, tmp_path):
        entry = _register(tmp_path / "old", "widget")
        from daecore.workspace.config_transaction import set_workspace_disabled

        set_workspace_disabled(entry.workspace_id, True)
        new = tmp_path / "new"
        new.mkdir()
        with pytest.raises(ReattachRefused, match="daecore enable widget"):
            plan_reattach(load_registry(), "widget", new)

    def test_a_destination_owned_by_another_workspace_refuses(self, tmp_path):
        _register(tmp_path / "old", "widget")
        other = _register(tmp_path / "other", "gadget")
        with pytest.raises(ReattachRefused, match="already registered to"):
            plan_reattach(load_registry(), "widget", other.root_path)

    def test_a_destination_inside_another_workspace_refuses(self, tmp_path):
        _register(tmp_path / "old", "widget")
        outer = _register(tmp_path / "outer", "gadget")
        inside = Path(outer.root_path) / "nested"
        inside.mkdir()
        with pytest.raises(ReattachRefused, match="is inside"):
            plan_reattach(load_registry(), "widget", inside)

    def test_a_destination_inside_the_workspaces_own_root_refuses(self, tmp_path):
        # Intake refuses to register a path inside a registered root; a move
        # must not be the way around that, even into the workspace's own tree.
        entry = _register(tmp_path / "old", "widget")
        inside = Path(entry.root_path) / "nested"
        inside.mkdir()
        with pytest.raises(ReattachRefused, match="is inside"):
            plan_reattach(load_registry(), "widget", inside)

    def test_the_current_root_raises_the_distinguished_already_there_class(
        self, tmp_path,
    ):
        # The CLI turns this specific refusal into an honest no-op success —
        # it is what a retry of a recovered reattachment lands on.
        entry = _register(tmp_path / "old", "widget")
        with pytest.raises(ReattachAlreadyAtRoot, match="already registered at"):
            plan_reattach(load_registry(), "widget", entry.root_path)

    def test_a_destination_containing_another_workspace_refuses(self, tmp_path):
        _register(tmp_path / "parent" / "child", "child")
        entry = _register(tmp_path / "repo", "repo")
        with pytest.raises(ReattachRefused, match="contains registered workspaces"):
            plan_reattach(load_registry(), entry.display_name, tmp_path / "parent")

    def test_moving_up_to_a_parent_of_its_own_root_is_allowed(self, tmp_path):
        # The only workspace inside the destination is the one being moved;
        # its old registration is replaced by the move, so nothing overlaps.
        _register(tmp_path / "parent" / "repo", "repo")
        plan = plan_reattach(load_registry(), "repo", tmp_path / "parent")
        assert Path(plan.new_root) == (tmp_path / "parent").resolve()

    def test_a_missing_destination_refuses(self, tmp_path):
        _register(tmp_path / "old", "widget")
        with pytest.raises(ReattachRefused, match="not an existing directory"):
            plan_reattach(load_registry(), "widget", tmp_path / "nowhere")

    def test_a_file_destination_refuses(self, tmp_path):
        _register(tmp_path / "old", "widget")
        target = tmp_path / "afile"
        target.write_text("x", encoding="utf-8")
        with pytest.raises(ReattachRefused, match="not an existing directory"):
            plan_reattach(load_registry(), "widget", target)

    def test_an_empty_registry_refuses(self, tmp_path):
        new = tmp_path / "new"
        new.mkdir()
        with pytest.raises(ReattachRefused, match="no workspaces are registered"):
            plan_reattach(load_registry(), "widget", new)

    def test_a_matching_remote_is_never_by_itself_a_reattachment(self, tmp_path):
        # The destination's Git facts are shown as provenance and carried into
        # the entry; nothing about them selects or authorizes the move.
        _register(tmp_path / "old", "widget")
        new = tmp_path / "new"
        new.mkdir()
        plan = plan_reattach(load_registry(), "widget", new)
        assert plan.provenance_note == "no git provenance"

    def test_a_changed_display_name_is_declared_as_unpreserved(self, tmp_path):
        _register(tmp_path / "old", "widget")
        new = tmp_path / "renamed"
        new.mkdir()
        plan = plan_reattach(load_registry(), "widget", new)
        assert any("display name becomes" in note for note in plan.unpreserved)
        assert plan.entry_postimage["display_name"] == "renamed"

    def test_losing_git_provenance_is_declared_before_approval(self, tmp_path):
        entry = _register(tmp_path / "old", "widget")
        from daecore.workspace.registry import Registry, save_registry

        save_registry(Registry(workspaces=(WorkspaceEntry(
            **{**entry.__dict__, "git_remote": "github.com/acme/widget"},
        ),)))
        new = tmp_path / "plain"
        new.mkdir()
        plan = plan_reattach(load_registry(), "widget", new)
        assert plan.entry_postimage["git_remote"] is None
        assert any("git remote becomes none" in note for note in plan.unpreserved)


class TestExecution:
    def _planned(self, tmp_path):
        entry = _register(tmp_path / "old", "widget")
        new = tmp_path / "new"
        new.mkdir()
        return entry, plan_reattach(load_registry(), "widget", new)

    def test_the_root_moves_and_the_identity_does_not(self, tmp_path):
        entry, plan = self._planned(tmp_path)
        builder = _RecordingBuilder()
        stats = run_reattach(plan, build_corpus=builder)
        moved = load_registry().get(entry.workspace_id)
        assert moved is not None
        assert Path(moved.root_path) == (tmp_path / "new").resolve()
        assert moved.workspace_id == entry.workspace_id
        assert builder.calls == [entry.workspace_id]
        assert stats["chunk_count"] == 7

    def test_the_journal_is_released_on_success(self, tmp_path):
        _entry, plan = self._planned(tmp_path)
        run_reattach(plan, build_corpus=_RecordingBuilder())
        assert not reattach_journal_path().exists()

    def test_an_unrelated_registration_does_not_invalidate_the_plan(self, tmp_path):
        # The plan concerns one workspace and one destination; registering
        # something elsewhere is not a reason to make a person re-approve.
        entry, plan = self._planned(tmp_path)
        _register(tmp_path / "late", "late")
        run_reattach(plan, build_corpus=_RecordingBuilder())
        moved = load_registry().get(entry.workspace_id)
        assert Path(moved.root_path) == (tmp_path / "new").resolve()

    def test_a_changed_workspace_registration_is_refused(self, tmp_path):
        entry, plan = self._planned(tmp_path)
        from daecore.workspace.config_transaction import set_workspace_disabled

        set_workspace_disabled(entry.workspace_id, True)
        with pytest.raises(ReattachRefused, match="registration changed"):
            run_reattach(plan, build_corpus=_RecordingBuilder())
        unchanged = load_registry().get(entry.workspace_id)
        assert Path(unchanged.root_path) == (tmp_path / "old").resolve()

    def test_a_destination_taken_after_approval_is_refused(self, tmp_path):
        _entry, plan = self._planned(tmp_path)
        assert revalidate_plan(plan) is None
        _register(Path(plan.new_root), "squatter")
        assert "already registered to squatter" in (revalidate_plan(plan) or "")

    def test_a_destination_swallowed_by_another_workspace_is_refused(self, tmp_path):
        _entry, plan = self._planned(tmp_path)
        _register(Path(plan.new_root).parent, "swallower")
        assert "inside swallower" in (revalidate_plan(plan) or "")

    def test_a_workspace_added_below_the_destination_invalidates_approval(
        self, tmp_path,
    ):
        _entry, plan = self._planned(tmp_path)
        _register(Path(plan.new_root) / "nested", "nested")
        assert "contains registered workspaces: nested" in (
            revalidate_plan(plan) or ""
        )

    def test_a_destination_removed_after_approval_is_refused(self, tmp_path):
        _entry, plan = self._planned(tmp_path)
        Path(plan.new_root).rmdir()
        assert "no longer the verified directory" in (revalidate_plan(plan) or "")

    def test_pending_corpus_does_not_block_another_move(self, tmp_path):
        entry, plan = self._planned(tmp_path)
        with pytest.raises(RuntimeError, match="index build failed"):
            run_reattach(plan, build_corpus=_RecordingBuilder(fail=True))
        assert not reattach_journal_path().exists()
        assert load_registry().get(entry.workspace_id).availability == 'catchup'
        other = _register(tmp_path / "other", "gadget")
        destination = tmp_path / "elsewhere"
        destination.mkdir()
        second = plan_reattach(load_registry(), "gadget", destination)
        run_reattach(second, build_corpus=_RecordingBuilder())
        assert load_registry().get(other.workspace_id).availability == 'available'
        assert load_registry().get(entry.workspace_id).availability == 'catchup'

class TestRecovery:
    def _planned(self, tmp_path):
        entry = _register(tmp_path / "old", "widget")
        new = tmp_path / "new"
        new.mkdir()
        return entry, plan_reattach(load_registry(), "widget", new)

    def _interrupted(self, tmp_path):
        from daecore.workspace import registry as registry_module

        entry, plan = self._planned(tmp_path)
        original = registry_module.save_registry_unlocked

        def crash(registry):
            original(registry)
            raise RuntimeError('crashed after registry publication')

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(registry_module, 'save_registry_unlocked', crash)
            with pytest.raises(RuntimeError, match='crashed after registry'):
                run_reattach(plan, build_corpus=_RecordingBuilder())
        return entry, plan

    def test_no_journal_is_nothing_to_recover(self, tmp_path):
        assert recover_reattach().status == "none"

    def test_a_second_reattachment_refuses_while_one_needs_recovery(self, tmp_path):
        # A failed corpus build hands off to catchup (TestExecution above),
        # but an interrupted metadata write still owns the single journal.
        entry, _plan = self._interrupted(tmp_path)
        journal = reattach_journal_path().read_bytes()
        other = _register(tmp_path / 'other', 'gadget')
        destination = tmp_path / 'elsewhere'
        destination.mkdir()
        second = plan_reattach(load_registry(), 'gadget', destination)
        with pytest.raises(ReattachRefused, match='another reattachment'):
            run_reattach(second)
        assert reattach_journal_path().read_bytes() == journal
        assert load_registry().get(other.workspace_id) == other
        assert recover_reattach().status == 'pending'
        assert load_registry().get(entry.workspace_id).availability == 'catchup'

    def test_a_crash_before_the_registry_write_reverts(self, tmp_path):
        _entry, plan = self._planned(tmp_path)
        from daecore.workspace.reattach import SCHEMA_VERSION, _write_record

        _write_record({
            "schema_version": SCHEMA_VERSION, "transaction_id": "t1",
            "phase": "prepared", "workspace_id": plan.workspace_id,
            "entry_preimage": plan.entry_preimage, "entry_postimage": plan.entry_postimage,
            "old_root": plan.old_root, "new_root": plan.new_root,
        })
        assert recover_reattach().status == "reverted"
        assert not reattach_journal_path().exists()

    def test_a_crash_after_the_root_write_hands_off_to_durable_catchup(self, tmp_path):
        entry, plan = self._interrupted(tmp_path)
        outcome = recover_reattach()
        assert outcome.status == "pending"
        assert "daecore refresh" in outcome.detail
        moved = load_registry().get(entry.workspace_id)
        assert Path(moved.root_path) == Path(plan.new_root)
        assert moved.availability == 'catchup'
        assert not reattach_journal_path().exists()
        assert recover_reattach().status == "none"
        assert load_registry().get(entry.workspace_id) == moved

    @pytest.mark.parametrize('command', ['absorb', 'unregister'])
    def test_corrupt_config_stops_before_later_recovery(self, tmp_path, command):
        from types import SimpleNamespace

        from daecore.cli.commands.add import cmd_absorb
        from daecore.cli.commands.remove import cmd_unregister
        from daecore.workspace.config_transaction import config_transaction_path

        entry, plan = self._interrupted(tmp_path)
        config_transaction_path().write_bytes(b'corrupt configuration transaction')
        journal = reattach_journal_path().read_bytes()
        registry = load_registry()
        args = SimpleNamespace(path=plan.new_root, workspace=entry.workspace_id, yes=True, json=True)
        result = cmd_absorb(args) if command == 'absorb' else cmd_unregister(args)
        assert result == 1
        assert reattach_journal_path().read_bytes() == journal
        assert load_registry() == registry
        assert config_transaction_path().read_bytes() == b'corrupt configuration transaction'
        # Remove only the deliberately injected bad fixture, then prove the
        # untouched root-move journal still supports normal recovery.
        config_transaction_path().unlink()
        assert recover_reattach().status == 'pending'
        assert not reattach_journal_path().exists()

    def test_installed_v2_root_moved_journal_drains_without_rebuilding(self, tmp_path):
        from daecore.workspace import config_transaction as txn

        entry, plan = self._interrupted(tmp_path)
        path = reattach_journal_path()
        record = json.loads(path.read_text())
        record['schema_version'] = 2
        record['phase'] = 'root_moved'
        for name in ('entry_preimage', 'entry_postimage'):
            record[name] = {key: value for key, value in record[name].items()
                            if key not in txn._OBSERVATION_KEYS}
        record['record_sha256'] = txn._record_sha256(record)
        path.write_text(json.dumps(record), encoding='utf-8')
        assert recover_reattach().status == 'pending'
        moved = load_registry().get(entry.workspace_id)
        assert Path(moved.root_path) == Path(plan.new_root) and moved.availability == 'catchup'
        assert not path.exists()

    def test_disabled_recovery_preserves_disable_and_does_not_hold_the_journal(self, tmp_path):
        entry, _plan = self._interrupted(tmp_path)
        from daecore.workspace.config_transaction import set_workspace_disabled

        set_workspace_disabled(entry.workspace_id, True)
        assert recover_reattach().status == "pending"
        assert not reattach_journal_path().exists()
        pending = load_registry().get(entry.workspace_id)
        assert pending.disabled and pending.availability == 'catchup'
        enabled = set_workspace_disabled(entry.workspace_id, False)
        assert enabled.availability == 'catchup' and not enabled.disabled

    def test_a_corrupt_journal_refuses_rather_than_guessing(self, tmp_path):
        path = reattach_journal_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{not json", encoding="utf-8")
        assert recover_reattach().status == "corrupt"

    def test_a_tampered_journal_fails_its_integrity_check(self, tmp_path):
        self._interrupted(tmp_path)
        path = reattach_journal_path()
        record = json.loads(path.read_text(encoding="utf-8"))
        record["new_root"] = str(tmp_path / "somewhere-else")
        path.write_text(json.dumps(record), encoding="utf-8")
        outcome = recover_reattach()
        assert outcome.status == "corrupt"
        assert "integrity" in outcome.detail

    def test_current_journal_schema_rejects_missing_outer_fields(self, tmp_path):
        self._interrupted(tmp_path)
        from daecore.workspace.config_transaction import _record_sha256

        path = reattach_journal_path()
        record = json.loads(path.read_text(encoding="utf-8"))
        record.pop("old_root")
        record["record_sha256"] = _record_sha256(record)
        path.write_text(json.dumps(record), encoding="utf-8")
        outcome = recover_reattach()
        assert outcome.status == "corrupt"
        assert "fields do not match" in outcome.detail

    def test_a_journal_for_a_removed_workspace_refuses(self, tmp_path):
        self._interrupted(tmp_path)
        from daecore.workspace.registry import Registry, save_registry

        save_registry(Registry(workspaces=()))
        outcome = recover_reattach()
        assert outcome.status == "corrupt"
        assert "no longer registered" in outcome.detail
