"""Doctor's registry-driven workspace targets — cwd-independence contract.

Doctor reports global system status: workspace-scoped checks iterate the
workspace registry (one labeled target per registered workspace) instead of
keying on the process cwd. These tests pin the target resolution, the
per-target dispatch in run_all_checks, and the workspace label's ride
through serialization.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import (  # noqa: E402
    ARG_CONFIG,
    ARG_CONFIG_PROJECT_ROOT,
    ARG_NONE,
    ARG_PROJECT_ROOT,
    WorkspaceTarget,
    _serialize_finding,
    run_all_checks,
    run_fix,
)
from daecore.doctor.signals import DoctorFinding  # noqa: E402


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    return home


def _register(root: Path, name: str) -> str:
    from daecore.workspace.identity import identify_workspace
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    wsid = identify_workspace(root).workspace_id
    register_workspace(WorkspaceEntry(
        workspace_id=wsid,
        display_name=name,
        root_path=str(root),
    ))
    return wsid


class TestDoctorWorkspaceTargets:
    def test_explicit_project_root_is_single_unlabeled_target(self, tmp_path):
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        args = SimpleNamespace(project_root=str(tmp_path))
        targets = _doctor_workspace_targets(args)
        assert len(targets) == 1
        assert targets[0].root == tmp_path.resolve()
        assert targets[0].label is None

    def test_registry_yields_one_labeled_target_per_workspace(self, tmp_path):
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        ws_a = tmp_path / 'alpha'
        ws_b = tmp_path / 'beta'
        ws_a.mkdir()
        ws_b.mkdir()
        _register(ws_a, 'alpha')
        _register(ws_b, 'beta')

        args = SimpleNamespace(project_root=None)
        targets = _doctor_workspace_targets(args)
        assert sorted(t.label for t in targets) == ['alpha', 'beta']
        assert {t.root for t in targets} == {ws_a.resolve(), ws_b.resolve()}

    def test_empty_registry_falls_back_to_cwd(self, tmp_path, monkeypatch):
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        cwd = tmp_path / 'somewhere'
        cwd.mkdir()
        monkeypatch.chdir(cwd)
        args = SimpleNamespace(project_root=None)
        targets = _doctor_workspace_targets(args)
        assert len(targets) == 1
        assert targets[0].root == cwd.resolve()
        assert targets[0].label is None

    def test_registry_targets_ignore_cwd(self, tmp_path, monkeypatch):
        """The registry-driven target set is identical from any cwd."""
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        ws = tmp_path / 'ws'
        ws.mkdir()
        _register(ws, 'ws')
        foreign = tmp_path / 'foreign'
        foreign.mkdir()

        args = SimpleNamespace(project_root=None)
        monkeypatch.chdir(ws)
        from_ws = _doctor_workspace_targets(args)
        monkeypatch.chdir(foreign)
        from_foreign = _doctor_workspace_targets(args)
        assert from_ws == from_foreign

    def test_duplicate_display_names_get_disambiguated_labels(self, tmp_path):
        """Two repos named alike in different parents stay tellable apart in
        the report. This is a READABILITY guarantee — routing keys on
        `workspace_id`, never on this text."""
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        ws_a = tmp_path / 'parent-one' / 'daecore'
        ws_b = tmp_path / 'parent-two' / 'daecore'
        ws_a.mkdir(parents=True)
        ws_b.mkdir(parents=True)
        wsid_a = _register(ws_a, 'daecore')
        wsid_b = _register(ws_b, 'daecore')

        targets = _doctor_workspace_targets(SimpleNamespace(project_root=None))
        labels = [t.label for t in targets]
        assert len(labels) == len(set(labels)), labels
        assert {wsid_a, wsid_b} == {
            wsid for wsid in (wsid_a, wsid_b)
            if any(wsid in label for label in labels)
        }

    def test_every_registry_target_carries_its_routing_key(self, tmp_path):
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        ws_a = tmp_path / 'alpha'
        ws_b = tmp_path / 'beta'
        ws_a.mkdir()
        ws_b.mkdir()
        wsid_a = _register(ws_a, 'alpha')
        wsid_b = _register(ws_b, 'beta')

        targets = _doctor_workspace_targets(SimpleNamespace(project_root=None))
        assert {t.workspace_id for t in targets} == {wsid_a, wsid_b}
        assert {t.workspace_id: t.root for t in targets} == {
            wsid_a: ws_a.resolve(), wsid_b: ws_b.resolve(),
        }

    def test_a_display_name_forging_another_label_cannot_capture_its_root(
        self, tmp_path,
    ):
        """A workspace named LITERALLY what another's label renders as.

        Disambiguation only fires on duplicate display names, so a third
        workspace can hold the exact string a disambiguated label produces.
        Routing must survive that: `workspace_id` is registry-minted and
        unforgeable, while the label is just a directory basename.
        """
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        ws_a = tmp_path / 'parent-one' / 'daecore'
        ws_b = tmp_path / 'parent-two' / 'daecore'
        ws_a.mkdir(parents=True)
        ws_b.mkdir(parents=True)
        wsid_a = _register(ws_a, 'daecore')
        _register(ws_b, 'daecore')

        # Named to collide with ws_a's synthesized label.
        ws_c = tmp_path / 'parent-three' / 'impostor'
        ws_c.mkdir(parents=True)
        wsid_c = _register(ws_c, f'daecore ({wsid_a})')

        targets = _doctor_workspace_targets(SimpleNamespace(project_root=None))
        by_id = {t.workspace_id: t.root for t in targets}
        # The routing keys stay distinct and each still maps to its OWN root,
        # whatever the labels happen to collide on.
        assert len(by_id) == 3
        assert by_id[wsid_a] == ws_a.resolve()
        assert by_id[wsid_c] == ws_c.resolve()


class TestRunFixRouting:
    """`--fix` must apply each repair inside the workspace that produced the
    finding. Several affected checks are AUTO tier, so they run without `--yes`
    and rewrite real setup/hook files — mis-routing edits a repo the operator
    never asked doctor to touch."""

    def _route(self, monkeypatch, targets, findings):
        """Run run_fix with remediation stubbed; return the roots it planned."""
        from daecore.doctor import remediation as rem

        seen: list[Path] = []

        def _resolve(check_name, status, *, ctx, cache=None, payload=None):
            seen.append(ctx.project_root)
            return rem.ResolvedRemediation(
                check_name, status, rem.classify(check_name), None,
            )

        monkeypatch.setattr(rem, 'resolve_remediation', _resolve)
        run_fix(
            checks=findings, memory_stats={}, config=SimpleNamespace(),
            targets=targets, yes=True, dry_run=True,
        )
        return seen

    def test_repair_follows_its_workspace_id_when_labels_collide(
        self, monkeypatch, tmp_path,
    ):
        root_a, root_b, root_c = (tmp_path / n for n in ('a', 'b', 'c'))
        for r in (root_a, root_b, root_c):
            r.mkdir()
        targets = [
            WorkspaceTarget(root=root_a, label='daecore (ws-aaa)', workspace_id='ws-aaa'),
            WorkspaceTarget(root=root_b, label='daecore (ws-bbb)', workspace_id='ws-bbb'),
            # ws-ccc's display name IS the string ws-aaa's label renders as.
            WorkspaceTarget(root=root_c, label='daecore (ws-aaa)', workspace_id='ws-ccc'),
        ]
        findings = [
            DoctorFinding(
                'host-templates', 'FAIL', 'drifted',
                workspace=t.label, workspace_id=t.workspace_id,
            )
            for t in targets
        ]
        # Routing by the colliding label sent ws-aaa's repair to root_c.
        assert self._route(monkeypatch, targets, findings) == [
            root_a, root_b, root_c,
        ]

    def test_unstamped_finding_falls_back_to_the_first_target(
        self, monkeypatch, tmp_path,
    ):
        root = tmp_path / 'only'
        root.mkdir()
        targets = [WorkspaceTarget(root=root)]
        findings = [DoctorFinding('host-templates', 'FAIL', 'drifted')]
        assert self._route(monkeypatch, targets, findings) == [root]

    def test_duplicate_routing_keys_abort_before_any_repair(self, tmp_path):
        root_a, root_b = tmp_path / 'a', tmp_path / 'b'
        for r in (root_a, root_b):
            r.mkdir()
        targets = [
            WorkspaceTarget(root=root_a, label='one', workspace_id='ws-dup'),
            WorkspaceTarget(root=root_b, label='two', workspace_id='ws-dup'),
        ]
        with pytest.raises(ValueError, match='duplicate workspace ids'):
            run_fix(
                checks=[], memory_stats={}, config=SimpleNamespace(),
                targets=targets, yes=True, dry_run=True,
            )

    def test_unique_display_names_keep_plain_labels(self, tmp_path):
        from daecore.cli.daemon_commands import _doctor_workspace_targets

        ws_a = tmp_path / 'alpha'
        ws_b = tmp_path / 'beta'
        ws_a.mkdir()
        ws_b.mkdir()
        _register(ws_a, 'alpha')
        _register(ws_b, 'beta')

        targets = _doctor_workspace_targets(SimpleNamespace(project_root=None))
        assert sorted(t.label for t in targets) == ['alpha', 'beta']


class TestDoctorGlobalConfigIdentity:
    def test_malformed_cwd_toml_cannot_abort_the_global_report(self, tmp_path, monkeypatch):
        """Doctor's config identity is the daecore home, not the invocation
        directory — a foreign cwd's broken daecore.toml previously failed the
        whole supposedly-global report."""
        from daecore.cli.daemon_commands import _doctor_global_config

        foreign = tmp_path / 'foreign'
        foreign.mkdir()
        (foreign / 'daecore.toml').write_text('this is [not to=ml', encoding='utf-8')
        monkeypatch.chdir(foreign)

        config = _doctor_global_config(SimpleNamespace(config=None, project_root=None))
        assert config is not None

    def test_cwd_toml_settings_do_not_govern_the_global_report(self, tmp_path, monkeypatch):
        from daecore.cli.daemon_commands import _doctor_global_config

        opinionated = tmp_path / 'opinionated'
        opinionated.mkdir()
        (opinionated / 'daecore.toml').write_text(
            '[recall.cross_workspace]\ndefault = "all"\n', encoding='utf-8',
        )
        monkeypatch.chdir(opinionated)

        config = _doctor_global_config(SimpleNamespace(config=None, project_root=None))
        assert config.cross_workspace.default != 'all'

    def test_explicit_project_root_still_reads_the_authority(self, tmp_path, monkeypatch):
        """`--project-root` scopes the report's view to that root, but the
        installation settings still come from the configuration authority —
        a repository-local daecore.toml is inert and cannot fork them."""
        from daecore.cli.daemon_commands import _doctor_global_config
        from tests._authority_fixtures import write_authority

        home = tmp_path / 'home'
        home.mkdir()
        monkeypatch.setenv('DAECORE_HOME', str(home))
        write_authority(
            home, top_level='[recall.cross_workspace]\ndefault = "all"',
        )
        root = tmp_path / 'pinned'
        root.mkdir()
        (root / 'daecore.toml').write_text(
            '[recall.cross_workspace]\ndefault = "active"\n\n'
            '[[sources]]\nname = "docs"\npath = "docs"\n',
            encoding='utf-8',
        )
        config = _doctor_global_config(
            SimpleNamespace(config=None, project_root=str(root))
        )
        assert config.cross_workspace.default == 'all'


class TestPerTargetDispatch:
    def _mini_registry(self, seen: dict):
        def _check_global(config):
            seen.setdefault('global', []).append(config)
            return DoctorFinding('config', 'OK', 'global ran')

        def _check_ws(project_root):
            seen.setdefault('ws', []).append(project_root)
            return DoctorFinding('salience-relay', 'WARN', f'ran at {project_root}')

        def _check_ws_cfg(config, project_root):
            seen.setdefault('ws_cfg', []).append(project_root)
            return DoctorFinding('setup-template-drift', 'OK', 'ran')

        def _check_none():
            return DoctorFinding('python', 'OK', 'ran')

        return (
            ('config', _check_global, ARG_CONFIG),
            ('salience-relay', _check_ws, ARG_PROJECT_ROOT),
            ('setup-template-drift', _check_ws_cfg, ARG_CONFIG_PROJECT_ROOT),
            ('python', _check_none, ARG_NONE),
        )

    def _run(self, monkeypatch, targets):
        from daecore.doctor import checks as checks_mod

        seen: dict = {}
        monkeypatch.setattr(checks_mod, 'CHECK_REGISTRY', self._mini_registry(seen))
        monkeypatch.setattr(checks_mod, '_memory_stats', lambda _config: {})
        findings, _stats = run_all_checks(SimpleNamespace(), targets)
        return findings, seen

    def test_workspace_checks_run_once_per_target_with_label(self, monkeypatch, tmp_path):
        a = tmp_path / 'a'
        b = tmp_path / 'b'
        a.mkdir()
        b.mkdir()
        targets = [WorkspaceTarget(root=a, label='alpha'), WorkspaceTarget(root=b, label='beta')]
        findings, seen = self._run(monkeypatch, targets)

        assert seen['ws'] == [a, b]
        assert seen['ws_cfg'] == [a, b]
        assert len(seen['global']) == 1

        relay = [f for f in findings if f.name == 'salience-relay']
        assert [f.workspace for f in relay] == ['alpha', 'beta']
        global_rows = [f for f in findings if f.name in ('config', 'python')]
        assert all(f.workspace is None for f in global_rows)

    def test_single_unlabeled_target_stamps_nothing(self, monkeypatch, tmp_path):
        targets = [WorkspaceTarget(root=tmp_path)]
        findings, seen = self._run(monkeypatch, targets)
        assert seen['ws'] == [tmp_path]
        assert all(f.workspace is None for f in findings)

    def test_empty_targets_refused(self, monkeypatch):
        with pytest.raises(ValueError):
            run_all_checks(SimpleNamespace(), [])

    def test_config_project_root_checks_get_a_root_scoped_authority_config(
        self, monkeypatch, tmp_path,
    ):
        """A per-workspace check runs under a config resolved FOR its root
        (never the object passed for global checks), and that config carries
        the authority's installation settings — the target's repository
        daecore.toml is inert."""
        from daecore.doctor import checks as checks_mod
        from tests._authority_fixtures import write_authority

        home = tmp_path / 'home'
        home.mkdir()
        monkeypatch.setenv('DAECORE_HOME', str(home))
        write_authority(
            home, top_level='[recall.cross_workspace]\ndefault = "all"',
        )
        root = tmp_path / 'ws'
        root.mkdir()
        (root / 'daecore.toml').write_text(
            '[recall.cross_workspace]\ndefault = "active"\n\n'
            '[[sources]]\nname = "docs"\npath = "docs"\n',
            encoding='utf-8',
        )
        seen: dict = {}

        def _check_ws_cfg(config, project_root):
            seen['config'] = config
            return DoctorFinding('setup-template-drift', 'OK', 'ran')

        monkeypatch.setattr(checks_mod, 'CHECK_REGISTRY', (
            ('setup-template-drift', _check_ws_cfg, ARG_CONFIG_PROJECT_ROOT),
        ))
        monkeypatch.setattr(checks_mod, '_memory_stats', lambda _config: {})
        global_config = SimpleNamespace()  # what cmd_doctor would pass
        run_all_checks(global_config, [WorkspaceTarget(root=root, label='ws')])

        assert seen['config'] is not global_config
        assert seen['config'].cross_workspace.default == 'all'

    def test_broken_repo_toml_is_inert_for_workspace_checks(
        self, monkeypatch, tmp_path,
    ):
        """A malformed repository daecore.toml cannot fail a workspace's
        checks: repo-local configuration is never read. The analogous
        failure surface is the installation's configuration authority,
        whose invalidity fails the report globally, not per target."""
        from daecore.doctor import checks as checks_mod

        healthy = tmp_path / 'healthy'
        broken = tmp_path / 'broken'
        healthy.mkdir()
        broken.mkdir()
        (broken / 'daecore.toml').write_text('this is [not to=ml', encoding='utf-8')
        seen: dict = {}

        def _check_ws_cfg(config, project_root):
            seen.setdefault('ran_at', []).append(project_root)
            return DoctorFinding('setup-template-drift', 'OK', 'ran')

        monkeypatch.setattr(checks_mod, 'CHECK_REGISTRY', (
            ('setup-template-drift', _check_ws_cfg, ARG_CONFIG_PROJECT_ROOT),
        ))
        monkeypatch.setattr(checks_mod, '_memory_stats', lambda _config: {})
        findings, _stats = run_all_checks(SimpleNamespace(), [
            WorkspaceTarget(root=healthy, label='healthy'),
            WorkspaceTarget(root=broken, label='broken'),
        ])

        assert seen['ran_at'] == [healthy, broken]
        assert [f for f in findings if f.status == 'FAIL'] == []

    @pytest.mark.usefixtures('generation_publication_authority')
    def test_index_checks_share_one_generation_snapshot(self, monkeypatch, tmp_path):
        from daecore import storage
        from daecore.doctor import checks as checks_mod
        from daecore.storage import index_generations as gens

        index_base = tmp_path / 'index.db'

        def _make_generation(path: Path, marker: str) -> None:
            conn = storage.open_db(path)
            try:
                conn.execute('CREATE TABLE marker (value TEXT)')
                conn.execute('INSERT INTO marker VALUES (?)', (marker,))
                conn.commit()
            finally:
                conn.close()

        generation_one = gens.begin_generation(index_base)
        _make_generation(generation_one, 'one')
        gens.commit_generation(index_base, generation_one)
        generation_two = gens.begin_generation(index_base)
        _make_generation(generation_two, 'two')
        seen: list[Path] = []

        def _check_index(config):
            seen.append(gens.resolve_index_path(config.index_path))
            gens.commit_generation(index_base, generation_two)
            return DoctorFinding('index', 'OK', 'ran')

        def _read_snapshot(name):
            def _check(config):
                seen.append(Path(config.index_path))
                return DoctorFinding(name, 'OK', 'ran')
            return _check

        monkeypatch.setattr(checks_mod, 'CHECK_REGISTRY', (
            ('index', _check_index, ARG_CONFIG),
            ('schema', _read_snapshot('schema'), ARG_CONFIG),
            ('workspace-registry', _read_snapshot('workspace-registry'), ARG_CONFIG),
            ('plaintext-at-rest', _read_snapshot('plaintext-at-rest'), ARG_CONFIG),
        ))
        monkeypatch.setattr(checks_mod, '_memory_stats', lambda _config: {})
        config = SimpleNamespace(index_path=index_base)

        run_all_checks(config, [WorkspaceTarget(root=tmp_path)])

        assert seen == [generation_one, generation_one, generation_one, generation_one]

    @pytest.mark.usefixtures('generation_publication_authority')
    def test_index_checks_keep_legacy_snapshot_during_first_generation_publish(
        self,
        monkeypatch,
        tmp_path,
    ):
        from daecore import storage
        from daecore.doctor import checks as checks_mod
        from daecore.doctor.checks.index import _check_index, _check_schema
        from daecore.storage import index_generations as gens

        index_base = tmp_path / 'index.db'

        def _make_index(path: Path) -> None:
            conn = storage.open_db(path)
            try:
                storage.init_schema(conn)
                storage.set_meta(conn, 'embedder_model', storage.EMBED_MODEL)
                storage.set_meta(conn, 'embedder_dim', str(storage.EMBED_DIM))
                conn.commit()
            finally:
                conn.close()

        _make_index(index_base)
        generation = gens.begin_generation(index_base)
        _make_index(generation)
        opened: list[Path] = []
        real_open_db = storage.open_db

        def _tracked_open(path, *args, **kwargs):
            opened.append(Path(path))
            return real_open_db(path, *args, **kwargs)

        def _publish_after_index(config):
            finding = _check_index(config)
            gens.commit_generation(index_base, generation)
            return finding

        monkeypatch.setattr(storage, 'open_db', _tracked_open)
        monkeypatch.setattr(checks_mod, 'CHECK_REGISTRY', (
            ('index', _publish_after_index, ARG_CONFIG),
            ('schema', _check_schema, ARG_CONFIG),
        ))
        monkeypatch.setattr(checks_mod, '_memory_stats', lambda _config: {})
        config = SimpleNamespace(
            index_path=index_base,
            embedder_model=storage.EMBED_MODEL,
        )

        findings, _ = run_all_checks(config, [WorkspaceTarget(root=tmp_path)])

        assert opened[0] == index_base
        drift = [f for f in findings if f.name == 'index' and f.status == 'FAIL']
        assert len(drift) == 1
        assert 'changed during doctor' in drift[0].message


class TestWorkspaceLabelSerialization:
    def test_json_row_carries_workspace_when_present(self):
        row = _serialize_finding(
            DoctorFinding('salience-relay', 'WARN', 'msg', workspace='alpha')
        )
        assert row['workspace'] == 'alpha'

    def test_json_row_omits_workspace_when_absent(self):
        row = _serialize_finding(DoctorFinding('python', 'OK', 'msg'))
        assert 'workspace' not in row

    def test_row_label_helper_suffixes_workspace(self):
        from daecore.cli.daemon_commands import _finding_row_label

        plain = DoctorFinding('python', 'OK', 'msg')
        labeled = DoctorFinding('salience-relay', 'WARN', 'msg', workspace='alpha')
        assert _finding_row_label(plain) == 'python'
        assert _finding_row_label(labeled) == 'salience relay (alpha)'
