"""The public setup route selects its authority before it performs any work."""
import sys

import pytest

from daecore.cli.entry import main
from daecore.operations.context import current_operation_context


@pytest.mark.parametrize(('argv', 'expected', 'owner'), [
    (['--host', 'codex', '--yes'], 'daecore.cli.install', 'bootstrap'),
    (['--check'], 'daecore.cli.setup.check', 'hosts'),
    (['--refresh-templates', '--yes'], 'daecore.cli.setup', 'hosts'),
    (['--accelerator', 'cpu'], 'daecore.cli.setup.accelerator', 'profile'),
])
def test_setup_dispatch_uses_the_selected_workflow_and_authority(monkeypatch, argv, expected, owner):
    seen = []

    def run(selected):
        seen.append(selected)
        context = current_operation_context()
        assert context.descriptor.operation_type == expected
        if '--check' in argv:
            from daecore.operations.contract import Effect

            assert {claim.effect for claim in context.descriptor.authorities} == {Effect.OBSERVE}
        return 0

    monkeypatch.setattr('daecore.setup.bootstrap.run_install', run if owner == 'bootstrap' else lambda _: pytest.fail('full setup must not run'))
    monkeypatch.setattr('daecore.setup.cli.resolve_setup_plan', lambda opts, **_: run(opts) if owner == 'hosts' else pytest.fail('focused host setup must not run'))
    monkeypatch.setattr('daecore.daemon.profile_setup.configure_accelerator', run if owner == 'profile' else lambda _: pytest.fail('profile setup must not run'))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'setup', *argv])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    assert len(seen) == 1
    if owner == 'bootstrap':
        assert seen[0].host == ('codex',) and seen[0].yes
        assert callable(seen[0].commands.prepare_models)


@pytest.mark.parametrize('argv', [
    ['install'], ['setup', '--check', '--skip', 'doctor'],
    ['setup', '--guide', '--confirm-detected'], ['setup', '--accelerator', 'cpu', '--host', 'codex'],
    ['setup', '--check', '--refresh-templates'], ['setup', '--check', '--yes'],
])
def test_retired_route_and_mixed_modes_refuse_before_admission(monkeypatch, argv):
    monkeypatch.setattr('daecore.operations.runtime.operation_scope', lambda *a, **kw: pytest.fail('invalid usage reached admission'))
    monkeypatch.setattr(sys, 'argv', ['daecore', *argv])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 2


@pytest.mark.parametrize('mode', ['--guide', '--check'])
def test_setup_inspection_does_not_claim_a_release_notice(monkeypatch, mode, capsys):
    from daecore.operations import barriers

    if mode == '--guide':
        from tests._helpers.relay_install import select_bundled_runtime

        select_bundled_runtime()

    monkeypatch.setattr(barriers.installed(), 'recover_maintenance',
                        lambda **_: pytest.fail('inspection started maintenance recovery'))
    monkeypatch.setattr('daecore.setup.cli.resolve_setup_plan', lambda *a, **kw: 0)
    monkeypatch.setattr('daecore.cli.dispatch._maybe_release_notice', lambda *a: pytest.fail('read-only setup claimed a notice'))
    monkeypatch.setattr(sys, 'argv', ['daecore', 'setup', mode])
    with pytest.raises(SystemExit) as result:
        main()
    assert result.value.code == 0
    if mode == '--guide':
        assert '--managed' in capsys.readouterr().out


def test_guide_without_a_verified_connection_never_advertises_a_command(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['daecore', 'setup', '--guide'])
    with pytest.raises(SystemExit) as result:
        main()
    output = capsys.readouterr()
    assert result.value.code == 1
    assert 'No verified connection program' in output.err
    assert '--managed' not in output.out
