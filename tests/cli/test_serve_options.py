"""The daemon child accepts only valid listener ports."""
import pytest

from daecore.cli.parser.builder import build_parser


@pytest.mark.parametrize('port', ['0', '65536', '-1'])
def test_serve_rejects_out_of_range_ports(port):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(['serve', '--port', port])
    assert exc.value.code == 2


@pytest.mark.parametrize('port', ['1', '7424', '65535'])
def test_serve_accepts_publishable_ports(port):
    args = build_parser().parse_args(['serve', '--port', port])
    assert args.port == int(port)


@pytest.mark.parametrize('port', ['invalid', '0', '65536'])
def test_serve_rejects_an_invalid_environment_port_before_startup(monkeypatch, port):
    from daecore.cli.commands.serve import cmd_serve

    monkeypatch.setenv('DAECORE_DAEMON_PORT', port)
    monkeypatch.setattr(
        'daecore.daemon_process.serve.run_daemon',
        lambda **_k: pytest.fail('invalid port must stop before startup'),
    )

    with pytest.raises(ValueError, match='DAECORE_DAEMON_PORT must be'):
        cmd_serve(build_parser().parse_args(['serve']))
