"""The daemon child accepts only valid listener ports."""
import pytest

from daecore.cli.parser import build_parser


@pytest.mark.parametrize('port', ['0', '65536', '-1'])
def test_serve_rejects_out_of_range_ports(port):
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(['serve', '--port', port])
    assert exc.value.code == 2


@pytest.mark.parametrize('port', ['1', '7424', '65535'])
def test_serve_accepts_publishable_ports(port):
    args = build_parser().parse_args(['serve', '--port', port])
    assert args.port == int(port)
