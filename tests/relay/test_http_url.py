"""HTTP endpoint formatting stays valid for every supported loopback bind."""
from __future__ import annotations

import pytest

from daecore.relay_support.protocol import http_url


@pytest.mark.parametrize(
    ('host', 'expected'),
    [
        ('127.0.0.1', 'https://127.0.0.1:7424/mcp'),
        ('localhost', 'https://localhost:7424/mcp'),
        ('::1', 'https://[::1]:7424/mcp'),
        ('[::1]', 'https://[::1]:7424/mcp'),
    ],
)
def test_http_url_brackets_an_ipv6_host_exactly_once(host, expected):
    assert http_url(host, 7424, '/mcp') == expected


def test_endpoint_path_must_be_absolute():
    with pytest.raises(ValueError, match='start with /'):
        http_url('127.0.0.1', 7424, 'mcp')
