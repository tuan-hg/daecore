"""HTTP endpoint formatting stays valid for every supported loopback bind."""
from __future__ import annotations

import pytest

from daecore._http_endpoint import http_url
from daecore.scripts import mcp_relay


@pytest.mark.parametrize(
    ('host', 'expected'),
    [
        ('127.0.0.1', 'http://127.0.0.1:7424/mcp'),
        ('localhost', 'http://localhost:7424/mcp'),
        ('::1', 'http://[::1]:7424/mcp'),
        ('[::1]', 'http://[::1]:7424/mcp'),
    ],
)
def test_package_and_native_free_relay_format_identical_urls(host, expected):
    assert http_url(host, 7424, '/mcp') == expected
    assert mcp_relay._http_url(host, 7424, '/mcp') == expected


def test_endpoint_path_must_be_absolute():
    with pytest.raises(ValueError, match='start with /'):
        http_url('127.0.0.1', 7424, 'mcp')
