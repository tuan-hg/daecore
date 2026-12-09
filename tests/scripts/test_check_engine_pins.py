"""The engine-pin check reads the build file's real constants and compares within a release line."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.ci

LISTING = (
    'aaaa000000000000000000000000000000000000\trefs/tags/v4.17.0\n'
    '1111111111111111111111111111111111111111\trefs/tags/v4.17.0^{}\n'
    '2222222222222222222222222222222222222222\trefs/tags/v4.21.0\n'
    '3333333333333333333333333333333333333333\trefs/tags/v5.0.0-rc\n'
)
RECIPE = (
    'sources:\n'
    '  3.6.5: # EOL - retain as the most recent 3.x\n'
    '    url: "https://example.invalid/openssl-3.6.5.tar.gz"\n'
    '  "3.5.10":\n'
    '    sha256: 00\n'
)
PINS = {'driver': '0.6.5', 'cipher_commit': '2' * 40, 'openssl': '3.5.10'}


@pytest.fixture(scope='module')
def check():
    spec = importlib.util.spec_from_file_location('check_engine_pins', ROOT / 'scripts/check_engine_pins.py')
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_build_file_still_names_its_three_sources_in_a_readable_form(check) -> None:
    pins = check.pinned(check.BUILD.read_text(encoding='utf-8'))
    assert set(pins) == {'driver', 'cipher_commit', 'openssl'}
    assert len(pins['cipher_commit']) == 40 and check.version(pins['driver']) and check.version(pins['openssl'])


def test_a_renamed_or_reshaped_source_is_refused_not_skipped(check) -> None:
    with pytest.raises(ValueError, match='no longer names its sources'):
        check.pinned("WRAPPER = ('https://example.invalid/other.zip', '00')\n"
                     "CIPHER = ('https://example.invalid/tar.gz/main', '00')\nOPENSSL = 'openssl/3.5.10'\n")
    with pytest.raises(KeyError):
        check.pinned("WRAPPER = ('https://example.invalid/sqlcipher3-0.6.5.tar.gz', '00')\n")


def test_upstream_listings_are_read_and_an_unreadable_one_is_an_error(check) -> None:
    tags = check.release_tags(LISTING)
    # An annotated tag's own id is not the source commit; the peeled line is.
    assert tags == {(4, 17, 0): '1' * 40, (4, 21, 0): '2' * 40}
    assert check.recipe_versions(RECIPE) == [(3, 5, 10), (3, 6, 5)]
    with pytest.raises(ValueError):
        check.release_tags('')
    with pytest.raises(ValueError):
        check.recipe_versions('sources: {}\n')


def test_current_pins_pass_and_a_newer_series_is_not_a_failure(check) -> None:
    tags = check.release_tags(LISTING) | {(5, 0, 0): '4' * 40}
    behind, notes = check.compare(PINS, '0.6.5', tags, check.recipe_versions(RECIPE))
    assert behind == []
    assert notes == ['SQLCipher 5.0.0 starts a new major line']


@pytest.mark.parametrize(('pins', 'expected'), [
    ({**PINS, 'driver': '0.6.2'}, 'sqlcipher3 0.6.2 is pinned; 0.6.5 is released'),
    ({**PINS, 'cipher_commit': '1' * 40}, 'SQLCipher 4.17.0 is pinned; 4.21.0 is released'),
    ({**PINS, 'cipher_commit': '9' * 40}, 'the pinned SQLCipher commit 999999999999 is not a release tag'),
    ({**PINS, 'openssl': '3.5.8'}, 'OpenSSL 3.5.8 is pinned; Conan Center offers 3.5.10'),
])
def test_each_pin_behind_its_own_line_is_reported(check, pins, expected) -> None:
    behind, _ = check.compare(pins, '0.6.5', check.release_tags(LISTING), check.recipe_versions(RECIPE))
    assert behind == [expected]
