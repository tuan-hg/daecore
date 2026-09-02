"""Every Daecore-owned process variable has one declared owner."""
from __future__ import annotations

from daecore import envconf
from tests.architecture import _census


def test_every_literal_daecore_environment_key_is_registered() -> None:
    used: set[str] = set()
    for path in _census.source_python_files():
        used.update(_census.literal_environment_keys_in_file(path))

    missing = sorted(used - set(envconf.REGISTRY))
    assert not missing, f"Daecore reads or writes unowned environment keys: {missing}"


def test_environment_census_covers_getenv_membership_and_named_constants(
    tmp_path,
) -> None:
    probe = tmp_path / 'probe.py'
    probe.write_text(
        "import os\n"
        "NAMED = 'DAECORE_NAMED'\n"
        "os.getenv('DAECORE_GETENV')\n"
        "'DAECORE_MEMBER' in os.environ\n"
        "os.environ[NAMED]\n"
        "child_env = {}\n"
        "child_env['DAECORE_CHILD'] = '1'\n",
        encoding='utf-8',
    )

    assert _census.literal_environment_keys_in_file(probe) == {
        'DAECORE_CHILD',
        'DAECORE_GETENV',
        'DAECORE_MEMBER',
        'DAECORE_NAMED',
    }
