"""Every build of Core takes its build tools from one hashed list."""
import re
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

REPO = Path(__file__).resolve().parents[2]
LOCK = REPO / 'core/build-tools.lock'
PROJECT = tomllib.loads((REPO / 'core/pyproject.toml').read_text(encoding='utf-8'))


def _pins(path):
    """Each package's version. A package without a hash would stop the build, so it fails here first."""
    lines = [line for line in path.read_text(encoding='utf-8').splitlines() if not line.startswith('#')]
    pins = {}
    for entry in re.split(r'\n(?=\S)', '\n'.join(lines).strip()):
        requirement, *hashes = entry.replace('\\\n', '').split('--hash=sha256:')
        assert hashes and all(re.fullmatch(r'[0-9a-f]{64}', digest.strip()) for digest in hashes), requirement
        pin = Requirement(requirement)
        version, = pin.specifier
        assert version.operator == '=='
        pins[pin.name] = version.version
    return pins


def test_the_list_satisfies_every_declared_build_requirement():
    pins = _pins(LOCK)
    declared = [Requirement(line) for line in PROJECT['build-system']['requires']]
    assert {requirement.name for requirement in declared} < pins.keys()
    for requirement in declared:
        assert requirement.specifier.contains(pins[requirement.name]), requirement
    # maturin asks for this one itself on a machine without Rust.
    assert 'puccinialin' in pins


def test_the_wheel_builder_accepts_only_the_listed_tools():
    frontend = PROJECT['tool']['cibuildwheel']['build-frontend']
    assert frontend == {'name': 'uv', 'args': ['--build-constraints', 'core/build-tools.lock', '--require-hashes']}
    # The uv that applies the list is the one a source update applies it with.
    builder = _pins(REPO / '.github/cibuildwheel.lock')
    assert builder['uv'] == _pins(REPO / 'src/daecore/_release/tools.lock')['uv']


def test_the_list_is_part_of_what_a_core_is_built_from():
    """New tools build a new Core: the wheel cache and a source update's kept Core both follow this declaration."""
    assert LOCK.name in PROJECT['tool']['daecore-core']['build-inputs']
    assert {'path': LOCK.name, 'format': 'sdist'} in PROJECT['tool']['maturin']['include']
