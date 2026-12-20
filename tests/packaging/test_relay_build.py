"""A change to one Rust product must not quietly reuse or rebuild the other."""
import shutil
import tomllib
from pathlib import Path

import pytest
import relay_build

from daecore.package_build import (
    core_build_files,
    native_core_identity,
    native_relay_identity,
    source_tree_hash,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def tree(tmp_path):
    for path in core_build_files(ROOT / 'core'):
        dest = tmp_path / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    for folder in ('relay', 'filesystem'):
        shutil.copytree(ROOT / folder, tmp_path / folder, ignore=shutil.ignore_patterns('target', '__pycache__'))
    for item in ('src/daecore/relay.py', 'LICENSE', 'NOTICE', 'pyproject.toml', 'scripts/relay_source.py',
                 'scripts/relay_build.py', 'scripts/relay_artifact.py', 'scripts/relay_build_hook.py',
                 'scripts/relay_bundle.py'):
        dest = tmp_path / item
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / item, dest)
    return tmp_path


def test_each_build_owns_its_inputs(tree):
    # Exercise the production source-update identity, not a second list of core inputs.
    def identities():
        return native_core_identity(tree / 'core'), relay_build.identity(tree), native_relay_identity(tree)

    core, relay, local = identities()
    assert local and identities() == (core, relay, local)
    for name in ('core/Cargo.lock', 'core/src/lib.rs', 'filesystem/Cargo.lock', 'filesystem/src/main.rs',
                 'filesystem/Cargo.toml', 'filesystem/build.rs', 'filesystem/src/windows.rc', 'relay/Cargo.lock', 'relay/src/main.rs',
                 'relay/Cargo.toml', 'relay/contract.py', 'relay/bootstrap.py', 'relay/build.rs',
                 'relay/src/windows.rc', 'relay/rust-toolchain.toml', 'src/daecore/relay.py', 'relay/README.md'):
        path = tree / name
        content = path.read_bytes()
        path.write_bytes(content + b'\n')
        changed_core, changed_relay, changed_local = identities()
        assert (changed_core != core) == name.startswith('core/'), name
        assert (changed_relay != relay) == (not name.startswith('core/') and not name.endswith('.md')), name
        assert (changed_local != local) == (changed_relay != relay), name
        path.write_bytes(content)
    for script in (tree / 'scripts').glob('*.py'):
        content = script.read_bytes()
        before = source_tree_hash(str(tree))
        script.write_bytes(content + b'\n')
        assert source_tree_hash(str(tree)) != before, script.name
        assert (native_relay_identity(tree) != local) == (script.name != 'relay_build_hook.py'), script.name
        script.write_bytes(content)
    assert identities() == (core, relay, local)


def test_native_toolchains_are_independent_and_aligned(tree):
    pin = tree / 'relay/rust-toolchain.toml'
    core = tomllib.loads((tree / 'core/rust-toolchain.toml').read_text(encoding='utf-8'))
    assert relay_build.compiler(tree) == core['toolchain']['channel']
    pin.write_text('[toolchain]\nchannel = "1.0.0"\n', encoding='utf-8')
    with pytest.raises(ValueError, match='toolchain'):
        relay_build.check_pins(tree)


@pytest.mark.parametrize('shared', ['src/daecore/relay.py', 'LICENSE', 'NOTICE'])
def test_the_app_and_relay_both_notice_a_shared_input_change(tree, shared):
    app = source_tree_hash(str(tree))
    relay = relay_build.identity(tree)
    program = native_relay_identity(tree)
    core = native_core_identity(tree / 'core')
    path = tree / shared
    path.write_bytes(path.read_bytes() + b'\n')
    assert source_tree_hash(str(tree)) != app
    assert relay_build.identity(tree) != relay
    assert (native_relay_identity(tree) != program) == shared.endswith('relay.py')
    assert native_core_identity(tree / 'core') == core


def test_missing_or_undeclared_build_input_fails(tree):
    (tree / 'relay/src/added.rs').write_text('fn new() {}', encoding='utf-8')
    before = relay_build.identity(tree)
    (tree / 'relay/src/added.rs').unlink()
    assert before != relay_build.identity(tree)
    (tree / 'relay/build.rs').unlink()
    with pytest.raises(ValueError, match='build.rs'):
        relay_build.identity(tree)
