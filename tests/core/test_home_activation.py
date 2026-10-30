"""Exact, atomic POSIX activation for a relocated Daecore home."""
from __future__ import annotations

import hashlib
import shlex
import sys
from types import SimpleNamespace

import pytest

from daecore.home_activation import apply_activation, restore_activation


@pytest.mark.parametrize('internal', [False, True])
def test_posix_relocation_moves_only_internal_model_setting(tmp_path, monkeypatch, isolated_home_profiles, internal):
    import os

    from daecore import home_activation

    source, target = tmp_path / 'source', tmp_path / 'target'
    model = source / 'custom-models' if internal else tmp_path / 'shared-models'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(model))
    before = b'# original profile\r\nexport KEEP=unchanged\r\n'
    for name in ('.bashrc', '.zshrc'):
        (isolated_home_profiles / name).write_bytes(before)
    plan = home_activation.plan_relocation_activation(source, target)
    assert not plan.blocked
    plan = home_activation.activation_plan_from_payload(home_activation.activation_plan_payload(plan), target=target)
    apply_activation(plan)
    home_activation.bind_process_home(plan)
    expected = target / 'custom-models' if internal else model
    assert os.environ['DAECORE_MODELS_HOME'] == str(expected)
    assert (plan.model_home is not None) is internal
    if internal:
        assert str(expected) in (isolated_home_profiles / '.bashrc').read_text(encoding='utf-8')
        next_plan = home_activation.plan_relocation_activation(target, tmp_path / 'third')
        assert next_plan.model_home.predecessor == str(expected)
    restore_activation(plan)
    home_activation.bind_process_home(plan, restore=True, source=source)
    assert os.environ['DAECORE_MODELS_HOME'] == str(model)
    assert os.environ['DAECORE_HOME'] == str(source)
    assert all((isolated_home_profiles / name).read_bytes() == before for name in ('.bashrc', '.zshrc'))


@pytest.mark.parametrize('failure', [None, 'before-model', 'after-model'])
def test_windows_relocation_restores_both_settings_after_partial_activation(tmp_path, windows_home, monkeypatch, failure):
    import winreg

    from daecore import home_activation

    source, target = tmp_path / 'source', tmp_path / 'target'
    model = source / 'custom-models'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(model))
    windows_home.update(value=(str(source), 2), model_value=(str(model), 2))
    before = dict(windows_home)
    plan = home_activation.plan_relocation_activation(source, target)
    assert not plan.blocked
    captured = home_activation.activation_plan_from_payload(home_activation.activation_plan_payload(plan), target=target)
    write = winreg.SetValueEx

    def interrupted(key, name, *args):
        if name == 'DAECORE_MODELS_HOME' and failure == 'before-model':
            raise OSError('interrupted')
        write(key, name, *args)
        if name == 'DAECORE_MODELS_HOME' and failure == 'after-model':
            raise OSError('interrupted')

    monkeypatch.setattr(winreg, 'SetValueEx', interrupted)
    if failure:
        with pytest.raises(home_activation.ActivationError, match='interrupted'):
            apply_activation(captured)
    else:
        apply_activation(captured)
        assert windows_home['model_value'] == (str(target / 'custom-models'), 1)
    monkeypatch.setattr(winreg, 'SetValueEx', write)
    restore_activation(captured)
    assert windows_home == before


def test_relocation_refuses_conflicting_model_locations_before_changes(tmp_path, windows_home, monkeypatch):
    from daecore import home_activation

    source = tmp_path / 'source'
    windows_home['model_value'] = (str(source / 'one'), 1)
    monkeypatch.setenv('DAECORE_MODELS_HOME', str(source / 'two'))
    before = dict(windows_home)
    plan = home_activation.plan_relocation_activation(source, tmp_path / 'target')
    assert plan.blocked and 'disagree' in plan.detail
    assert windows_home == before


@pytest.mark.parametrize('process_value', [None, '', '   '])
@pytest.mark.parametrize('persistent_directory', ['models', 'custom-models'])
def test_implicit_process_model_home_is_distinct_from_persistent_authority(
    tmp_path, windows_home, monkeypatch, process_value, persistent_directory,
):
    import os

    from daecore import home_activation
    from daecore.paths import models_home

    source, target = tmp_path / 'source', tmp_path / 'target'
    monkeypatch.setenv('DAECORE_HOME', str(source))
    if process_value is None:
        monkeypatch.delenv('DAECORE_MODELS_HOME', raising=False)
    else:
        monkeypatch.setenv('DAECORE_MODELS_HOME', process_value)
    windows_home['model_value'] = (str(source / persistent_directory), 1)
    before = dict(windows_home)
    assert models_home() == source / 'models'
    plan = home_activation.plan_relocation_activation(source, target)
    if persistent_directory != 'models':
        assert plan.blocked and 'disagree' in plan.detail
        assert windows_home == before
        assert os.environ.get('DAECORE_MODELS_HOME') == process_value
        return
    assert not plan.blocked
    plan = home_activation.activation_plan_from_payload(home_activation.activation_plan_payload(plan), target=target)
    apply_activation(plan)
    home_activation.bind_process_home(plan)
    assert models_home() == target / 'models'
    assert os.environ.get('DAECORE_MODELS_HOME') == process_value
    restore_activation(plan)
    home_activation.bind_process_home(plan, restore=True, source=source)
    assert models_home() == source / 'models'
    assert os.environ.get('DAECORE_MODELS_HOME') == process_value
    assert windows_home == before


def _preimage(path):
    from daecore.home_activation import ActivationPreimage

    body = path.read_bytes()
    return ActivationPreimage(
        path=path,
        existed=True,
        sha256=hashlib.sha256(body).hexdigest(),
        body=body,
    )


def _plan(preimages, intended):
    from daecore.home_activation import ActivationPlan

    return ActivationPlan(
        supported=True,
        writable=True,
        predecessor=None,
        intended=intended,
        targets=tuple(str(item.path) for item in preimages),
        detail='test activation',
        preimages=tuple(preimages),
    )


def test_posix_activation_quotes_the_path_and_preserves_unowned_exports(tmp_path, isolated_home_profiles):

    profile = tmp_path / '.bashrc'
    profile.write_text(
        'export DAECORE_HOME=/user-owned/value\nexport KEEP=this\n',
        encoding='utf-8',
    )
    intended = str(tmp_path / 'da"$HOME`touch nope`\'s data')
    plan = _plan((_preimage(profile),), intended)

    apply_activation(plan)

    body = profile.read_text(encoding='utf-8')
    assert 'export DAECORE_HOME=/user-owned/value' in body
    assert 'export KEEP=this' in body
    exports = [shlex.split(line) for line in body.splitlines() if line.startswith('export ')]
    assert ['export', f'DAECORE_HOME={intended}'] in exports


def test_posix_activation_restores_exact_preimages_after_a_partial_write(
    tmp_path,
    monkeypatch,
    isolated_home_profiles,
):
    from daecore import _atomic_file
    from daecore import home_activation as activation

    first = tmp_path / '.bashrc'
    second = tmp_path / '.zshrc'
    first.write_bytes(b'first\n')
    second.write_bytes(b'second\n')
    preimages = (_preimage(first), _preimage(second))
    real_write = _atomic_file.atomic_write_bytes
    calls = 0

    def fail_second(path, body):
        nonlocal calls
        calls += 1
        if calls == 2:
            return False
        return real_write(path, body)

    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', fail_second)

    with pytest.raises(activation.ActivationError, match='restored exactly'):
        apply_activation(_plan(preimages, '/new/home'))

    assert first.read_bytes() == b'first\n'
    assert second.read_bytes() == b'second\n'


def test_posix_activation_refuses_a_profile_changed_after_approval(tmp_path, isolated_home_profiles):
    from daecore import home_activation as activation

    profile = tmp_path / '.bashrc'
    profile.write_bytes(b'before\n')
    plan = _plan((_preimage(profile),), '/new/home')
    profile.write_bytes(b'changed\n')

    with pytest.raises(activation.ActivationError, match='changed after'):
        apply_activation(plan)

    assert profile.read_bytes() == b'changed\n'


def test_posix_activation_preserves_an_edit_between_profile_writes(tmp_path, monkeypatch, isolated_home_profiles):
    from daecore import _atomic_file, home_activation

    first, second = tmp_path / '.bashrc', tmp_path / '.zshrc'
    first.write_bytes(b'first\n')
    second.write_bytes(b'second\n')
    plan = _plan((_preimage(first), _preimage(second)), '/new/home')
    write = _atomic_file.atomic_write_bytes
    changed = b'changed while applying\n'

    def edit_after_first(path, body):
        result = write(path, body)
        if path == first:
            second.write_bytes(changed)
        return result

    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', edit_after_first)
    with pytest.raises(home_activation.ActivationError, match='changed after'):
        apply_activation(plan)
    assert first.read_bytes() == b'first\n'
    assert second.read_bytes() == changed


def test_posix_activation_refuses_a_malformed_owned_block(tmp_path, isolated_home_profiles):
    from daecore import home_activation as activation

    profile = tmp_path / '.bashrc'
    profile.write_text(
        '# >>> daecore home >>>\nexport DAECORE_HOME=/broken\n',
        encoding='utf-8',
    )

    before = profile.read_bytes()
    with pytest.raises(activation.ActivationError, match='malformed'):
        apply_activation(_plan((_preimage(profile),), '/new/home'))
    assert profile.read_bytes() == before


@pytest.fixture
def windows_home(monkeypatch):
    """Real activation functions against an isolated Windows registry API."""
    from daecore import home_activation

    state = {}

    class Key:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

    def query(_key, name):
        assert name in {'DAECORE_HOME', 'DAECORE_MODELS_HOME'}
        item = 'value' if name == 'DAECORE_HOME' else 'model_value'
        if item not in state:
            raise FileNotFoundError(name)
        return state[item]

    def write(_key, name, reserved, kind, value):
        assert name in {'DAECORE_HOME', 'DAECORE_MODELS_HOME'} and reserved == 0
        state['value' if name == 'DAECORE_HOME' else 'model_value'] = (value, kind)

    def delete(_key, name):
        assert name in {'DAECORE_HOME', 'DAECORE_MODELS_HOME'}
        item = 'value' if name == 'DAECORE_HOME' else 'model_value'
        if item not in state:
            raise FileNotFoundError(name)
        del state[item]

    monkeypatch.setitem(sys.modules, 'winreg', SimpleNamespace(
        OpenKey=lambda *args: Key(), QueryValueEx=query, SetValueEx=write,
        DeleteValue=delete, HKEY_CURRENT_USER=1, KEY_READ=2, KEY_WRITE=4,
        REG_SZ=1, REG_EXPAND_SZ=2,
    ))
    monkeypatch.setitem(sys.modules, 'ctypes', SimpleNamespace(
        windll=SimpleNamespace(user32=SimpleNamespace(SendMessageTimeoutW=lambda *_: None)),
    ))
    monkeypatch.setattr(home_activation, 'os', SimpleNamespace(name='nt'))
    return state


@pytest.mark.parametrize('predecessor', [None, ('', 1), ('C:/old', 1), ('%USERPROFILE%/old', 2)])
def test_windows_activation_restores_exact_value_and_type(tmp_path, windows_home, predecessor):
    from daecore import home_activation

    if predecessor is not None:
        windows_home['value'] = predecessor
    plan = home_activation.plan_activation(tmp_path / 'new')
    assert not plan.blocked
    plan = home_activation.activation_plan_from_payload(
        home_activation.activation_plan_payload(plan), target=tmp_path / 'new',
    )
    apply_activation(plan)
    assert windows_home['value'] == (str(tmp_path / 'new'), 1)
    restore_activation(plan)
    assert windows_home.get('value') == predecessor


@pytest.mark.parametrize('fault', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('after_write', [False, True])
def test_interrupted_activation_restores_every_attempted_profile(
    tmp_path, monkeypatch, isolated_home_profiles, fault, after_write,
):
    from daecore import _atomic_file

    first, second = tmp_path / '.bashrc', tmp_path / '.zshrc'
    first.write_bytes(b'first\n')
    second.write_bytes(b'second\n')
    plan = _plan((_preimage(first), _preimage(second)), '/new/home')
    real_write = _atomic_file.atomic_write_bytes
    calls = 0

    def interrupted_write(path, body):
        nonlocal calls
        calls += 1
        if calls == 2:
            if after_write:
                assert real_write(path, body)
            raise fault('interrupted profile write')
        return real_write(path, body)

    monkeypatch.setattr(_atomic_file, 'atomic_write_bytes', interrupted_write)
    with pytest.raises(fault, match='interrupted profile write'):
        apply_activation(plan)
    assert first.read_bytes() == b'first\n'
    assert second.read_bytes() == b'second\n'


def test_windows_rollback_preserves_a_later_owner_change(tmp_path, windows_home):
    from daecore import home_activation

    plan = home_activation.plan_activation(tmp_path / 'new')
    apply_activation(plan)
    windows_home['value'] = ('C:/chosen-later', 1)
    with pytest.raises(home_activation.ActivationError, match='changed'):
        restore_activation(plan)
    assert windows_home['value'] == ('C:/chosen-later', 1)


def test_posix_rollback_preserves_later_edits_and_restores_owned_profiles(
    isolated_home_profiles,
):
    from daecore import home_activation

    first = isolated_home_profiles / '.bashrc'
    second = isolated_home_profiles / '.zshrc'
    first.write_bytes(b'first\n')
    second.write_bytes(b'second\n')
    plan = home_activation.plan_activation(isolated_home_profiles / 'new')
    apply_activation(plan)
    foreign = first.read_bytes() + b'# a later edit\n'
    first.write_bytes(foreign)
    with pytest.raises(home_activation.ActivationError, match='changed'):
        restore_activation(plan)
    assert first.read_bytes() == foreign
    assert second.read_bytes() == b'second\n'


@pytest.mark.parametrize('damage', ['path', 'body', 'digest', 'platform', 'target', 'field'])
def test_captured_activation_rejects_unowned_or_damaged_preimages(
    isolated_home_profiles, tmp_path, damage,
):
    from daecore import home_activation

    profile = isolated_home_profiles / '.bashrc'
    profile.write_bytes(b'original\n')
    target = tmp_path / 'new'
    plan = home_activation.plan_activation(target)
    payload = home_activation.activation_plan_payload(plan)
    outsider = tmp_path / 'unowned-profile'
    outsider.write_bytes(b'keep')
    if damage == 'path':
        payload['profiles'][0]['path'] = str(outsider)
    elif damage == 'body':
        payload['profiles'][0]['body'] = 'not base64!'
    elif damage == 'digest':
        payload['profiles'][0]['sha256'] = '0' * 64
    elif damage == 'platform':
        payload['platform'] = 'nt'
    elif damage == 'target':
        payload['intended'] = str(tmp_path / 'different')
    else:
        payload['unexpected'] = True

    with pytest.raises(home_activation.ActivationError):
        home_activation.activation_plan_from_payload(payload, target=target)
    assert outsider.read_bytes() == b'keep'
    assert profile.read_bytes() == b'original\n'


def test_captured_activation_roundtrip_restores_a_created_profile(isolated_home_profiles):
    from daecore import home_activation

    first = isolated_home_profiles / '.bashrc'
    first.write_bytes(b'original\r\n')
    absent = isolated_home_profiles / '.zshrc'
    target = isolated_home_profiles / 'new'
    plan = home_activation.plan_activation(target)
    captured = home_activation.activation_plan_from_payload(
        home_activation.activation_plan_payload(plan), target=target,
    )
    apply_activation(captured)
    assert absent.is_file()
    restore_activation(captured)
    restore_activation(captured)
    assert first.read_bytes() == b'original\r\n'
    assert not absent.exists()
