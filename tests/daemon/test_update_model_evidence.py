"""Only the package label on the current lease is immaterial to model execution."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

import daecore
from daecore.config import DEFAULT_EMBED_MODEL
from daecore.daemon.update import model_evidence


def _fingerprint():
    config = SimpleNamespace(embedder_model=DEFAULT_EMBED_MODEL, reranker_model='reranker')
    record = SimpleNamespace(active_profile='cpu', active_runtime={'distribution': 'cpu'}, roles={},
                             embedding_compatibility={}, acceleration_unfinished=None)
    result = model_evidence.model_fingerprint(config, record, SimpleNamespace(detail='cpu', driver=None))
    assert result
    return result


def test_changing_the_windows_cuda_file_reader_invalidates_model_evidence(tmp_path, monkeypatch):
    # The scorer opens its model and library through pywin32. Test the
    # distribution metadata on every platform without importing Windows code.
    def fingerprint(version):
        site = tmp_path / version
        info = site / f'pywin32-{version}.dist-info'
        info.mkdir(parents=True)
        (info / 'METADATA').write_text(
            f'Metadata-Version: 2.1\nName: pywin32\nVersion: {version}\n', encoding='utf-8')
        with monkeypatch.context() as patch:
            patch.syspath_prepend(str(site))
            return _fingerprint()

    assert fingerprint('311') != fingerprint('312')


def test_only_release_numbers_in_the_metadata_only_module_share_evidence(monkeypatch):
    version = Path(daecore.__file__).with_name('_version.py')
    read = Path.read_bytes

    def evidence(source):
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'read_bytes', lambda path: source if path == version else read(path))
            return _fingerprint()

    plain = b'"""Package label."""\n__version__ = "1.2.3"\n'
    other = plain.replace(b'1.2.3', b'1.2.4')
    label = evidence(plain)
    assert label == evidence(other)
    # Even identical extra logic might read the label. Require a new proof.
    logic = b'CHECK = True\n'
    assert evidence(logic + plain) != evidence(logic + other)
    assert evidence(plain + logic) != evidence(other + logic)
    assert evidence(plain.replace(b'1.2.3', b'1.2.3rc1')) != label
    assert evidence(plain.replace(b'__version__', b'MODEL_VERSION')) != label


def test_model_preparation_uses_the_package_label_only_for_the_lease(monkeypatch):
    # If a new loader depends on the release number, re-evaluate the reuse rule.
    root = Path(daecore.__file__).parent
    sources = {}
    read = Path.read_bytes

    def collect(path):
        content = read(path)
        if path.is_relative_to(root) and path.suffix == '.py':
            sources[path.relative_to(root.parent).as_posix()] = content
        return content

    monkeypatch.setattr(Path, 'read_bytes', collect)
    _fingerprint()
    users = set()
    assert 'daecore/_version.py' in sources
    for path, source in sources.items():
        if path == 'daecore/_version.py':
            continue
        module = ast.parse(source)
        reads = [node for node in ast.walk(module) if isinstance(node, ast.Name) and node.id == '__version__']
        if reads:
            assert path == 'daecore/inference/model/cache/__init__.py'
            lease, = [node for node in module.body
                      if isinstance(node, ast.FunctionDef) and node.name == '_publish_runtime_lease']
            assert len(reads) == 1 and reads[0] in ast.walk(lease)
        for node in ast.walk(module):
            if isinstance(node, ast.ImportFrom) and node.module in ('daecore', 'daecore._version'):
                if path != 'daecore/__init__.py' and any(alias.name == '__version__' for alias in node.names):
                    users.add(path)
            if (isinstance(node, ast.Attribute) and node.attr == '__version__'
                    and isinstance(node.value, ast.Name) and node.value.id == 'daecore'):
                pytest.fail(f'{path} reads the package version')
    assert users == {'daecore/inference/model/cache/__init__.py'}
