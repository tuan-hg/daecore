"""What a passing model check proves, so a later update can reuse it instead of testing again.

The fingerprint covers the configured models, the code the check runs, the relevance mappings it checks the reranker
against, the packages and interpreter it runs on, the execution profile and the GPU. Any change to those tests the
models again.
"""
from __future__ import annotations

import hashlib
import re
import sys
from collections.abc import Iterator
from pathlib import Path

from daecore import file_probe
from daecore.daemon.update import protocol as update_protocol

# Distributions the inference code imports to load and run models: the ONNX
# runtimes and NVIDIA libraries, the embedding and tokenizer libraries, and
# what they read models and devices through. The CUDA scorer holds its
# input files open through pywin32 on Windows.
MODEL_PACKAGES = ('onnxruntime', 'nvidia', 'pynvml', 'fastembed', 'tokenizers', 'numpy',
                  'huggingface-hub', 'transformers', 'torch', 'psutil', 'pywin32')


def _model_packages() -> list[tuple[str, str]]:
    """The installed model-loading distributions and every distribution
    they require, each with its version. Their code runs whenever a model
    loads; optional extras do not count."""
    import importlib.metadata

    def normalized(name) -> str:
        return re.sub(r"[-_.]+", "-", str(name or "")).lower()

    installed = {}
    for dist in importlib.metadata.distributions():
        try:
            # The first on the path is the one imports load.
            installed.setdefault(normalized(dist.metadata["Name"]), dist)
        except Exception:  # noqa: BLE001 - a package without metadata loads no model
            continue
    pending = [name for name in installed if name.startswith(MODEL_PACKAGES)]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen or name not in installed:
            continue
        seen.add(name)
        try:
            requirements = installed[name].requires or ()
        except Exception:  # noqa: BLE001 - unreadable requirements add nothing
            requirements = ()
        for requirement in requirements:
            if "extra" not in requirement.partition(";")[2]:
                pending.append(normalized(re.match(r"[A-Za-z0-9._-]*", requirement).group()))
    return sorted((name, installed[name].version) for name in seen)


def _module_file(root: Path, parts: tuple[str, ...]) -> Path | None:
    base = root.joinpath(*parts)
    return next((path for path in (base.with_suffix(".py"), base / "__init__.py") if file_probe.path_is_file(path)), None)


def _imported_names(source: bytes, package: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    """Every dotted name the imports in ``source`` reach, as parts."""
    import ast

    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (tuple(alias.name.split(".")) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            stem = (*(package[:len(package) - node.level + 1] if node.level else ()),
                    *(node.module.split(".") if node.module else ()))
            yield from ((*stem, alias.name) for alias in node.names)


def _model_code_sources() -> dict[str, bytes]:
    """The code and data a model check reads, by path: the preparation and
    every Daecore module it imports, directly or through another, with their
    packages; and, for the relevance-mapping check that setup and update
    inject into it, the packaged mapping catalog and the code that looks a
    reranker up in it. Operation admission governs publication of the
    installed choice, not model execution; its control-plane dependencies do
    not invalidate model proof. The choice and its reader remain part of the
    fingerprint."""
    import daecore

    root = Path(daecore.__file__).parent.parent
    preparation = _module_file(root, ("daecore", "inference", "model_preparation"))
    # A runtime without this source names nothing, and no check is reused.
    if preparation is None:
        return {}
    pending = list(filter(None, [preparation, _module_file(root, ("daecore", "retrieval", "prefix_selection"))]))
    seen = {}
    catalog = root / "daecore" / "data" / "rerank_calibration.json"
    if file_probe.path_is_file(catalog):
        seen[catalog] = catalog.read_bytes()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen[path] = source = path.read_bytes()
        for parts in _imported_names(source, path.relative_to(root).parent.parts):
            if parts[:1] != ("daecore",) or parts[:2] == ("daecore", "operations"):
                continue
            # Importing a module also runs every package above it.
            pending.extend(filter(None, (_module_file(root, parts[:end]) for end in range(1, len(parts) + 1))))
    return {path.relative_to(root).as_posix(): source for path, source in seen.items()}


def _version_evidence(source: bytes) -> bytes:
    """Only a release label may change without changing the code the models run.

    The cache records this label on the new lease even on reuse. If the
    version module gains executable logic, require the complete source again.
    """
    import ast

    label = re.search(rb'(?m)^__version__ = "([0-9]+\.[0-9]+\.[0-9]+)"\r?\n?\Z', source)
    if not label:
        return source
    module = ast.parse(source)
    if len(module.body) != 2 or ast.get_docstring(module) is None:
        return source
    match module.body[1]:
        case ast.Assign(targets=[ast.Name(id='__version__')], value=ast.Constant(value=value)) if (
            value == label[1].decode('ascii')
        ):
            # NUL cannot occur in a valid Python source file.
            return source[:label.start(1)] + b'\0' + source[label.end(1):]
    return source


def _model_code() -> str | None:
    """Digest of the code :func:`_model_code_sources` names, or ``None``
    when this runtime has none to read."""
    sources = _model_code_sources()
    if not sources:
        return None
    code = hashlib.sha256()
    for name, source in sorted(sources.items()):
        if name == 'daecore/_version.py':
            source = _version_evidence(source)
        code.update(name.encode("utf-8") + b"\0")
        code.update(hashlib.sha256(source).digest())
    return code.hexdigest()


def model_fingerprint(config, record, gpu) -> str | None:
    """Everything a passing model check proves: the configured models, the
    code the check runs, the packages and interpreter it runs on, the
    execution profile, and the GPU with its driver. ``None`` when the
    preparation source is absent, so nothing can show that the code is unchanged."""
    from daecore.classifier.installation import installed
    from daecore.retrieval.searcher import ranking_pipeline

    model_code = _model_code()
    if model_code is None:
        return None
    # Each update builds a fresh environment, so unrelated packages can move
    # between builds; only a change to one whose code runs as models load
    # tests again.
    return update_protocol.digest({
        "models": [str(config.embedder_model), str(config.reranker_model)],
        "classifier_requested": installed(),
        "model_code": model_code,
        # The ranking policy a relevance mapping binds, as the setup check computes it.
        "ranking_pipeline": ranking_pipeline(config.embedder_model),
        "packages": _model_packages(),
        "python": sys.version,
        "profile": [record.active_profile, record.active_runtime["distribution"], record.roles,
                    record.embedding_compatibility, record.acceleration_unfinished is None],
        "gpu": [gpu.detail, gpu.driver],
    })


__all__ = [
    'model_fingerprint',
]
