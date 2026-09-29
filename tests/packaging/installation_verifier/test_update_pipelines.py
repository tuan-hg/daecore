from __future__ import annotations

import copy

import pytest
from installation_verifier import scenarios


def complete_pipeline():
    return {
        "schema": 1,
        "memory_records": 2,
        "corpus_chunks": 3,
        "valid_corpus_vectors": 3,
        "corpus_atoms": 3,
        "profile_mode": "cpu",
        "canonical_sha256": "a" * 64,
        "corpus_atoms_sha256": "7" * 64,
        "embedding_identity": {"model": "same"},
        "corpus_content_sha256": "b" * 64,
        "corpus_vectors_sha256": "c" * 64,
        "memory_vectors_sha256": "d" * 64,
        "classifier_current": True,
        "projection_matches": True,
        "maintenance_active": False,
        "drift": [],
        "pending_projection": 0,
        "pending_withdrawals": 0,
        "classifier_placements": [
            {
                "role": "write_classification",
                "expected_provider": "CPUExecutionProvider",
                "actual_provider": "CPUExecutionProvider",
            },
            {
                "role": "bulk_classification",
                "expected_provider": "CUDAExecutionProvider",
                "actual_provider": "CUDAExecutionProvider",
            },
        ],
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("canonical_sha256", "e" * 64),
        ("corpus_atoms_sha256", "e" * 64),
        ("corpus_atoms", 0),
        ("valid_corpus_vectors", 0),
        ("memory_records", 1),
        ("corpus_content_sha256", "e" * 64),
        ("corpus_vectors_sha256", "e" * 64),
        ("memory_vectors_sha256", "e" * 64),
        ("classifier_current", False),
        ("projection_matches", False),
        ("maintenance_active", True),
        ("drift", ["classifier"]),
        ("pending_projection", 1),
        ("pending_withdrawals", 1),
        ("classifier_placements", []),
    ],
)
def test_missing_or_divergent_pipeline_evidence_cannot_pass(field, value):
    before = complete_pipeline()
    after = copy.deepcopy(before)
    assert scenarios._update_pipelines_match(before, after)
    after[field] = value
    assert not scenarios._update_pipelines_match(before, after)
    after.pop(field)
    assert not scenarios._update_pipelines_match(before, after)


def test_embedding_change_still_requires_a_valid_vector_for_every_corpus_chunk():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after.update(embedding_identity={'model': 'new'}, valid_corpus_vectors=2)
    assert not scenarios._update_pipelines_match(before, after)


def test_silent_classifier_provider_fallback_cannot_qualify_acceleration():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after["classifier_placements"][1]["actual_provider"] = "CPUExecutionProvider"
    assert not scenarios._update_pipelines_match(before, after)


def test_embedding_change_can_replace_vectors_but_cannot_change_canonical_memory():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after.update(
        embedding_identity={"model": "new"},
        corpus_vectors_sha256="e" * 64,
        memory_vectors_sha256="f" * 64,
    )
    assert scenarios._update_pipelines_match(before, after)
    after["canonical_sha256"] = "e" * 64
    assert not scenarios._update_pipelines_match(before, after)


@pytest.mark.parametrize("defect", ["all_corpus_lost", "one_atom_lost"])
def test_embedding_change_cannot_hide_lost_corpus_content(defect):
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after["embedding_identity"] = {"model": "new"}
    if defect == "all_corpus_lost":
        after["corpus_chunks"] = 0
    else:
        after["corpus_atoms_sha256"] = "e" * 64
    assert not scenarios._update_pipelines_match(before, after)


def test_pipeline_probe_retries_only_generation_contention(monkeypatch):
    from installation_verifier import update_probe

    from daecore.storage.index_generations import GenerationLeaseHeldError

    attempts = []

    def read(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise GenerationLeaseHeldError('daemon startup owns the generation')
        return complete_pipeline()

    monkeypatch.setattr(update_probe, '_snapshot', read)
    monkeypatch.setattr(update_probe.time, 'sleep', lambda _seconds: None)
    assert update_probe.snapshot() == complete_pipeline()
    assert len(attempts) == 2
    def invalid(**_kwargs):
        raise ValueError('invalid evidence')

    monkeypatch.setattr(update_probe, '_snapshot', invalid)
    with pytest.raises(ValueError, match='invalid evidence'):
        update_probe.snapshot()

    def busy(**_kwargs):
        raise GenerationLeaseHeldError('still owned')

    clock = iter((0, 31))
    monkeypatch.setattr(update_probe.time, 'monotonic', lambda: next(clock))
    monkeypatch.setattr(update_probe, '_snapshot', busy)
    with pytest.raises(GenerationLeaseHeldError, match='still owned'):
        update_probe.snapshot()


@pytest.mark.parametrize('layout', ['single', 'overflow_parent_only', 'overflow_with_passages'])
def test_pipeline_probe_counts_real_corpus_atoms_across_stored_geometry(tmp_path, monkeypatch, layout):
    import hashlib

    from installation_verifier import update_probe

    from daecore import storage
    from daecore.chunking import HybridChunkGeometry
    from daecore.config.loader import load_config
    from tests._authority_fixtures import write_authority
    from tests._helpers.chunks import projected_chunk

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    (tmp_path / 'home').mkdir()
    write_authority(tmp_path / 'home')
    config = load_config()
    overflow = layout != 'single'
    chunk = projected_chunk('abcdefghijk')
    conn = storage.open_db(config.index_path)
    try:
        storage.init_schema(conn, embed_dim=storage.infer_embed_dim(config.embedder_model))
        if overflow:
            from types import SimpleNamespace

            geometry = HybridChunkGeometry(counter=SimpleNamespace(identity='characters', count_total=len), max_total_tokens=8).project([chunk])
            storage.stage_chunk_parent(conn, chunk=geometry.overflow_parents[0], now_epoch=1)
            if layout == 'overflow_with_passages':
                for passage in geometry.passages:
                    storage.insert_chunk(conn, chunk=passage, embedding=[0.125] * storage.infer_embed_dim(config.embedder_model), now_epoch=1)
        else:
            storage.insert_chunk(conn, chunk=chunk, embedding=[0.125] * storage.infer_embed_dim(config.embedder_model), now_epoch=1)
        conn.commit()
    finally:
        conn.close()
    evidence = update_probe.snapshot()
    assert evidence['corpus_atoms'] == 1
    assert evidence['corpus_parents'] == int(overflow)
    assert evidence['corpus_atoms_sha256'] != hashlib.sha256(b'[]').hexdigest()
    assert evidence['valid_corpus_vectors'] == evidence['corpus_chunks']
    # Baseline readback must not import a decoder introduced by the candidate.
    # It records an explicit unchecked count, never a success-shaped zero.
    import builtins

    original_import = builtins.__import__

    def without_candidate_decoder(name, *args, **kwargs):
        if name == 'daecore.storage.vector_encoding':
            raise ModuleNotFoundError(name)
        return original_import(name, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, '__import__', without_candidate_decoder)
        baseline = update_probe.snapshot(verify_vectors=False)
    assert baseline['valid_corpus_vectors'] is None
    assert baseline['corpus_atoms_sha256'] == evidence['corpus_atoms_sha256']
    assert baseline['corpus_vectors_sha256'] == evidence['corpus_vectors_sha256']
    if evidence['corpus_chunks']:
        import struct

        conn = storage.open_db(config.index_path)
        try:
            from daecore.storage.index_payloads import payloads

            row = conn.execute('SELECT rowid, embedding_ref FROM vec_chunks LIMIT 1').fetchone()
            rowid = row['rowid']
            vector = payloads(conn).read([row['embedding_ref']])[0]
            conn.execute('DELETE FROM vec_chunks WHERE rowid=?', (rowid,))
            conn.commit()
            assert update_probe.snapshot()['valid_corpus_vectors'] == evidence['corpus_chunks'] - 1
            poisoned = struct.pack('<f', float('nan')) + vector[4:]
            reference = payloads(conn).stage(poisoned)
            conn.execute('INSERT INTO vec_chunks(rowid, embedding_ref) VALUES (?, ?)', (rowid, reference))
            conn.commit()
            assert update_probe.snapshot()['valid_corpus_vectors'] == evidence['corpus_chunks'] - 1
        finally:
            conn.close()


@pytest.mark.usefixtures('canonical_store_authority')
@pytest.mark.parametrize('defect', ['links', 'statuses', 'orphan_links', 'orphan_statuses'])
@pytest.mark.parametrize('verify_vectors', [False, True])
def test_pipeline_probe_checks_real_memory_and_derived_projection(tmp_path, monkeypatch, defect, verify_vectors):
    import dataclasses
    import hashlib
    from contextlib import closing

    from installation_verifier import update_probe

    from daecore import storage
    from daecore.config.loader import load_config
    from daecore.documents import outline_document
    from daecore.memory.citations import CitationTarget, DocumentTarget, build_citation_entry
    from daecore.memory.index_projection import project_record
    from daecore.memory.store import MemoryStore
    from daecore.storage.documents import delete_memory_links, document_id
    from daecore.time_utils import utc_now
    from tests._authority_fixtures import write_authority
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    write_authority(home)
    config = load_config()
    text = '# Guide\n\nFollow these steps.\n'
    record = make_record('See [the guide](docs/guide.md).')
    record = dataclasses.replace(record, citations=[build_citation_entry(
        source_record=record, target=CitationTarget(
            id=document_id('ws-a', 'docs/guide.md'), content='', document=DocumentTarget(
                scope='ws-a', path='docs/guide.md', outline=outline_document(text, markdown=True),
                input_digest=hashlib.sha256(text.encode()).hexdigest(),
            ),
        ), source_quote=None, target_quote=None, now=utc_now(),
    )])
    with closing(MemoryStore(config)) as store:
        set_exact_record_state(store, [record])
    with closing(storage.open_db(config.index_path)) as conn:
        storage.init_schema(conn, embed_dim=storage.infer_embed_dim(config.embedder_model))
        project_record(conn, record, [0.125] * storage.infer_embed_dim(config.embedder_model))
        conn.commit()
    evidence = update_probe.snapshot(verify_vectors=verify_vectors)
    assert evidence['memory_records'] == 1
    assert evidence['projection_matches'] is True

    if defect.startswith('orphan_'):
        with closing(MemoryStore(config)) as store:
            set_exact_record_state(store, [])
    with closing(storage.open_db(config.index_path)) as conn:
        if defect.startswith('orphan_'):
            storage.delete_memory_chunk(conn, record.id)
        if defect in {'links', 'orphan_statuses'}:
            delete_memory_links(conn, record.id)
        else:
            conn.execute('DELETE FROM citation_statuses WHERE memory_id=?', (record.id,))
        conn.commit()
    assert update_probe.snapshot(verify_vectors=verify_vectors)['projection_matches'] is False


def test_frozen_source_keeps_the_repeat_update_independent_of_checkout_edits(tmp_path):
    import hashlib
    import io
    import json
    import tarfile

    from installation_verifier import equivalence

    source = tmp_path / "source"
    package = source / "src" / "daecore"
    package.mkdir(parents=True)
    code = b"value = 1\n"
    (package / "__init__.py").write_bytes(code)
    (source / "pyproject.toml").write_text('[project]\nname="daecore"\n')
    packages = tmp_path / "packages"
    packages.mkdir()
    archive = packages / "daecore.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        for name, payload in {
            "src/daecore/__init__.py": code,
            "pyproject.toml": (source / "pyproject.toml").read_bytes(),
        }.items():
            member = tarfile.TarInfo("daecore/" + name)
            member.size = len(payload)
            stream.addfile(member, io.BytesIO(payload))
    manifest = tmp_path / "custody.json"
    manifest.write_text(
        json.dumps(
            {
                "artifacts": {
                    "sdist": {
                        "filename": archive.name,
                        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                        "members": [
                            {
                                "path": "src/daecore/__init__.py",
                                "sha256": hashlib.sha256(code).hexdigest(),
                            }
                        ],
                    }
                }
            }
        )
    )
    frozen = equivalence.freeze_candidate_source(source, manifest, tmp_path / "frozen")
    (package / "__init__.py").write_text("value = 2\n")
    assert (frozen / "src" / "daecore" / "__init__.py").read_bytes() == code
    assert (frozen / "pyproject.toml").read_bytes() == (source / "pyproject.toml").read_bytes()
    with pytest.raises(ValueError, match="differs from its custody manifest"):
        equivalence.freeze_candidate_source(source, manifest, tmp_path / "rejected")
    archive.write_bytes(archive.read_bytes() + b'changed')
    with pytest.raises(ValueError, match="failed its custody verification"):
        equivalence.freeze_source_archive(manifest, tmp_path / "tampered")
