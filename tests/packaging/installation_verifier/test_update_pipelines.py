from __future__ import annotations

import copy
import json

import pytest
from installation_verifier import update_pipeline


def test_forward_update_checks_only_the_approved_additions_and_all_retained_vectors():
    before = complete_pipeline()
    additions = {"passages": {"new-passage": "1" * 64}, "parents": {}}
    retained = {key: before[key] for key in (
        "corpus_chunks", "corpus_parents", "corpus_atoms", "corpus_vectors_sha256",
        "corpus_content_sha256", "corpus_atoms_sha256",
    )}
    after = {**before, "corpus_chunks": 4, "valid_corpus_vectors": 4, "corpus_atoms": 4,
             "corpus_vectors_sha256": "4" * 64, "corpus_content_sha256": "5" * 64,
             "corpus_atoms_sha256": "6" * 64, "embedding_identity": {"schema_version": "new"},
             "addition_check": {"added": additions, "retained": retained, "added_atoms": 1}}
    assert update_pipeline.pipeline_problems(before, after, candidate=True, expected_additions=additions) == []
    for key in retained:
        broken = dict(retained)
        broken[key] = retained[key] + 1 if isinstance(retained[key], int) else "f" * 64
        bad = {**after, "addition_check": {**after["addition_check"], "retained": broken}}
        assert update_pipeline.pipeline_problems(before, bad, candidate=True, expected_additions=additions)
    for listed in ({"passages": {"other": "1" * 64}, "parents": {}},
                   {"passages": {"new-passage": "f" * 64}, "parents": {}}):
        assert update_pipeline.pipeline_problems(before, after, candidate=True, expected_additions=listed)
    assert update_pipeline.pipeline_problems(before, after, candidate=False)


def complete_pipeline():
    return {
        "schema": 5,
        "memory_records": 2,
        "memory_events": 2,
        "memory_chunks": 2,
        "records": {
            "mem_a": {"content": "1" * 64, "updated_at": "2" * 64},
            "mem_b": {"content": "3" * 64, "updated_at": "4" * 64},
        },
        "events": {
            "evt_a": {"event_type": "5" * 64},
            "evt_b": {"event_type": "6" * 64},
        },
        "event_order_sha256": "a1" * 32,
        # A held record is stored but absent from the served records.
        "stored_records": {"mem_a": "a2" * 32, "mem_b": "a3" * 32, "mem_held": "a4" * 32},
        "stored_events": ["a5" * 32, "a6" * 32],
        "record_holds_sha256": "a7" * 32,
        "corpus_rows_sha256": "a8" * 32,
        "corpus_parent_rows_sha256": "a9" * 32,
        "generation_pointer": {"generation": 1, "file": "index.db.gen-0001", "created_at": 1.0},
        "update_state_sha256": "b1" * 32,
        "pending_update_state_sha256": None,
        "profile_record_sha256": "b2" * 32,
        "rollback_pointer_present": True,
        "corpus_chunks": 3,
        "corpus_parents": 0,
        "valid_corpus_vectors": 3,
        "corpus_atoms": 3,
        "active_profile": "cpu.r1",
        "profile_mode": "cpu",
        "fingerprints": {"chunking": "8" * 64},
        "corpus_atoms_sha256": "7" * 64,
        "embedding_identity": {"model": "same"},
        "corpus_content_sha256": "b" * 64,
        "corpus_vectors_sha256": "c" * 64,
        "memory_vectors_sha256": "d" * 64,
        "projection_matches": True,
        "maintenance_active": False,
        "drift": [],
        "pending_projection": 0,
        "pending_withdrawals": 0,
        "classifier_installed": True,
        "classifier_placements": [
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
        ("corpus_atoms_sha256", "e" * 64),
        ("corpus_atoms", 2),
        ("corpus_parents", 1),
        ("corpus_chunks", 4),
        ("valid_corpus_vectors", 0),
        ("memory_records", 1),
        ("memory_events", 3),
        ("memory_chunks", 1),
        ("corpus_content_sha256", "e" * 64),
        ("corpus_vectors_sha256", "e" * 64),
        ("memory_vectors_sha256", "e" * 64),
        ("projection_matches", False),
        ("maintenance_active", True),
        ("drift", ["schema"]),
        ("pending_projection", 1),
        ("pending_withdrawals", 1),
        ("classifier_installed", None),
        ("classifier_placements", []),
        ("event_order_sha256", "e" * 64),
        ("stored_records", {"mem_a": "a2" * 32, "mem_b": "a3" * 32}),
    ],
)
def test_missing_or_divergent_pipeline_evidence_cannot_pass(field, value):
    before = complete_pipeline()
    after = copy.deepcopy(before)
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == []
    after[field] = value
    assert update_pipeline.pipeline_problems(before, after, candidate=True)
    after.pop(field)
    assert update_pipeline.pipeline_problems(before, after, candidate=True)


def test_every_changed_record_or_event_field_is_named():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after["records"]["mem_a"]["updated_at"] = "e" * 64
    del after["events"]["evt_b"]
    after["events"]["evt_c"] = {"event_type": "f" * 64}

    assert update_pipeline.pipeline_problems(before, after, candidate=True) == [
        "record mem_a changed ['updated_at']",
        "event evt_b is missing afterwards",
        "event evt_c appeared",
    ]


def test_embedding_change_still_requires_a_valid_vector_for_every_corpus_chunk():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after.update(embedding_identity={'model': 'new'}, valid_corpus_vectors=2)
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == [
        'some corpus vectors are missing or invalid',
    ]


def _two_model_pipeline():
    return {**complete_pipeline(), "classifier_installed": False, "classifier_placements": []}


def test_a_two_model_installation_owes_no_classifier_placement():
    before = _two_model_pipeline()
    assert update_pipeline.pipeline_problems(before, copy.deepcopy(before), candidate=True) == []


def test_an_update_cannot_lose_an_installed_classifier():
    assert update_pipeline.pipeline_problems(complete_pipeline(), _two_model_pipeline(), candidate=True) == [
        'the classifier choice changed',
    ]


def test_a_rollback_cannot_change_the_classifier_choice():
    before = complete_pipeline()
    before.update(valid_corpus_vectors=None, classifier_placements=None)
    assert update_pipeline.pipeline_problems(before, {**before, "classifier_installed": False}, candidate=False) == [
        'the classifier choice changed',
    ]


@pytest.mark.parametrize('record, chosen', [(None, False), ({'installed': False}, False), ({'installed': True}, True)])
def test_the_probe_reads_the_choice_from_the_file_every_runtime_keeps(monkeypatch, tmp_path, record, chosen):
    from installation_verifier import update_probe

    from daecore.classifier.installation import installation_path

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    if record is not None:
        installation_path().write_text(json.dumps(record), encoding='utf-8')
    assert update_probe._classifier_installed() is chosen


def test_placements_without_an_installed_classifier_cannot_pass():
    before = _two_model_pipeline()
    after = {**before, "classifier_placements": complete_pipeline()["classifier_placements"]}
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == [
        'classifier placements exist without an installed classifier',
    ]


def test_silent_classifier_provider_fallback_cannot_qualify_acceleration():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after["classifier_placements"][0]["actual_provider"] = "CPUExecutionProvider"
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == [
        'classifier placements do not match the selected profile',
    ]


def test_embedding_change_can_replace_vectors_but_cannot_change_canonical_memory():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after.update(
        embedding_identity={"model": "new"},
        corpus_vectors_sha256="e" * 64,
        memory_vectors_sha256="f" * 64,
    )
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == []
    after["records"]["mem_b"]["content"] = "e" * 64
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == [
        "record mem_b changed ['content']",
    ]


@pytest.mark.parametrize('change', ['held_bytes', 'embedding', 'invalid_vectors', 'provider'])
def test_cleanup_requires_exact_preservation_and_candidate_validity(change):
    before = complete_pipeline()
    after = copy.deepcopy(before)
    assert update_pipeline.unchanged_pipeline_problems(before, after) == []
    if change == 'held_bytes':
        after['stored_records']['mem_held'] = 'e' * 64
    elif change == 'embedding':
        after.update(embedding_identity={'model': 'changed'},
                     corpus_vectors_sha256='e' * 64, memory_vectors_sha256='f' * 64)
    elif change == 'invalid_vectors':
        after['valid_corpus_vectors'] = 0
    else:
        after['classifier_placements'][0]['actual_provider'] = 'unexpected provider'
    assert update_pipeline.unchanged_pipeline_problems(before, after)


@pytest.mark.parametrize("defect", ["all_corpus_lost", "one_atom_lost"])
def test_embedding_change_cannot_hide_lost_corpus_content(defect):
    before = complete_pipeline()
    after = copy.deepcopy(before)
    after["embedding_identity"] = {"model": "new"}
    if defect == "all_corpus_lost":
        after.update(corpus_chunks=0, valid_corpus_vectors=0)
    else:
        after["corpus_atoms_sha256"] = "e" * 64
    assert update_pipeline.pipeline_problems(before, after, candidate=True)


@pytest.mark.parametrize("field,value", [
    ("fingerprints", {"chunking": "e" * 64}),
    ("drift", ["schema"]),
    ("active_profile", "cuda.r1"),
    ("profile_mode", "cuda"),
    ("embedding_identity", {"model": "new"}),
    ("record_holds_sha256", "e" * 64),
    ("corpus_rows_sha256", "e" * 64),
    ("corpus_parent_rows_sha256", "e" * 64),
    ("generation_pointer", {"generation": 2, "file": "index.db.gen-0002", "created_at": 2.0}),
    ("update_state_sha256", "e" * 64),
    ("pending_update_state_sha256", "e" * 64),
    ("profile_record_sha256", None),
])
def test_a_restored_predecessor_must_equal_its_state_before_the_update(field, value):
    before = complete_pipeline()
    # The predecessor probe does not check vectors or place classifiers.
    before.update(valid_corpus_vectors=None, classifier_placements=None)
    after = copy.deepcopy(before)
    assert update_pipeline.pipeline_problems(before, after, candidate=False) == []
    after[field] = value
    assert f'{field} differs from the predecessor before the update' in (
        update_pipeline.pipeline_problems(before, after, candidate=False)
    )


@pytest.mark.parametrize("defect,problem", [
    ("record_bytes", "stored record mem_held changed its bytes"),
    ("event_bytes", "stored events changed their bytes or order"),
    ("event_rows_reordered", "stored events changed their bytes or order"),
    ("held_record_lost", "stored record mem_held is missing afterwards"),
    ("history_reordered", "the event history order changed"),
], ids=["record_bytes", "event_bytes", "event_rows_reordered", "held_record_lost", "history_reordered"])
def test_a_rollback_must_restore_stored_bytes_that_loading_could_normalize(defect, problem):
    before = complete_pipeline()
    after = copy.deepcopy(before)
    if defect == "record_bytes":
        after["stored_records"]["mem_held"] = "e" * 64
    elif defect == "event_bytes":
        after["stored_events"][0] = "e" * 64
    elif defect == "event_rows_reordered":
        after["stored_events"].reverse()
    elif defect == "held_record_lost":
        del after["stored_records"]["mem_held"]
    else:
        after["event_order_sha256"] = "e" * 64

    assert problem in update_pipeline.pipeline_problems(before, after, candidate=False)


def test_a_forward_update_may_rewrite_stored_bytes_and_identities_but_not_lose_records():
    before = complete_pipeline()
    after = copy.deepcopy(before)
    # A migration may rewrite payloads, and the update moves the selection.
    after["stored_records"] = {key: "e" * 64 for key in before["stored_records"]}
    after["stored_events"] = ["e" * 64, "f" * 64]
    after.update({key: "e" * 64 for key in update_pipeline._RESTORED_IDENTITIES})
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == []

    del after["stored_records"]["mem_held"]
    assert update_pipeline.pipeline_problems(before, after, candidate=True) == [
        "stored record mem_held is missing afterwards",
    ]


def test_the_receipt_view_of_a_readback_carries_no_field_maps():
    evidence = update_pipeline.pipeline_evidence(complete_pipeline())

    assert not {'records', 'events', 'stored_records', 'stored_events'} & evidence.keys()
    assert evidence['memory_records'] == 2
    assert evidence['generation_pointer']['generation'] == 1


def test_pipeline_probe_retries_only_generation_contention(monkeypatch):
    from installation_verifier import update_probe

    from daecore.storage.index.generations import GenerationLeaseHeldError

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


def test_the_probe_separates_added_passages_without_losing_a_retained_vector(tmp_path, monkeypatch):
    import hashlib
    from contextlib import closing

    from installation_verifier import update_probe

    from daecore.config import load_config
    from daecore.storage.index import chunk_projection, connections, model_policy
    from daecore.storage.index.payloads import payloads
    from daecore.storage.index.vector_encoding import pack_embedding
    from tests._authority_fixtures import write_authority
    from tests._helpers.chunks import projected_chunk

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    write_authority(home)
    cfg = load_config()
    width = model_policy.infer_embed_dim(cfg.embedder_model)
    previous = projected_chunk('unchanged text')
    added = projected_chunk('additional text', source_path='new.md')
    expected = {'passages': {chunk_projection.resolve_chunk_id(added): hashlib.sha256(b'"additional text"').hexdigest()}, 'parents': {}}
    with closing(connections.open_db(cfg.index_path)) as conn:
        chunk_projection.init_schema(conn, embed_dim=width)
        chunk_projection.insert_chunk(conn, chunk=previous, embedding=[0.25] * width, now_epoch=1)
        conn.commit()
        before = update_probe.snapshot()
        chunk_projection.insert_chunk(conn, chunk=added, embedding=[0.75] * width, now_epoch=2)
        conn.commit()
        actual = update_probe.snapshot(expected_additions=expected)['addition_check']
        assert actual['added'] == expected and actual['added_atoms'] == 1
        assert actual['retained'] == {key: before[key] for key in actual['retained']}
        # Change a retained vector to another valid vector of the right width.
        ref = payloads(conn).stage(pack_embedding([0.5] * width))
        conn.execute('UPDATE vec_chunks SET embedding_ref=? WHERE embedding_ref=?',
                     (ref, payloads(conn).stage(pack_embedding([0.25] * width))))
        assert conn.execute('SELECT changes()').fetchone()[0] == 1
        conn.commit()
        damaged = update_probe.snapshot(expected_additions=expected)
        assert damaged['valid_corpus_vectors'] == 2
        assert damaged['addition_check']['retained']['corpus_vectors_sha256'] != before['corpus_vectors_sha256']


@pytest.mark.parametrize('layout', ['current', 'predecessor_parent_only', 'predecessor_with_passages'])
def test_pipeline_probe_counts_real_corpus_atoms_across_stored_geometry(tmp_path, monkeypatch, layout):
    """A current index has no parent rows. A predecessor's, as an update starts from it and a rollback restores it,
    keeps an oversized unit whole as a parent row: that row is the atom, and its passages are not."""
    import hashlib

    from installation_verifier import update_probe

    from daecore.config import load_config
    from daecore.storage.index import chunk_projection, connections, model_policy
    from tests._authority_fixtures import write_authority
    from tests._helpers.chunks import projected_chunk

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    (tmp_path / 'home').mkdir()
    write_authority(tmp_path / 'home')
    config = load_config()
    overflow = layout != 'current'
    chunk = projected_chunk('abcdefghijk')
    conn = connections.open_db(config.index_path)
    try:
        chunk_projection.init_schema(conn, embed_dim=model_policy.infer_embed_dim(config.embedder_model))
        chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[0.125] * model_policy.infer_embed_dim(config.embedder_model), now_epoch=1)
        if overflow:
            # The predecessor's layout: the unit kept whole as a parent row, and its passage pointing at it.
            conn.execute('CREATE TABLE chunk_parents AS SELECT * FROM chunks')
            conn.execute('ALTER TABLE chunks ADD COLUMN parent_id TEXT')
            conn.execute("UPDATE chunks SET parent_id = 'parent'")
            if layout == 'predecessor_parent_only':
                conn.execute('DELETE FROM chunks')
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
        if name == 'daecore.storage.index.vector_encoding':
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

        conn = connections.open_db(config.index_path)
        try:
            from daecore.storage.index.payloads import payloads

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

    from daecore.config import load_config
    from daecore.documents.identity import document_id
    from daecore.documents.outline import outline_document
    from daecore.memory.index_projection import project_record
    from daecore.memory.records.citations import (
        CitationTarget,
        DocumentTarget,
        build_citation_entry,
    )
    from daecore.memory.store import MemoryStore
    from daecore.storage.index import chunk_projection, connections, model_policy
    from daecore.storage.index.memory_links import delete_memory_links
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
        ), source_quote=None, target_quote='Follow these steps.', now=utc_now(),
    )])
    with closing(MemoryStore(config)) as store:
        set_exact_record_state(store, [record])
    with closing(connections.open_db(config.index_path)) as conn:
        chunk_projection.init_schema(conn, embed_dim=model_policy.infer_embed_dim(config.embedder_model))
        project_record(conn, record, [0.125] * model_policy.infer_embed_dim(config.embedder_model))
        conn.commit()
    evidence = update_probe.snapshot(verify_vectors=verify_vectors)
    assert evidence['memory_records'] == 1
    assert evidence['projection_matches'] is True
    assert evidence['memory_chunks'] == 1
    # Every stored field is compared by digest; no stored text leaves the probe.
    assert set(evidence['records']) == {record.id}
    assert set(evidence['records'][record.id]) == set(record.to_dict())
    assert evidence['memory_events'] == len(evidence['events'])
    # The stored rows by their bytes, events in history order.
    assert set(evidence['stored_records']) == {record.id}
    assert len(evidence['stored_events']) == evidence['memory_events']
    # This home was never given an execution profile.
    assert evidence['profile_record_sha256'] is None
    assert 'Follow these steps' not in json.dumps(evidence)
    assert 'the guide' not in json.dumps(evidence)

    if defect.startswith('orphan_'):
        with closing(MemoryStore(config)) as store:
            set_exact_record_state(store, [])
    with closing(connections.open_db(config.index_path)) as conn:
        if defect.startswith('orphan_'):
            chunk_projection.delete_memory_chunk(conn, record.id)
        if defect in {'links', 'orphan_statuses'}:
            delete_memory_links(conn, record.id)
        else:
            conn.execute('DELETE FROM citation_statuses WHERE memory_id=?', (record.id,))
        conn.commit()
    assert update_probe.snapshot(verify_vectors=verify_vectors)['projection_matches'] is False


def test_checkout_payload_leaves_out_what_the_build_excludes(tmp_path):
    from installation_verifier import equivalence

    package = tmp_path / "src" / "daecore"
    (package / "eval").mkdir(parents=True)
    (package / "__init__.py").write_bytes(b"value = 1\n")
    (package / "eval" / "harness.py").write_bytes(b"unshipped = True\n")
    (package / "evaluator.py").write_bytes(b"shipped = True\n")
    (tmp_path / "pyproject.toml").write_text('[tool.hatch.build]\nexclude = ["eval/**", "/src/daecore/eval"]\n')
    assert sorted(equivalence.source_payload(tmp_path)) == ["daecore/__init__.py", "daecore/evaluator.py"]

    # A trailing slash excludes a directory alone, never a file of that name.
    (tmp_path / "pyproject.toml").write_text(
        '[tool.hatch.build]\nexclude = ["/src/daecore/eval/", "/src/daecore/evaluator.py/"]\n'
    )
    assert sorted(equivalence.source_payload(tmp_path)) == ["daecore/__init__.py", "daecore/evaluator.py"]

    (tmp_path / "pyproject.toml").write_text('[tool.hatch.build]\nexclude = ["/src/daecore/**/*.md"]\n')
    with pytest.raises(ValueError, match="unsupported runtime-package exclusion"):
        equivalence.source_payload(tmp_path)


def test_frozen_source_keeps_the_repeat_update_independent_of_checkout_edits(tmp_path):
    import hashlib
    import io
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


@pytest.mark.parametrize(('answer', 'supported'), [
    ('{"runtime_update_protocol": 1}\n', True),
    ('{"runtime_update_protocol": 2}\n', False),
    ('[1]\n', False),
    ('', False),
])
def test_a_baseline_is_supported_only_when_its_entry_answers_the_current_update_protocol(answer, supported):
    from installation_verifier import runner, update_exercise
    from installation_verifier.receipt import STATUS_FAILED, STATUS_PASSED

    asked, recorded = [], []

    class Drive:
        def run(self, *args, **_options):
            return runner.Outcome(('daecore', *args), 0, 'usage: daecore update [--source PATH]', '', 1.0)

        def probe_python(self, script, **_options):
            asked.append(script)
            return runner.Outcome(('python', '-c'), 0, answer, '', 1.0)

        def record(self, name, *, status, **_evidence):
            recorded.append((name, status))

    assert update_exercise._baseline_supports_update(Drive()) is supported
    # The baseline is asked through its entry, never by one of its module paths.
    assert asked == ["import sys; from daecore.entry import main; sys.exit(main(['update-protocol']))"]
    assert recorded == [('baseline_update_capability', STATUS_PASSED if supported else STATUS_FAILED)]
