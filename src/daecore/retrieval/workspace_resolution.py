"""Workspace source-set resolution for indexing.

Resolves each registered workspace's indexing Config from its stanza in
the configuration authority (`~/.daecore/daecore.toml`): declared stanza
`[[sources]]` stay sovereign, the composed global+stanza ignore layers
govern the discovery lane (the two-lane `[discovery] cascade` sweep and
the stanza-without-sources convention path), and the per-workspace source
manifest lets hot paths (recall tools, watcher) reuse the build-pinned
source set without re-running discovery. Repository-local `daecore.toml`
and `.daecoreignore` files are inert — never read, never watched.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
import threading
from pathlib import Path

from daecore import file_probe
from daecore.config import Config, SourceConfig
from daecore.document_extraction import DocumentExtractionError
from daecore.filesystem_walk import resolved_logical_path
from daecore.input_budget import InputBudgetExceeded
from daecore.relay_support.diagnostics import stderr_note
from daecore.retrieval.build import discovery
from daecore.storage.index import connections, metadata, model_policy
from daecore.storage.index.generations import index_exists
from daecore.term import task as _term_task

_AUTHORITY_MEMO_LOCK = threading.Lock()
_AUTHORITY_MEMO: dict = {"identity": None, "doc": None}


@dataclasses.dataclass(frozen=True)
class ConfiguredSource:
    """One effective source rule with its workspace provenance."""

    workspace_id: str
    workspace_name: str
    root_path: Path
    source: SourceConfig


def _cached_authority_document():
    """Content-guarded read of the configuration authority document.

    Workspace resolution runs per workspace on hot paths (daemon boot,
    watcher scope recovery), so the parsed document is memoized by exact
    bytes. Timestamp/size identities are insufficient: an editor or restore
    tool can preserve both while changing content, which would otherwise make
    the observer queue a rebuild that resolves the previous policy forever.
    A missing file follows the same fresh-home/established-fail-closed split
    as `load_config`.
    """
    from daecore.config import (
        authority_config_path,
        load_authority,
        parse_authority_document,
    )

    path = authority_config_path()
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return load_authority('ordinary')
    identity = (str(path.resolve()), hashlib.sha256(payload).hexdigest())
    if identity is not None:
        with _AUTHORITY_MEMO_LOCK:
            if (
                identity == _AUTHORITY_MEMO["identity"]
                and _AUTHORITY_MEMO["doc"] is not None
            ):
                return _AUTHORITY_MEMO["doc"]
    doc = parse_authority_document(payload, source=path)
    with _AUTHORITY_MEMO_LOCK:
        _AUTHORITY_MEMO["identity"] = identity
        _AUTHORITY_MEMO["doc"] = doc
    return doc


def _stamp_discovered_sources(data: dict, subtype: str) -> dict:
    """Stamp trusted discovery provenance onto synthesized source rows."""

    if subtype not in {"cascade", "convention"}:
        raise ValueError(f"unsupported discovery subtype: {subtype!r}")
    stamped = dict(data)
    stamped["sources"] = [
        {
            **dict(source),
            "origin": "discovered",
            "origin_subtype": subtype,
        }
        for source in data.get("sources", ())
    ]
    return stamped


def sources_from_admission_report(
    root: Path,
    report,
    *,
    subtype: str = "convention",
    reserved_names: tuple[str, ...] = (),
) -> tuple:
    """Rebuild discovery-owned source rows from an admission receipt."""

    import daecore.admission.cascade as _admission
    from daecore.config import parse_sources

    data = _stamp_discovered_sources(
        _admission.build_config_data(report),
        subtype,
    )
    if not data.get("sources"):
        return ()
    sources = parse_sources(
        data['sources'], allow_internal_provenance=True,
    )
    used_names = set(reserved_names)
    rebuilt = []
    for source in sources:
        name = source.name
        if name in used_names:
            base, suffix = name, 2
            while name in used_names:
                name = _admission.cap_source_name(
                    f"{base}_{suffix}", salt=str(suffix)
                )
                suffix += 1
            source = dataclasses.replace(source, name=name)
        used_names.add(name)
        rebuilt.append(source)
    return tuple(rebuilt)


def _classify_discovery_workspace(
    root: Path,
    *,
    embedder_model: str | None,
    embed_for_admission: bool,
    task_message: str,
    persistent_admission_cache: bool,
    reuse_admission_decisions: bool,
    embed_lease,
    ignore_rules,
    policy_hash: str | None,
):
    """Run the one convention-discovery admission mechanism.

    Source-less stanzas and the additive remainder of declared-source stanzas
    differ only in how their report is consumed. Model leasing, lazy fallback,
    cache identity, snapshots, and policy inputs must stay identical here.
    """
    import daecore.admission.cascade as _admission
    from daecore.admission.identity import admission_embedder_fingerprint
    from daecore.admission.prototypes import admission_bands
    from daecore.retrieval import embedders

    effective_model = embedder_model or model_policy.EMBED_MODEL
    fingerprint = (
        admission_embedder_fingerprint(effective_model)
        if persistent_admission_cache else None
    )
    model_holder: list = []

    def _embed_fn(texts: list[str]):
        if embed_lease is not None:
            return list(
                embed_lease.embed_admission(
                    texts,
                    batch_size=embedders.EMBED_BATCH_SIZE,
                )
            )
        if not model_holder:
            model_holder.append(embedders.make_admission_embedder(
                model_id=effective_model,
            ))
        model = model_holder[0]
        return list(
            model.embed(
                texts,
                batch_size=embedders.EMBED_BATCH_SIZE,
                parallel=None,
            )
        )

    kwargs = {
        'bands': admission_bands(effective_model),
        'embedder_fingerprint': fingerprint,
        'reuse_decisions': reuse_admission_decisions,
        'ignore_rules': ignore_rules,
        'policy_hash': policy_hash,
    }
    if not embed_for_admission:
        return _admission.classify_workspace(root, embed_fn=None, **kwargs)
    with _term_task(task_message, stream=sys.stderr):
        return _admission.classify_workspace(
            root,
            embed_fn=_embed_fn,
            capture_content_snapshot=True,
            **kwargs,
        )


def autodetect_workspace_config(
    root: Path, *, embedder_model: str | None = None, embed_for_admission: bool = False,
    scope_label: str | None = None, persistent_admission_cache: bool = True,
    reuse_admission_decisions: bool = True,
    embed_lease=None,
    ignore_rules=None,
    policy_hash: str | None = None,
    base_config=None,
):
    """Build a Config for a source-less authority workspace stanza.

    Runs `admission.classify_workspace` -- deterministic rules, the selective
    sparse student, and the semantic prototype fallback -- over discovered files,
    then synthesizes a `[[sources]]` set directly from the admitted file set
    (one source per admitted directory+extension, `exclude_globs` pinning the
    resolved set to exactly the admit set). Admission is a knowledge-vs-junk
    gate, not parser-shape inference, and emits no repository file.

    `embed_for_admission` gates the Stage-3 prototype teacher (the model cost). It is
    True ONLY on the index BUILD path, where knowledge-vs-junk filtering is the
    job. The recall-tool surface and the watcher's routing map resolve sources
    without embedding, leaving this False: student abstentions fail open (and
    load no model). The registry-signature fold never calls this
    function for convention-only workspaces at all -- it uses a cheap sentinel
    instead (see `resolve_workspace_config`). A no-embed
    pass over-admits slightly vs the build, but the index built WITH the embed is
    authoritative, so an over-listed source merely yields an empty recall tool or
    a no-op delta. When the embedder can't be loaded (or isn't requested),
    admission fails OPEN -- a doc is never dropped because the model was absent.

    When requested, the Stage-3 teacher loads only for rows on which Stage 1 and
    the student abstain. A workspace resolved before Stage 3 pays no model cost.

    Resource limits and decoder failures abort resolution rather than publish
    incomplete source membership. Other unexpected failures return None; the
    build owns whether a skipped workspace is safe. A workspace that legitimately
    admits zero docs returns a Config with an empty source list.
    """
    from daecore.admission.prototypes import UnqualifiedAdmissionEmbedder
    from daecore.config import load_config
    from daecore.retrieval.build import discovery as discovery_module

    try:
        report = _classify_discovery_workspace(
            root,
            embedder_model=embedder_model,
            embed_for_admission=embed_for_admission,
            task_message=(
                f'detecting relevant files ({scope_label or root.name})'
            ),
            persistent_admission_cache=persistent_admission_cache,
            reuse_admission_decisions=reuse_admission_decisions,
            embed_lease=embed_lease,
            ignore_rules=ignore_rules,
            policy_hash=policy_hash,
        )
        snapshot_store = report.content_snapshot_store
        if not embed_for_admission and snapshot_store is not None:
            snapshot_store.close()
            snapshot_store = None
        # Discovery contributes only source rows. Every installation-wide
        # value still comes from the configuration authority; synthesizing a
        # complete v1 Config here used to resurrect a second default stack.
        installation = (
            base_config
            if base_config is not None
            else load_config(repo_root=root)
        )
        base = dataclasses.replace(
            installation,
            sources=sources_from_admission_report(root, report),
        )
        resolved = dataclasses.replace(
            base,
            discovery_inventory=report.discovery_inventory,
            admission_report=report,
            discovery_snapshot_required=embed_for_admission,
            discovery_content_snapshot_store=snapshot_store,
        )
        return discovery_module.freeze_build_source_plan(resolved)
    except (discovery_module.DiscoveryInputsChangedError, InputBudgetExceeded, DocumentExtractionError):
        # Changed inputs, resource limits and decoder failures cannot authorize
        # publication of a partial source plan.
        raise
    except UnqualifiedAdmissionEmbedder:
        # A configuration fault, not one bad workspace: under an embedder
        # without qualified bands every workspace would silently contribute
        # nothing, so the build stops and names it.
        raise
    except Exception as e:  # noqa: BLE001 — one bad workspace must not kill the build
        stderr_note(
            f"  daecore: autodetect failed for {root} ({e}); skipping workspace"
        )
        return None


def ws_source_manifest_key(workspace_id: str) -> str:
    """Meta key holding a convention workspace's synthesized source set.

    Persisted at build time so the daemon-boot recall/watcher paths reconstruct
    the exact (embed-gated) source set without re-running the convention walk.
    """
    return f"workspace_source_manifest:{workspace_id}"


def sources_to_manifest_data(sources) -> dict:
    """Serialize a resolved source tuple to a source-payload `data` dict.

    Emits exactly the fields `config.parse_sources` reads, so a round-trip through
    `config_from_source_payload` reproduces the same SourceConfig set. `parser` is omitted: it
    is internal and always `auto`.
    """
    from daecore.config import SOURCE_CONFIG_SCHEMA_VERSION
    out: list[dict] = []
    for s in sources:
        d: dict = {
            'name': s.name,
            'recursive': bool(s.recursive),
            'sealed': bool(s.sealed),
            'origin': s.origin,
            'origin_subtype': s.origin_subtype,
        }
        if s.path is not None:
            d['path'] = s.path
        if s.path_glob is not None:
            d['path_glob'] = s.path_glob
        if s.glob is not None:
            d['glob'] = s.glob
        if s.exclude_globs:
            d['exclude_globs'] = list(s.exclude_globs)
        if s.sealed_globs:
            d['sealed_globs'] = list(s.sealed_globs)
        if s.parser_options:
            d['parser_options'] = dict(s.parser_options)
        out.append(d)
    return {'schema_version': SOURCE_CONFIG_SCHEMA_VERSION, 'sources': out}


_WORKSPACE_MANIFEST_SCHEMA = "daecore.workspace-source-manifest.v3"


def workspace_manifest_payload(sources, admission_report=None) -> dict[str, object]:
    """Serialize the exact source set published for one workspace.

    Discovery-owned rows remain bound to the admission receipt that selected
    them. Declared-only workspaces have no discovery receipt, but still need a
    generation-pinned manifest: serving behavior such as reconstitution must
    not switch to a newly edited authority before that edit is built.
    """

    from daecore.admission.report_codec import report_to_payload

    report_payload = report_to_payload(admission_report)
    if report_payload is None and any(
        getattr(source, "origin", "declared") == "discovered"
        for source in sources
    ):
        raise ValueError("discovery source manifests require an admission receipt")
    material: dict[str, object] = {
        "schema": _WORKSPACE_MANIFEST_SCHEMA,
        "config": sources_to_manifest_data(sources),
        "admission_report": report_payload,
    }
    digest = hashlib.sha256(
        json.dumps(
            material,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {**material, "payload_sha256": digest}


def _verified_workspace_manifest(payload: object) -> dict[str, object] | None:
    if not isinstance(payload, dict) or payload.get("schema") != _WORKSPACE_MANIFEST_SCHEMA:
        return None
    claimed = payload.get("payload_sha256")
    if not isinstance(claimed, str):
        return None
    material = dict(payload)
    material.pop("payload_sha256", None)
    expected = hashlib.sha256(
        json.dumps(
            material,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return payload if claimed == expected else None


def workspace_manifest_envelope(workspace_id: str, index_path):
    """Read and verify one workspace manifest from the served generation.

    None means the served generation pins no manifest for the workspace. A
    manifest that cannot be read or fails verification raises.
    """
    if not index_exists(index_path):
        return None
    conn = connections.open_db_readonly(index_path, allow_wal=True)
    try:
        raw = metadata.get_meta(conn, ws_source_manifest_key(workspace_id))
    finally:
        conn.close()
    if raw is None:
        return None
    envelope = _verified_workspace_manifest(json.loads(raw))
    if envelope is None:
        raise ValueError(f"the source manifest of workspace {workspace_id} failed verification")
    return envelope


def _workspace_sources_from_manifest(workspace_id: str, index_path):
    """Return the published source tuple without consulting live authority."""
    try:
        from daecore.config import parse_sources

        envelope = workspace_manifest_envelope(workspace_id, index_path)
        if envelope is None:
            return None
        data = envelope.get("config")
        if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
            return None
        return parse_sources(
            data["sources"], allow_internal_provenance=True,
        )
    except Exception:  # noqa: BLE001 - a manifest miss has an authority fallback
        return None


def _workspace_config_from_manifest(workspace_id: str, root: Path, index_path):
    """Reconstruct a build-pinned discovery Config and admission receipt.

    Returns None to fall back to autodetect on ANY miss -- no manifest yet
    (registered but never built, or a pre-update index), an absent/unreadable
    index, or a deserialize error. A verified empty source set is authoritative.
    The fallback is the
    load-bearing contract: a manifest miss must never break recall registration.
    """
    try:
        from daecore.config import load_config
        envelope = workspace_manifest_envelope(workspace_id, index_path)
        if envelope is None:
            return None
        sources = _workspace_sources_from_manifest(workspace_id, index_path)
        if sources is None:
            return None
        config = dataclasses.replace(
            load_config(repo_root=Path(root)),
            sources=sources,
        )
        from daecore.admission.report_codec import report_from_payload

        report_payload = envelope.get("admission_report")
        if report_payload is None:
            return dataclasses.replace(
                config,
                admission_report=None,
                discovery_inventory=None,
            )
        report = report_from_payload(report_payload, root=Path(root))
        if report is None or report.discovery_inventory is None:
            return None
        return dataclasses.replace(
            config,
            admission_report=report,
            discovery_inventory=report.discovery_inventory,
        )
    except Exception:  # noqa: BLE001 — manifest is an optimization; any failure falls back
        return None


def _manifest_matches_current_policy(inventory, policy_hash: str | None) -> bool:
    """Allow manifest reuse only under the policy that selected its sources.

    The manifest's inventory records the canonical corpus-policy identity
    it was built under (`ignore_sha256` carries the workspace policy hash);
    a differing current hash means the composed ignore layers, sources, or
    cascade changed, so the pinned source set must be re-derived.
    """
    return inventory is not None and inventory.ignore_sha256 == policy_hash


def _matching_manifest_config(
    workspace_id: str,
    root: Path,
    index_path,
    policy_hash: str | None,
) -> Config | None:
    """Return the build-pinned workspace config only for current policy."""
    config = _workspace_config_from_manifest(workspace_id, root, index_path)
    if config is None or not _manifest_matches_current_policy(config.discovery_inventory, policy_hash):
        return None
    return config


class WorkspaceConfigObsolete(Exception):
    """The workspace was published under another policy after a change was routed with this config."""


def with_published_discovery(config: Config) -> Config:
    """Reread a discovery workspace's pinned sources and admission receipt from the served manifest.

    A watcher event carries the workspace config it was routed with, and a
    later publication can replace that config's receipt: a rebuild in another
    process, an update, or another event's delta. Judging a file against the
    carried receipt would refuse every delta as policy drift until a restart,
    so the live delta path calls this under its generation lease. A config
    without a receipt, or a workspace with no published manifest yet, is
    returned unchanged. A manifest published without a receipt or under
    another policy raises ``WorkspaceConfigObsolete``, and one that cannot be
    read or verified raises its own error: a delta judged by the carried
    receipt could overwrite a publication it never saw.
    """
    workspace_id = getattr(config, "workspace_id", None)
    if getattr(config, "admission_report", None) is None or not workspace_id:
        return config
    from daecore.admission.report_codec import report_from_payload
    from daecore.config import parse_sources

    envelope = workspace_manifest_envelope(workspace_id, config.index_path)
    if envelope is None:
        return config
    report = report_from_payload(envelope.get("admission_report"), root=Path(config.repo_root))
    if report is not None and report.discovery_inventory is None:
        raise ValueError(f"the admission receipt of workspace {workspace_id} has no discovery inventory")
    if report is None or not _manifest_matches_current_policy(
        report.discovery_inventory, getattr(config, "policy_hash", None),
    ):
        raise WorkspaceConfigObsolete(
            f"workspace {workspace_id} was published under another policy after this change was routed"
        )
    data = envelope.get("config")
    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise ValueError(f"the source manifest of workspace {workspace_id} has no source list")
    return dataclasses.replace(
        config,
        sources=parse_sources(data["sources"], allow_internal_provenance=True),
        admission_report=report,
        discovery_inventory=report.discovery_inventory,
    )


def configured_source_entries(
    config: Config,
    *,
    workspace_configs: dict[str, Config] | None = None,
    registry=None,
) -> tuple[ConfiguredSource, ...]:
    """Return enabled installation sources without running discovery.

    Before the first generation, the authority stanza is the baseline. Once a
    generation exists, only its verified source manifests are observable;
    missing or corrupt metadata must not expose a newer authority revision
    before publication. A daemon may supply its already-cached applied
    workspace configs to avoid reopening the manifest on every request.

    A standalone workspace ``Config`` with no registry remains a valid lower-
    level input and contributes its own sources. Production root configs have
    an empty ``sources`` tuple and take the registry path above.
    """
    from daecore.config import resolve_workspace_policy
    from daecore.workspace.registry import load_registry

    # Lower-level callers and tests may supply an in-memory workspace Config.
    # A production installation root Config is distinguished by its explicit
    # global posture and carries no sources itself.
    if not getattr(config, "is_global", False):
        root = Path(getattr(config, "repo_root", "."))
        workspace_id = str(getattr(config, "workspace_id", None) or "")
        return tuple(
            ConfiguredSource(
                workspace_id=workspace_id,
                workspace_name=workspace_id or root.name,
                root_path=root,
                source=source,
            )
            for source in config.sources
        )

    reg = registry if registry is not None else load_registry()
    if reg is None or not reg.workspaces:
        workspace_id = str(getattr(config, 'workspace_id', None) or '')
        root = Path(getattr(config, "repo_root", "."))
        workspace_name = workspace_id or root.name
        return tuple(
            ConfiguredSource(
                workspace_id=workspace_id,
                workspace_name=workspace_name,
                root_path=root,
                source=source,
            )
            for source in config.sources
        )

    entries: list[ConfiguredSource] = []
    supplied = workspace_configs or {}
    doc = None
    served_generation_exists = index_exists(config.index_path)
    for workspace in reg.enabled_workspaces():
        root = Path(workspace.root_path)
        resolved = supplied.get(workspace.workspace_id)
        if resolved is not None:
            sources = resolved.sources
        else:
            sources = _workspace_sources_from_manifest(
                workspace.workspace_id, config.index_path,
            )
            if sources is None:
                if served_generation_exists:
                    # A registered workspace absent from the served metadata
                    # is pending or corrupt, never permission to read current
                    # disk policy into the applied serving view.
                    continue
                if doc is None:
                    doc = _cached_authority_document()
                sources = resolve_workspace_policy(
                    doc, workspace.workspace_id,
                ).sources
        entries.extend(
            ConfiguredSource(
                workspace_id=workspace.workspace_id,
                workspace_name=workspace.display_name,
                root_path=root,
                source=source,
            )
            for source in sources
        )
    return tuple(entries)


# Source-wins precedence (LOCKED): a declared `[[sources]]` entry is an
# authoritative allowlist. It bypasses discovery ignore policy entirely —
# ignore patterns govern only the discovery lane — and `exclude_globs`
# provides the per-source carve-outs. This replaced the earlier
# ignore-wins suppression: that guard pinned "operator repo-file ignore
# outranks repo-shipped toml sources", a trust split that dissolved when
# sources and ignore patterns moved into the same operator-owned
# configuration authority. Declared sources still never bypass intrinsic
# boundaries (workspace containment, symlink escape, VCS metadata,
# Daecore-internal state, traversal limits — enforced in `expand_paths` /
# `_walk_declared`).


def _discovery_lane_report(
    root: Path, *, embedder_model: str, embed_for_admission: bool,
    scope_label: str | None,
    persistent_admission_cache: bool = True,
    reuse_admission_decisions: bool = True,
    embed_lease=None,
    ignore_rules=None,
    policy_hash: str | None = None,
):
    """Resolve the additive discovery report for a declared-source stanza.

    Returns an `admission.AdmissionReport`, or None on an unexpected failure.
    Authority, input-budget and decoder faults propagate: a declared-only
    fallback would otherwise withdraw previously discovered content.

    Admission itself is owned by ``_classify_discovery_workspace`` so both
    convention and additive discovery use identical model/cache semantics.
    """
    from daecore.admission.prototypes import UnqualifiedAdmissionEmbedder
    from daecore.retrieval.build import discovery as discovery_module

    try:
        return _classify_discovery_workspace(
            root,
            embedder_model=embedder_model,
            embed_for_admission=embed_for_admission,
            task_message=(
                'discovery lane: sweeping repo remainder '
                f'({scope_label or root.name})'
            ),
            persistent_admission_cache=persistent_admission_cache,
            reuse_admission_decisions=reuse_admission_decisions,
            embed_lease=embed_lease,
            ignore_rules=ignore_rules,
            policy_hash=policy_hash,
        )
    except (UnqualifiedAdmissionEmbedder, discovery_module.DiscoveryInputsChangedError,
            InputBudgetExceeded, DocumentExtractionError):
        raise
    except Exception as e:  # noqa: BLE001 -- discovery lane is additive; a
        # bug or a walk failure here must never break the declared lane.
        stderr_note(
            f"  daecore: discovery lane failed for {root} ({e}); "
            "serving declared [[sources]] only"
        )
        return None


def _merge_discovery_lane(
    cfg: Config, *, embedder_model: str, embed_for_admission: bool,
    scope_label: str | None, skip_discovery_lane: bool,
    persistent_admission_cache: bool = True,
    reuse_admission_decisions: bool = True,
    embed_lease=None,
) -> Config:
    """Two-lane hybrid discovery.

    `cfg` is the declared (sovereign) Config resolved from the workspace's
    stanza. When `cfg.discovery.cascade` is True, this ALSO sweeps
    the remainder of the repo (every path the declared `[[sources]]` don't
    already resolve to, minus the composed ignore policy) through the SAME
    admission cascade a source-less stanza uses (`admission.classify_workspace`), and
    merges any newly-admitted files into `cfg.sources` as additional
    synthetic sources. Declared sources are never touched in identity:
    discovery only ADDS paths the declared sources don't already cover.

    `skip_discovery_lane` is a SEPARATE kill switch from `cfg.discovery.
    cascade`: it yields declared-only sources for a caller that wants the
    stanza's sovereign contribution without paying a full repo walk +
    Stage-1 sniff. (The registry-signature fold, its original consumer,
    now hashes stanza policy directly and never resolves a workspace.)

    Ignore-policy precedence (LOCKED): ignore patterns govern the DISCOVERY
    lane only (Stage-1, `admission.stage1_classify`, plus walk-time pruning).
    Declared sources are authoritative allowlists — ignore never suppresses
    them; `exclude_globs` carries per-source carve-outs. The policy itself is
    the composed authority layers carried on `cfg` (`ignore_patterns` /
    `policy_hash`); the repository holds no policy file to read.

    Unexpected discovery failures fall back to `cfg` unchanged. Authority,
    input-budget and decoder faults stop resolution to preserve membership.
    """
    if skip_discovery_lane:
        return cfg

    import daecore.ignore_policy as _ignore_policy
    from daecore.admission.prototypes import UnqualifiedAdmissionEmbedder
    from daecore.retrieval.build import discovery as discovery_module

    if not cfg.discovery.cascade:
        return cfg

    try:
        report = _discovery_lane_report(
            cfg.repo_root, embedder_model=embedder_model,
            embed_for_admission=embed_for_admission, scope_label=scope_label,
            persistent_admission_cache=persistent_admission_cache,
            reuse_admission_decisions=reuse_admission_decisions,
            embed_lease=embed_lease,
            ignore_rules=_ignore_policy.compiled_patterns_cached(
                tuple(cfg.ignore_patterns)
            ),
            policy_hash=cfg.policy_hash,
        )
        if report is None:
            return cfg
        inventory = report.discovery_inventory
        if inventory is None or inventory.ignore_sha256 != cfg.policy_hash:
            if report.content_snapshot_store is not None:
                report.content_snapshot_store.close()
            raise discovery_module.DiscoveryInputsChangedError(
                "corpus policy changed while resolving workspace sources"
            )
        snapshot_store = report.content_snapshot_store
        if not embed_for_admission and snapshot_store is not None:
            snapshot_store.close()
            snapshot_store = None
        cfg = dataclasses.replace(
            cfg,
            discovery_inventory=report.discovery_inventory,
            admission_report=report,
            discovery_snapshot_required=embed_for_admission,
            discovery_content_snapshot_store=snapshot_store,
        )
        declared_paths = {
            resolved_logical_path(path)
            for path in discovery_module.collect_source_files(cfg)
        }

        # Declared ownership removes an overlapping path from the discovery
        # admission set. Record that boundary as a walker exclusion so source
        # synthesis still excludes the path from a sibling discovery glob,
        # while the persisted report has one authoritative admission vote.
        from daecore.admission.discovery import ExcludedPath

        all_decision_paths = {
            verdict.rel_path
            for verdict in (*report.admitted, *report.rejected)
        }
        covered_paths = frozenset(
            rel_path
            for rel_path in all_decision_paths
            if resolved_logical_path(cfg.repo_root / rel_path) in declared_paths
        )
        remainder_admitted = [
            verdict
            for verdict in report.admitted
            if verdict.rel_path not in covered_paths
        ]
        effective_report = dataclasses.replace(
            report,
            admitted=tuple(remainder_admitted),
            rejected=tuple(
                verdict
                for verdict in report.rejected
                if verdict.rel_path not in covered_paths
            ),
            unsure=tuple(
                verdict
                for verdict in report.unsure
                if verdict.rel_path not in covered_paths
            ),
            walker_excluded=tuple(
                item
                for item in report.walker_excluded
                if item.rel_path not in covered_paths
            ) + tuple(
                ExcludedPath(
                    rel_path=rel_path,
                    reason='covered by declared source',
                )
                for rel_path in sorted(covered_paths)
            ),
        )
        cfg = dataclasses.replace(cfg, admission_report=effective_report)
        if not remainder_admitted:
            return cfg
        discovered_sources = sources_from_admission_report(
            cfg.repo_root,
            effective_report,
            subtype='cascade',
            reserved_names=tuple(source.name for source in cfg.sources),
        )
        return dataclasses.replace(cfg, sources=cfg.sources + discovered_sources)
    except (UnqualifiedAdmissionEmbedder, discovery_module.DiscoveryInputsChangedError,
            InputBudgetExceeded, DocumentExtractionError):
        raise
    except Exception as e:  # noqa: BLE001 -- this whole lane is additive; any
        # bug here must fail open to the declared (sovereign) config, never
        # take it down.
        stderr_note(
            f"  daecore: discovery-lane merge errored for {cfg.repo_root} "
            f"({e}); serving declared [[sources]] only"
        )
        return cfg


def resolve_workspace_config(
    entry, *, embedder_model: str, embed_for_admission: bool = False,
    manifest_index_path=None, scope_label: str | None = None,
    skip_discovery_lane: bool = False,
    persistent_admission_cache: bool = True,
    reuse_admission_decisions: bool = True,
    embed_lease=None, authority_doc=None,
    manifest_only: bool = False,
):
    """Resolve one registered workspace's indexing Config.

    Reads the workspace's stanza from the configuration authority
    (`resolve_workspace_policy`): declared stanza `[[sources]]` are
    sovereign (merging in a second discovery-lane sweep per the stanza's
    `discovery.cascade` -- see `_merge_discovery_lane`); a stanza without
    sources is a pure convention-discovery workspace. Stamps
    `workspace_id`, pins `repo_root` to the registered root, aligns
    `embedder_model` with the global model so cached embeddings + the
    shared index agree, and carries the composed ignore policy plus its
    canonical `policy_hash` on the resolved Config. Returns None when the
    root is gone or no config could build. A registered workspace without
    a stanza raises `AuthorityConfigError` — the bare `load_config` path
    fails loud on that state before any resolve is reachable, so there is
    no fallback here.

    `embed_for_admission` forwards to the discovery path: default False (no
    Stage-3 model cost -- the recall-tool and watcher callers);
    the index build passes True for the knowledge-vs-junk prototype gate.

    `manifest_index_path`, when set, lets a workspace reconstruct its source set
    from the manifest persisted at the last build -- the daemon-boot recall/watcher
    callers pass the live index here. A source-less stanza skips the os.walk
    discovery; a declared CASCADE workspace skips the fail-open discovery
    re-resolution and reuses the build-pinned declared+discovered set, keeping
    only the stanza's Config-level fields. The build path leaves it None (it is
    the manifest's WRITER, and re-reading a stale/absent manifest would defeat
    the embed-gated resolve). A manifest miss falls back (discovery / live
    merge), so this is purely an optimization. Manifest reuse requires the
    manifest's recorded policy hash to equal the CURRENT stanza policy hash.

    `scope_label` overrides the discovery spinner's name: the --all/global build
    passes "all workspaces" so it reads as one scope; the single-workspace build
    leaves it None and the spinner names the workspace dir.

    `skip_discovery_lane`, when True, disables the two-lane hybrid discovery
    merge (`_merge_discovery_lane`) for a declared workspace regardless of
    `cascade` — declared-only resolution for callers that must not pay a
    repo walk.

    `manifest_only` refuses the discovery fall-through: a source-less or
    cascade workspace whose build-pinned manifest is absent, or was pinned
    under another policy, resolves to None instead of walking. A no-embed
    walk over-admits relative to the build that wrote the rows, so a check
    that compares the current tree against those rows must see the build's
    own source set or nothing. Declared-only stanzas need no manifest and
    resolve as usual.
    """
    import dataclasses

    from daecore.config import config_from_authority, resolve_workspace_policy
    from daecore.retrieval.build import discovery as discovery_module
    root = Path(entry.root_path)
    if not file_probe.path_is_dir(root):
        stderr_note(
            f"  daecore: workspace root missing, skipping: {root}"
        )
        return None

    doc = authority_doc if authority_doc is not None else _cached_authority_document()
    policy = resolve_workspace_policy(doc, entry.workspace_id)
    # Installation-wide tables ([daemon], [posture], [mcp], ...) come from
    # the authority document, not from any per-workspace file.
    # Registry-stanza bijection is the top-level load's gate; this resolve
    # needs only the one stanza `resolve_workspace_policy` just enforced.
    installation = config_from_authority(
        doc, root, validate_registry=False,
    )

    def _discovery_only_config():
        if manifest_index_path is not None:
            mcfg = _matching_manifest_config(
                entry.workspace_id,
                root,
                manifest_index_path,
                policy.policy_hash,
            )
            if mcfg is not None:
                return mcfg
        if manifest_only:
            return None
        return autodetect_workspace_config(
            root, embedder_model=embedder_model, embed_for_admission=embed_for_admission,
            scope_label=scope_label,
            persistent_admission_cache=persistent_admission_cache,
            reuse_admission_decisions=reuse_admission_decisions,
            embed_lease=embed_lease,
            ignore_rules=policy.ignore_rules,
            policy_hash=policy.policy_hash,
            base_config=installation,
        )

    if policy.sources:
        from daecore.config import DiscoveryConfig

        cfg = dataclasses.replace(
            installation,
            sources=policy.sources,
            discovery=DiscoveryConfig(
                cascade=policy.cascade,
                cascade_explicit=policy.cascade_explicit,
            ),
            ignore_patterns=policy.ignore_patterns,
            policy_hash=policy.policy_hash,
        )
        # Watcher/hot-path oscillation guard. A hot-path caller
        # (the watcher) passes `manifest_index_path` and resolves with
        # embed_for_admission=False. Re-running `_merge_discovery_lane`
        # under that flag skips Stage 3, so each student abstention admits
        # fail-open. That produces a superset of the build's source set, so
        # a live edit to a file the build confidently EXCLUDED gets
        # delta-indexed until the next full rebuild re-excludes it. When the
        # build wrote a pinned manifest for this cascade workspace, reuse
        # that build-time source set (declared + discovered, exact
        # exclude_globs) instead — the SAME build-pinned contract the
        # source-less path already gets via `_discovery_only_config`. The
        # stanza's own Config-level fields are preserved; the manifest
        # supplies the build-pinned sources and their admission evidence.
        # `skip_discovery_lane` keeps declared-only, never pinned.
        pinned_manifest_config = None
        if (
            manifest_index_path is not None
            and not skip_discovery_lane
            and cfg.discovery.cascade
        ):
            pinned_manifest_config = _matching_manifest_config(
                entry.workspace_id,
                root,
                manifest_index_path,
                policy.policy_hash,
            )
        if pinned_manifest_config is not None:
            cfg = dataclasses.replace(
                cfg,
                sources=pinned_manifest_config.sources,
                admission_report=pinned_manifest_config.admission_report,
                discovery_inventory=pinned_manifest_config.discovery_inventory,
            )
        elif manifest_only and cfg.discovery.cascade and not skip_discovery_lane:
            return None
        else:
            # Two-lane hybrid discovery: the stanza's [[sources]] stay
            # sovereign, but `_merge_discovery_lane` ALSO sweeps the repo
            # remainder when the stanza's `cascade` is True (default). The
            # build path (manifest_index_path=None) is the manifest's WRITER
            # and always takes this branch. A manifest MISS (cold index /
            # pre-update) falls here too.
            cfg = _merge_discovery_lane(
                cfg, embedder_model=embedder_model,
                embed_for_admission=embed_for_admission,
                scope_label=scope_label,
                skip_discovery_lane=skip_discovery_lane,
                persistent_admission_cache=persistent_admission_cache,
                reuse_admission_decisions=reuse_admission_decisions,
                embed_lease=embed_lease,
            )
    else:
        cfg = _discovery_only_config()
    if cfg is None:
        return None
    resolved = dataclasses.replace(
        cfg,
        archive=policy.archive,
        workspace_id=entry.workspace_id,
        repo_root=root,
        embedder_model=embedder_model,
        is_global=False,
        ignore_patterns=policy.ignore_patterns,
        policy_hash=policy.policy_hash,
    )
    if embed_for_admission:
        if resolved.discovery_content_snapshot_store is None:
            from daecore.admission.discovery import DiscoveryContentSnapshotStore

            resolved = dataclasses.replace(
                resolved,
                discovery_content_snapshot_store=DiscoveryContentSnapshotStore(),
            )
        resolved = discovery_module.freeze_build_source_plan(resolved)
    return resolved


def persist_workspace_source_metadata(
    conn,
    *,
    workspace_id: str,
    config: Config,
) -> None:
    """Replace one workspace's generation-pinned source metadata atomically."""

    manifest_key = ws_source_manifest_key(workspace_id)
    inventory_key = discovery.ws_discovery_inventory_key(workspace_id)
    metadata.delete_meta(conn, manifest_key)
    metadata.delete_meta(conn, inventory_key)
    report = config.admission_report
    metadata.set_meta(
        conn,
        manifest_key,
        json.dumps(
            workspace_manifest_payload(config.sources, report),
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
    discovery_eligible = discovery._workspace_discovery_eligible(config)
    if not discovery_eligible or report is None:
        return
    metadata.set_meta(
        conn,
        inventory_key,
        json.dumps(
            discovery._frozen_discovery_inventory(config),
            sort_keys=True,
            separators=(",", ":"),
        ),
    )
