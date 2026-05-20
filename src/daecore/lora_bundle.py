"""LoRA bundle distribution — `manifest.json` schema, verify chain, `daecore pull`.

Bundles produced by `daecore train` are flat directories containing
`model.onnx`, `tokenizer.json`, `config.json`, and a few HF-required
tokenizer side-files. Safe distribution adds a `manifest.json`
*inside* the same directory that:

  1. SHA256-pins every required file (model.onnx, tokenizer.json,
     config.json) so a tampered byte fails verify.
  2. Records the corpus URL + SHA256 + golden-set SHA256 + base-model id
     + LoRA hyperparams + held-out eval lift, so the bundle is
     *reproducible* — a third party can re-run the training recipe and
     verify the recall@10 claim.
  3. Stamps the producer version (`daecore_version`) so the schema can
     break cleanly later (`schema_version` is the canonical guard).

`daecore pull <namespace>/<name>[@<tag>]` resolves a GitHub Release asset
on the canonical registry (`tuan-hg/daecore` by default), downloads, and
runs `verify_bundle` BEFORE installing into the cache. A SHA mismatch
fails closed — the partial download is moved to a `.rejected/` sibling
for forensics, never the install target.

`daecore publish` (publisher-only) computes hashes, gates on a held-out
recall@10 lift threshold (default ≥3pp over the base model), writes the
manifest, and optionally uploads via the `gh` CLI. The lift gate is the
"don't ship a no-lift LoRA" insurance — refusing to publish is louder
than shipping a quietly-worse model.

Bundle trust model:
- Attacker controls the registry domain → partially mitigated by TLS + the
  domain allow-list (`github.com/<tuan-hg/daecore>` only unless
  `DAECORE_ALLOW_ARBITRARY_BUNDLES=1`).
- Attacker substitutes one file in a release asset → mitigated by the
  SHA256-pinned manifest. The manifest is itself authenticated via TLS
  to github.com when fetched.
- Attacker poisons the corpus the model was trained on → out of scope.
  The corpus URL+SHA appears in the manifest so users can audit; Daecore
  does not adjudicate corpus trust.
"""
# Status: DEPRECATED / dormant — LoRA retrieval research did not produce
# a quality lift over fastembed defaults on the daecore eval set. The
# module is retained so an existing bundle can still be distributed or
# verified if the LoRA path is revived; no production callers exercise
# it on the default install. The training pipeline that produces these
# bundles is archived to ``attic/training/``.
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from daecore import envconf

BUNDLE_SCHEMA_VERSION = 1

# Files the manifest MUST hash. Verifying any subset of these fails closed
# if even one is tampered. tokenizer.json and config.json are HF-required;
# model.onnx is the executable surface.
BUNDLE_FILES_REQUIRED: tuple[str, ...] = (
    "model.onnx",
    "tokenizer.json",
    "config.json",
)

# Files the manifest CAN hash if present (HF tokenizer side-cars). When
# `daecore train`'s ONNX export emits these, we hash them too.
BUNDLE_FILES_OPTIONAL: tuple[str, ...] = (
    "special_tokens_map.json",
    "tokenizer_config.json",
    "vocab.txt",
)

# The canonical OSS registry. `DAECORE_BUNDLE_REGISTRY` overrides for
# self-hosted forks; `DAECORE_ALLOW_ARBITRARY_BUNDLES=1` bypasses entirely.
DEFAULT_REGISTRY_OWNER = "tuan-hg"
DEFAULT_REGISTRY_REPO = "daecore"

# Cache root for downloaded bundles. Per-namespace subdirs keep multiple
# pulls coexisting without collision.
def _default_cache_root() -> Path:
    override = envconf.get('DAECORE_BUNDLE_CACHE')
    if override is not None:
        return Path(override)
    return Path.home() / ".cache" / "daecore" / "bundles"


# Lift gate: by default refuse to publish a LoRA whose held-out recall@10
# doesn't exceed the base model by at least this many percentage points.
# The gate is the "don't ship a no-lift LoRA" insurance — a quietly-worse
# model in users' hands erodes the README claim more than shipping nothing.
DEFAULT_LIFT_GATE_PP = 3.0


class BundleManifestError(ValueError):
    """Manifest is malformed, missing fields, or fails schema validation."""


class BundleVerificationError(RuntimeError):
    """SHA256 mismatch or missing required file in a bundle."""


class BundlePullError(RuntimeError):
    """Network / resolver / extraction failure while fetching a bundle."""


class BundleLiftGateError(RuntimeError):
    """Held-out lift below the publish threshold; refusing to publish."""


@dataclass(frozen=True)
class BundleManifest:
    """Schema-versioned `manifest.json` payload.

    The dataclass mirrors the on-disk JSON one-for-one. Use `to_json`
    to serialize, `from_json` to read; round-tripping is identity.
    """
    schema_version: int
    daecore_version: str
    name: str
    base_model: str
    embed_dim: int
    sha256: dict[str, str]
    lora: dict[str, Any] = field(default_factory=dict)
    training: dict[str, Any] = field(default_factory=dict)
    corpus: dict[str, Any] = field(default_factory=dict)
    golden_set: dict[str, Any] = field(default_factory=dict)
    eval: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> BundleManifest:
        if not isinstance(data, dict):
            raise BundleManifestError("manifest payload must be a JSON object")
        sv = data.get("schema_version")
        if sv != BUNDLE_SCHEMA_VERSION:
            raise BundleManifestError(
                f"unsupported manifest schema_version={sv!r}; "
                f"this daecore understands schema_version={BUNDLE_SCHEMA_VERSION}"
            )
        required = ("daecore_version", "name", "base_model", "embed_dim", "sha256")
        missing = [k for k in required if k not in data]
        if missing:
            raise BundleManifestError(f"manifest missing required fields: {missing}")
        sha = data["sha256"]
        if not isinstance(sha, dict) or not sha:
            raise BundleManifestError("manifest.sha256 must be a non-empty object")
        for fn, h in sha.items():
            # Manifest keys must be plain filenames. A hostile manifest with
            # a path-like key (`../../../etc/passwd`, `/abs/path`, or
            # `subdir/x`) would otherwise coerce verify_bundle into hashing
            # arbitrary files on disk and passing if the attacker chose the
            # matching hash — read-only but a real trust-chain break.
            if (not isinstance(fn, str) or not fn or "/" in fn or "\\" in fn
                    or fn.startswith("..") or fn != Path(fn).name
                    or Path(fn).is_absolute()):
                raise BundleManifestError(
                    f"manifest.sha256 key {fn!r} must be a plain filename, "
                    f"not a path"
                )
            if not isinstance(h, str) or len(h) != 64 or not all(c in "0123456789abcdef" for c in h.lower()):
                raise BundleManifestError(
                    f"manifest.sha256[{fn!r}] is not a 64-char hex string"
                )
        for fn in BUNDLE_FILES_REQUIRED:
            if fn not in sha:
                raise BundleManifestError(
                    f"manifest.sha256 missing required file {fn!r}"
                )
        return cls(
            schema_version=sv,
            daecore_version=str(data["daecore_version"]),
            name=str(data["name"]),
            base_model=str(data["base_model"]),
            embed_dim=int(data["embed_dim"]),
            sha256={k: v.lower() for k, v in sha.items()},
            lora=dict(data.get("lora") or {}),
            training=dict(data.get("training") or {}),
            corpus=dict(data.get("corpus") or {}),
            golden_set=dict(data.get("golden_set") or {}),
            eval=dict(data.get("eval") or {}),
        )


def compute_file_sha256(path: Path, *, chunk_size: int = 1 << 16) -> str:
    """Streaming SHA256 — bounded memory regardless of file size."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def compute_bundle_hashes(bundle_dir: Path) -> dict[str, str]:
    """Hash every required file + every optional file that's present."""
    out: dict[str, str] = {}
    for fn in BUNDLE_FILES_REQUIRED:
        p = bundle_dir / fn
        if not p.is_file():
            raise BundleVerificationError(
                f"bundle missing required file: {fn} (looked at {p})"
            )
        out[fn] = compute_file_sha256(p)
    for fn in BUNDLE_FILES_OPTIONAL:
        p = bundle_dir / fn
        if p.is_file():
            out[fn] = compute_file_sha256(p)
    return out


def write_manifest(manifest: BundleManifest, bundle_dir: Path) -> Path:
    """Write `manifest.json` inside the bundle dir. Returns its path."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    p = bundle_dir / "manifest.json"
    payload = json.dumps(manifest.to_json(), indent=2, sort_keys=True) + "\n"
    p.write_text(payload, encoding="utf-8")
    return p


def read_manifest(bundle_dir: Path) -> BundleManifest:
    """Read + validate `manifest.json`. Raises BundleManifestError on schema break."""
    p = bundle_dir / "manifest.json"
    if not p.is_file():
        raise BundleManifestError(f"manifest.json not found in {bundle_dir}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise BundleManifestError(f"manifest.json is not valid JSON: {e}") from e
    return BundleManifest.from_json(data)


def verify_bundle(bundle_dir: Path, manifest: BundleManifest | None = None) -> None:
    """Fail-closed verify: every manifest.sha256 entry matches the file on disk.

    `manifest` defaults to reading the bundle's own manifest.json. Pass
    one explicitly when verifying a downloaded bundle against a manifest
    obtained out-of-band.
    """
    if manifest is None:
        manifest = read_manifest(bundle_dir)
    for fn, expected in manifest.sha256.items():
        p = bundle_dir / fn
        if not p.is_file():
            raise BundleVerificationError(
                f"manifest hashes {fn!r} but the file is missing in {bundle_dir}"
            )
        actual = compute_file_sha256(p)
        if actual.lower() != expected.lower():
            raise BundleVerificationError(
                f"sha256 mismatch on {fn}: manifest={expected[:12]}…, "
                f"actual={actual[:12]}…"
            )
    for fn in BUNDLE_FILES_REQUIRED:
        if fn not in manifest.sha256:
            raise BundleVerificationError(
                f"manifest is missing a required hash for {fn!r}"
            )


# ---------------------------------------------------------------------
# Pull / resolve / install
# ---------------------------------------------------------------------

def parse_bundle_ref(ref: str) -> tuple[str, str, str]:
    """Parse `<namespace>/<name>[@<tag>]` into (namespace, name, tag).

    Tag defaults to `latest`. Namespace + name must match
    `[A-Za-z0-9_.-]+` to keep them filesystem-safe across platforms.
    """
    import re
    m = re.match(r"^([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?:@([A-Za-z0-9_.\-+]+))?$", ref)
    if not m:
        raise BundlePullError(
            f"bundle ref {ref!r} must look like '<namespace>/<name>[@<tag>]' "
            f"(allowed chars: [A-Za-z0-9_.-]; tag also allows '+')"
        )
    namespace, name, tag = m.group(1), m.group(2), m.group(3) or "latest"
    return namespace, name, tag


def is_allowed_pull(namespace: str) -> bool:
    """Domain allow-list for pull sources. Bypassed by env opt-out."""
    if bool(envconf.get('DAECORE_ALLOW_ARBITRARY_BUNDLES')):
        return True
    allowed_owner = envconf.get('DAECORE_BUNDLE_REGISTRY_OWNER')
    return namespace == allowed_owner


def _gh_api_releases_url(owner: str, repo: str, tag: str) -> str:
    """GitHub REST endpoint for a release tag."""
    if tag == "latest":
        return f"https://api.github.com/repos/{owner}/{repo}/releases/latest"
    enc_tag = urllib.parse.quote(tag, safe="")
    return f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{enc_tag}"


def _http_get_json(url: str, *, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "User-Agent": "daecore/pull",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status >= 400:
            raise BundlePullError(f"GET {url}: HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def _http_download(url: str, dest: Path, *, timeout: float = 300.0) -> None:
    """Stream-download to `dest`. Caller is responsible for verify-after-write."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "daecore/pull"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status >= 400:
            raise BundlePullError(f"GET {url}: HTTP {resp.status}")
        with open(dest, "wb") as f:
            shutil.copyfileobj(resp, f, length=1 << 16)


def resolve_release_assets(owner: str, repo: str, tag: str, bundle_name: str) -> dict[str, str]:
    """Return {asset_name → browser_download_url} for assets matching a bundle.

    Convention: a release publishes `<bundle_name>.tar.gz` and
    `<bundle_name>.manifest.json` as separate assets. This lets `pull`
    fetch the manifest first, validate, then commit to the (larger)
    archive download. Other assets in the release are ignored.
    """
    api_url = _gh_api_releases_url(owner, repo, tag)
    payload = _http_get_json(api_url)
    assets = payload.get("assets") or []
    wanted = {f"{bundle_name}.tar.gz", f"{bundle_name}.manifest.json"}
    out: dict[str, str] = {}
    for a in assets:
        n = a.get("name")
        u = a.get("browser_download_url")
        if n in wanted and u:
            out[n] = u
    missing = wanted - set(out)
    if missing:
        raise BundlePullError(
            f"release {tag!r} for {owner}/{repo} is missing expected assets: "
            f"{sorted(missing)} (found: {sorted(a.get('name') for a in assets)})"
        )
    return out


def _extract_tar_gz(archive: Path, dest: Path) -> None:
    """Extract a single-directory tar.gz. Path-traversal safe."""
    import tarfile
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        # Reject members that escape `dest` via `..` or absolute paths.
        # Python 3.12+ exposes `data_filter` which enforces this; we add
        # a belt-and-braces check for older interpreters.
        for member in tf.getmembers():
            target = (dest / member.name).resolve()
            if not str(target).startswith(str(dest.resolve())):
                raise BundlePullError(
                    f"tar archive contains unsafe path: {member.name!r}"
                )
        tf.extractall(dest, filter="data")  # type: ignore[arg-type]


def pull_bundle(
    ref: str,
    *,
    cache_root: Path | None = None,
    force: bool = False,
) -> Path:
    """Resolve, download, verify, and install a bundle.

    Returns the final bundle directory under `cache_root`. The directory
    is only created on successful verify; a failed pull leaves a
    `.rejected/` sibling with the partial download for forensics.

    `force=True` re-downloads even when an installed copy already
    verifies (useful when a release was re-cut with the same tag — rare,
    but possible).
    """
    namespace, name, tag = parse_bundle_ref(ref)
    if not is_allowed_pull(namespace):
        raise BundlePullError(
            f"refusing to pull from namespace {namespace!r}; not on allow-list. "
            f"To opt out (own risk: a typo'd or hostile bundle runs ONNX in "
            f"your process), set DAECORE_ALLOW_ARBITRARY_BUNDLES=1."
        )

    repo = envconf.get('DAECORE_BUNDLE_REGISTRY_REPO')
    cache_root = cache_root or _default_cache_root()
    dest = cache_root / namespace / name / tag

    if dest.is_dir() and not force:
        try:
            verify_bundle(dest)
            print(f"daecore pull: {ref} already installed at {dest}", file=sys.stderr)
            return dest
        except (BundleVerificationError, BundleManifestError):
            print(f"daecore pull: {dest} failed verify; re-pulling", file=sys.stderr)
            shutil.rmtree(dest)

    print(f"daecore pull: resolving {namespace}/{repo}@{tag} for bundle {name!r}", file=sys.stderr)
    assets = resolve_release_assets(namespace, repo, tag, name)
    manifest_url = assets[f"{name}.manifest.json"]
    archive_url = assets[f"{name}.tar.gz"]

    with tempfile.TemporaryDirectory(prefix="daecore-pull-") as tmp_str:
        tmp = Path(tmp_str)
        manifest_path = tmp / "manifest.json"
        archive_path = tmp / f"{name}.tar.gz"

        print(f"daecore pull: downloading manifest from {manifest_url}", file=sys.stderr)
        _http_download(manifest_url, manifest_path)
        try:
            manifest = BundleManifest.from_json(json.loads(manifest_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, BundleManifestError) as e:
            raise BundlePullError(f"manifest fetched from {manifest_url} is invalid: {e}") from e

        print(f"daecore pull: downloading archive from {archive_url}", file=sys.stderr)
        _http_download(archive_url, archive_path)

        extract_dir = tmp / "extract"
        _extract_tar_gz(archive_path, extract_dir)
        # Convention: archive root contains the bundle dir or its files
        # directly. If a single subdir came out of the tar, descend into it.
        members = [c for c in extract_dir.iterdir()]
        if len(members) == 1 and members[0].is_dir():
            staging = members[0]
        else:
            staging = extract_dir

        # Pin the manifest we just authenticated *into* the staged dir
        # so verify_bundle sees the same hashes. If the archive already
        # contained one, ours wins (the URL'd manifest is the authority).
        write_manifest(manifest, staging)

        try:
            verify_bundle(staging, manifest)
        except BundleVerificationError as e:
            rejected = cache_root / namespace / name / f"{tag}.rejected"
            if rejected.exists():
                shutil.rmtree(rejected)
            shutil.copytree(staging, rejected)
            raise BundlePullError(
                f"bundle verify failed: {e}. Partial download saved at "
                f"{rejected} for forensics; install path was NOT touched."
            ) from e

        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(staging, dest)

    print(f"daecore pull: installed {ref} → {dest}", file=sys.stderr)
    return dest


# ---------------------------------------------------------------------
# Publish (publisher-only) — lift gate + manifest write
# ---------------------------------------------------------------------

def _read_eval_recall_at_k(eval_json_path: Path, k: int) -> float:
    """Pull `metrics.overall.recall@k.point` out of an eval JSON.

    Tolerates the schema shape from `daecore eval`:
      eval.metrics.overall["recall@10"] = {"point": float, "lo": float, "hi": float}
    """
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    metrics = (((data.get("metrics") or {}).get("overall") or {}).get(f"recall@{k}")) or {}
    if "point" not in metrics:
        raise BundleLiftGateError(
            f"eval JSON {eval_json_path} is missing metrics.overall.recall@{k}.point"
        )
    return float(metrics["point"])


def assert_lift_gate(
    *,
    this_eval_json: Path,
    base_eval_json: Path,
    k: int = 10,
    min_lift_pp: float = DEFAULT_LIFT_GATE_PP,
) -> dict[str, float]:
    """Compare `recall@k` between this LoRA and the base model. Raises if lift < threshold.

    Returns the eval comparison block to embed in the manifest's `eval`
    field — point estimates only; CIs stay in the eval JSON proper.
    """
    this_r = _read_eval_recall_at_k(this_eval_json, k)
    base_r = _read_eval_recall_at_k(base_eval_json, k)
    delta_pp = (this_r - base_r) * 100.0
    if delta_pp < min_lift_pp:
        raise BundleLiftGateError(
            f"refusing to publish: held-out recall@{k} lift is {delta_pp:.2f}pp, "
            f"below the gate of {min_lift_pp}pp. Base={base_r:.4f}, this={this_r:.4f}. "
            f"Either retrain on a larger / better-curated golden set, or pass "
            f"`--lift-gate <pp>` to lower the bar (and document why)."
        )
    return {
        "k": k,
        "base_model_recall": round(base_r, 6),
        "this_lora_recall": round(this_r, 6),
        "delta_pp": round(delta_pp, 4),
        "lift_gate_pp": min_lift_pp,
    }


def build_manifest(
    *,
    bundle_dir: Path,
    name: str,
    daecore_version: str,
    base_model: str,
    embed_dim: int,
    lora: dict[str, Any] | None = None,
    training: dict[str, Any] | None = None,
    corpus: dict[str, Any] | None = None,
    golden_set_sha256: str | None = None,
    golden_set_size: int | None = None,
    eval_payload: dict[str, Any] | None = None,
) -> BundleManifest:
    """Compute file hashes and stitch together a `BundleManifest`."""
    hashes = compute_bundle_hashes(bundle_dir)
    gs: dict[str, Any] = {}
    if golden_set_sha256 is not None:
        gs["sha256"] = golden_set_sha256
    if golden_set_size is not None:
        gs["size"] = int(golden_set_size)
    return BundleManifest(
        schema_version=BUNDLE_SCHEMA_VERSION,
        daecore_version=daecore_version,
        name=name,
        base_model=base_model,
        embed_dim=int(embed_dim),
        sha256=hashes,
        lora=dict(lora or {}),
        training=dict(training or {}),
        corpus=dict(corpus or {}),
        golden_set=gs,
        eval=dict(eval_payload or {}),
    )


def publish_bundle(
    *,
    bundle_dir: Path,
    name: str,
    base_model: str,
    embed_dim: int,
    this_eval_json: Path,
    base_eval_json: Path,
    lift_gate_pp: float = DEFAULT_LIFT_GATE_PP,
    lift_gate_k: int = 10,
    lora: dict[str, Any] | None = None,
    training: dict[str, Any] | None = None,
    corpus: dict[str, Any] | None = None,
    golden_path: Path | None = None,
    daecore_version: str | None = None,
) -> tuple[BundleManifest, Path]:
    """Run the publish recipe end-to-end.

    Steps:
      1. Lift-gate eval check (refuse if delta < threshold).
      2. Hash bundle files; build manifest with reproducibility metadata.
      3. Write manifest.json into the bundle dir.

    Returns (manifest, bundle_dir). Caller handles tar.gz packaging +
    `gh release upload` (kept out of this function so unit tests don't
    need a network).
    """
    eval_block = assert_lift_gate(
        this_eval_json=this_eval_json,
        base_eval_json=base_eval_json,
        k=lift_gate_k,
        min_lift_pp=lift_gate_pp,
    )

    if daecore_version is None:
        from daecore._version import __version__ as daecore_version

    gs_sha: str | None = None
    gs_size: int | None = None
    if golden_path is not None and golden_path.is_file():
        gs_sha = compute_file_sha256(golden_path)
        with open(golden_path, encoding="utf-8") as f:
            gs_size = sum(1 for line in f if line.strip())

    manifest = build_manifest(
        bundle_dir=bundle_dir,
        name=name,
        daecore_version=daecore_version,
        base_model=base_model,
        embed_dim=embed_dim,
        lora=lora,
        training=training,
        corpus=corpus,
        golden_set_sha256=gs_sha,
        golden_set_size=gs_size,
        eval_payload=eval_block,
    )
    write_manifest(manifest, bundle_dir)
    return manifest, bundle_dir
