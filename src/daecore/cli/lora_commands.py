"""LoRA bundle CLI commands."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def cmd_train(args):
    """Archived stub: LoRA training is no longer part of the shipped wheel."""
    print(
        "daecore train is not packaged in this release.\n"
        "The default embedder remains BAAI/bge-base-en-v1.5. "
        "Daecore can still load externally produced LoRA bundles via "
        "DAECORE_LORA_ONNX_DIR or `daecore pull`.\n"
        "See docs/fine-tuning-lora.md for the training workflow shape.",
        file=sys.stderr,
    )
    return 0

def cmd_pull(args):
    """Fetch + verify a LoRA bundle from a GitHub Release.

    Trust chain: TLS to github.com authenticates the manifest URL,
    SHA256 entries inside the manifest authenticate every file in the
    archive. Any mismatch saves the partial pull to a `.rejected/`
    sibling and refuses to write into the install path.
    """
    from daecore.inference import lora_bundle as lb
    cache_root = Path(args.cache) if getattr(args, 'cache', None) else None
    try:
        dest = lb.pull_bundle(args.ref, cache_root=cache_root, force=args.force)
    except (lb.BundlePullError, lb.BundleVerificationError, lb.BundleManifestError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"\nbundle: {dest}\nto use:\n"
          f"  export DAECORE_EMBED_MODEL=daecore/{dest.name}\n"
          f"  export DAECORE_LORA_ONNX_DIR={dest}\n"
          f"  daecore refresh   # re-indexes against the pulled embedder",
          file=sys.stderr)
    return 0


def cmd_publish(args):
    """Publisher-only: write `manifest.json` into a bundle dir, gated on lift.

    Refuses to write when the held-out recall@10 lift over the base
    model is below the threshold (default 3pp). The `--upload-tag` flag
    is intentionally NOT a network upload — call `gh release upload`
    yourself after this command succeeds. Keeping the upload step out
    of this command means CI can publish without granting `gh` write
    scope to daecore's process.
    """
    from daecore.inference import lora_bundle as lb
    bundle_dir = Path(args.bundle_dir)
    if not bundle_dir.is_dir():
        print(f"ERROR: bundle dir not found: {bundle_dir}", file=sys.stderr)
        return 1

    try:
        lora = json.loads(args.lora) if args.lora else None
        training = json.loads(args.training) if args.training else None
        corpus = json.loads(args.corpus) if args.corpus else None
    except json.JSONDecodeError as e:
        print(f"ERROR: --lora / --training / --corpus must be JSON: {e}", file=sys.stderr)
        return 1

    try:
        manifest, _ = lb.publish_bundle(
            bundle_dir=bundle_dir,
            name=args.name,
            base_model=args.base_model,
            embed_dim=args.embed_dim,
            this_eval_json=Path(args.eval_json),
            base_eval_json=Path(args.base_eval_json),
            lift_gate_pp=args.lift_gate,
            lift_gate_k=args.lift_gate_k,
            lora=lora,
            training=training,
            corpus=corpus,
            golden_path=Path(args.golden) if args.golden else None,
        )
    except (lb.BundleLiftGateError, lb.BundleVerificationError,
            lb.BundleManifestError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print(f"\ndaecore publish: wrote manifest for {manifest.name}\n"
          f"  bundle: {bundle_dir}\n"
          f"  recall@{manifest.eval.get('k')}: "
          f"{manifest.eval.get('this_lora_recall')} "
          f"(base {manifest.eval.get('base_model_recall')}, "
          f"+{manifest.eval.get('delta_pp')}pp)\n"
          f"\nNext: package + upload assets, e.g.\n"
          f"  tar -czf {manifest.name.split('/')[-1]}.tar.gz -C {bundle_dir.parent} {bundle_dir.name}\n"
          f"  gh release upload <tag> {manifest.name.split('/')[-1]}.tar.gz "
          f"{bundle_dir}/manifest.json --repo <owner>/<repo>",
          file=sys.stderr)
    return 0
