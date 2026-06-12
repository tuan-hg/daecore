"""Export a comprehension-classifier model directory to ONNX.

Development tooling: requires torch + transformers (never a user dependency).
Reads a transformers sequence-classification checkpoint and writes
`model.onnx` (+ `onnx-manifest.json`) INTO the same directory, alongside the
existing `tokenizer.json`/`config.json` — producing the bundle the runtime's
ONNX backend auto-detects. The original weights stay in place: the serving
version string hashes `model.safetensors`, so the exported engine keeps the
exact classifier identity it was exported from.

Usage:
    python scripts/export_classifier_onnx.py <model_dir> [--opset 17]

The export emits logits only (the checkpoint's `output_hidden_states: true`
is overridden) with dynamic batch/sequence axes. DeBERTa-v3 has
`type_vocab_size: 0`, so the graph takes `input_ids` + `attention_mask` and
no token_type_ids. A built-in smoke check compares ONNX logits against torch
on real premise/hypothesis pairs before declaring success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model_dir', type=Path)
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()

    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model_dir: Path = args.model_dir.resolve()
    out_path = model_dir / 'model.onnx'

    print(f'loading {model_dir} (transformers {transformers.__version__}, '
          f'torch {torch.__version__})', flush=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        output_hidden_states=False,
        attn_implementation='eager',
        torch_dtype=torch.float32,
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

    class _LogitsOnly(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(
                input_ids=input_ids, attention_mask=attention_mask,
            ).logits

    wrapper = _LogitsOnly(model).eval()

    enc = tokenizer(
        ['The daemon restarts via the launcher.', 'Brackets break wildcards.'],
        ['This text states a rule.', 'This text warns about a pitfall.'],
        truncation='only_first', max_length=64, padding=True,
        return_tensors='pt',
    )
    dummy = (enc['input_ids'], enc['attention_mask'])

    print(f'exporting -> {out_path} (opset {args.opset})', flush=True)
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy,
            str(out_path),
            input_names=['input_ids', 'attention_mask'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch', 1: 'sequence'},
                'attention_mask': {0: 'batch', 1: 'sequence'},
                'logits': {0: 'batch'},
            },
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    # Smoke parity on a different batch shape than the trace dummy, so a
    # baked sequence-length constant cannot pass silently.
    import numpy as np
    import onnxruntime as ort

    probe = tokenizer(
        ['Always quote interpreter paths containing spaces; activation '
         'scripts break otherwise and the failure is silent.'] * 3,
        ['This text states a rule, convention, or invariant that must be '
         'followed.',
         'This text warns about a specific bug, mistake, or pitfall.',
         'This text describes how an artifact, system, mechanism, schema, '
         'or procedure is structured or works.'],
        truncation='only_first', max_length=320, padding=True,
        return_tensors='pt',
    )
    with torch.no_grad():
        ref = wrapper(probe['input_ids'], probe['attention_mask']).numpy()
    sess = ort.InferenceSession(str(out_path), providers=['CPUExecutionProvider'])
    got = sess.run(['logits'], {
        'input_ids': probe['input_ids'].numpy(),
        'attention_mask': probe['attention_mask'].numpy(),
    })[0]
    max_delta = float(np.max(np.abs(ref - got)))
    print(f'smoke parity: max |logit delta| = {max_delta:.3e}', flush=True)
    if max_delta > 1e-3:
        print('FAIL: ONNX logits diverge from torch beyond 1e-3', file=sys.stderr)
        return 1

    manifest = {
        'opset': args.opset,
        'inputs': ['input_ids', 'attention_mask'],
        'outputs': ['logits'],
        'torch_version': torch.__version__,
        'transformers_version': transformers.__version__,
        'source_weights_sha256': _sha256(model_dir / 'model.safetensors'),
        'model_onnx_sha256': _sha256(out_path),
        'smoke_max_logit_delta': max_delta,
    }
    (model_dir / 'onnx-manifest.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8',
    )
    size_mb = out_path.stat().st_size / (1 << 20)
    print(f'wrote model.onnx ({size_mb:.0f} MB) + onnx-manifest.json', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
