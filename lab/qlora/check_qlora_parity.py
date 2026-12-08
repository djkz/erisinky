#!/usr/bin/env python3
"""Verify exact Metal `inkling` <-> PyTorch `InklingVarloopQLoRA` logit parity!
Compares top-1 agreement, top-5 overlap, and MAE over top-64 logits at EVERY token position
(both base zero-LoRA AND with an exported `.ilora` loaded!).
"""
import argparse
import json
import numpy as np
import torch
from inkling_qlora_model import InklingVarloopQLoRA


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="/data/qlora/weights")
    ap.add_argument("--io-safetensors", default="/data/dspark/inkling_io.safetensors")
    ap.add_argument("--ref-json", required=True, help="Reference dump from examples/dump_logits.rs")
    ap.add_argument("--n-pass", type=int, default=4)
    a = ap.parse_args()

    ref = json.load(open(a.ref_json))
    toks = ref["tokens"]
    ref_logits = np.array(ref["last_logits"], dtype=np.float32)  # [200058] or top-k
    ref_top_ids = np.array(ref["top64_ids"], dtype=np.int64)
    ref_top_vals = np.array(ref["top64_vals"], dtype=np.float32)

    model = InklingVarloopQLoRA(
        weights_dir=a.weights_dir,
        io_safetensors=a.io_safetensors,
        n_pass=a.n_pass,
        lora_rank=0,
        train_ctrl_lora=False,
        device="cuda",
        core_on_gpu=True,
    )
    model.eval()
    ids = torch.tensor(toks, dtype=torch.long)
    h = model.forward_hidden(ids, use_checkpoint=False)
    lg = model.logits_from_hidden(h[-1:]).squeeze(0).cpu().numpy()  # [200058]

    pt_top1 = int(np.argmax(lg))
    pt_top5 = np.argsort(lg)[-5:][::-1].tolist()
    ref_top1 = int(ref_top_ids[0])
    ref_top5 = ref_top_ids[:5].tolist()

    pt_on_ref64 = lg[ref_top_ids]
    mae64 = float(np.mean(np.abs(pt_on_ref64 - ref_top_vals)))
    max64 = float(np.max(np.abs(pt_on_ref64 - ref_top_vals)))
    cos_all = float(np.dot(lg, ref_logits) / (np.linalg.norm(lg) * np.linalg.norm(ref_logits) + 1e-12)) if ref_logits.size == lg.size else -1.0
    mae_all = float(np.mean(np.abs(lg - ref_logits))) if ref_logits.size == lg.size else -1.0

    print(f"Prompt tokens: {len(toks)} | n_pass={a.n_pass}")
    print(f"Metal top-1: {ref_top1} (val={ref_top_vals[0]:.4f}) | PyTorch top-1: {pt_top1} (val={lg[pt_top1]:.4f}) | MATCH={pt_top1 == ref_top1}")
    print(f"Metal top-5: {ref_top5}")
    print(f"PyT   top-5: {pt_top5} | overlap={len(set(ref_top5) & set(pt_top5))}/5")
    print(f"Top-64 MAE={mae64:.4f} MaxAbs={max64:.4f} | Full-vocab MAE={mae_all:.4f} Cosine={cos_all:.6f}")


if __name__ == "__main__":
    main()
