#!/usr/bin/env python3
"""Extract exact 5L (or N-pass) DSpark training shards (`taps`, `tok_ids`, `anchors`, `topk_ids`, `topk_logits`)
100% on local RTX 4080 (`rig`) using verified `InklingVarloopQLoRA`, matching `src/engine.rs` tap visits:
  - Tap 0: `cur` before prelude ip=5
  - Tap 1: `cur` before core ip=11 on pass = (n_pass - 2 if n_pass >= 5 else (1 if n_pass >= 2 else 0))
  - Tap 2: `cur` before core ip=17 on pass = n_pass - 1
  - Tap 3: final normed hidden `fout` after output_res_query + output_norm
"""
import argparse
import json
import os
import sys
import time
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, "/data/qlora")
from inkling_qlora_model import InklingVarloopQLoRA, rms_norm


@torch.no_grad()
def forward_with_taps(model: InklingVarloopQLoRA, input_ids: torch.Tensor):
    ids_cpu = input_ids.detach().cpu().long()
    emb = model.tok_embd_cpu.index_select(0, ids_cpu).to(model.device, non_blocking=True).float()
    cur = rms_norm(emb, model.tok_norm, model.eps)
    blocks = []
    taps = [None, None, None, None]

    # Prelude 0..6
    for ip in range(0, model.LOOP_START):
        if ip == 5:
            taps[0] = cur.to(torch.bfloat16).cpu()
        nxt = model._run_layer(ip, cur, tuple(blocks), None, None, lora_start=len(ids_cpu))
        if ip % model.BLOCK == 0:
            blocks.append(cur)
        cur = nxt

    prelude = cur
    prelude_blocks = list(blocks)
    bank0 = bank1 = None
    tap1_pass = (model.n_pass - 2) if model.n_pass >= 5 else (1 if model.n_pass >= 2 else 0)

    # Core 6..18 x n_pass
    for p_idx in range(model.n_pass):
        if p_idx > 0:
            cur = prelude
            blocks = list(prelude_blocks)
        m0 = bank0 if p_idx > 0 else None
        m1 = bank1 if p_idx > 0 else None
        for ip in range(model.LOOP_START, model.LOOP_END):
            if p_idx == tap1_pass and ip == 11:
                taps[1] = cur.to(torch.bfloat16).cpu()
            if p_idx == model.n_pass - 1 and ip == 17:
                taps[2] = cur.to(torch.bfloat16).cpu()
            nxt = model._run_layer(ip, cur, tuple(blocks), m0, m1, lora_start=len(ids_cpu))
            if ip % model.BLOCK == 0:
                blocks.append(cur)
            cur = nxt
        bank0 = blocks[len(prelude_blocks) + 1]
        bank1 = cur

    # Coda 18..24
    for ip in range(model.LOOP_END, model.N_PHYS):
        nxt = model._run_layer(ip, cur, tuple(blocks), None, None, lora_start=len(ids_cpu))
        if ip % model.BLOCK == 0:
            blocks.append(cur)
        cur = nxt

    h_out = model._attn_res_mix(blocks + [cur], model.output_res_query)[0]
    fout = rms_norm(h_out, model.output_norm, model.eps)
    taps[3] = fout.to(torch.bfloat16).cpu()
    return torch.stack(taps, dim=0), fout  # [4, T, E] bf16 CPU, [T, E] fp32 GPU


@torch.no_grad()
def extract_split(model: InklingVarloopQLoRA, jsonl_path: str, out_dir: str, max_len: int, n_spec: int, topk: int, max_anchors: int):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    with open(jsonl_path) as f:
        for line in f:
            if line.strip():
                ids = json.loads(line)["input_ids"][: max_len + n_spec + 1]
                if len(ids) >= 128 + n_spec + 1:
                    rows.append(ids)
    t0 = time.time()
    for i, ids in enumerate(rows):
        L = len(ids) - n_spec - 1
        inp = torch.tensor(ids[: L + n_spec], dtype=torch.long)
        taps_all, fout_all = forward_with_taps(model, inp)
        taps = taps_all[:, :L, :].contiguous()  # [4, L, E] bf16

        # Evenly spaced anchors in [32, L - 1]
        lo, hi = 32, L - 1
        step = max(1, (hi - lo) // max(1, max_anchors))
        anchors = list(range(lo, hi, step))[:max_anchors]
        if not anchors:
            continue

        # Gather post-softcap top-K logits at (anchor + s) for s in 0..n_spec
        pos_list = []
        for a in anchors:
            for s in range(n_spec):
                pos_list.append(a + s)
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=fout_all.device)
        h_sel = fout_all.index_select(0, pos_t)  # [N*K, E]

        tk_ids_chunks, tk_val_chunks = [], []
        for s0 in range(0, h_sel.shape[0], 64):
            lg = model.logits_from_hidden(h_sel[s0 : s0 + 64])  # [B, 200058]
            vals, idxs = torch.topk(lg, topk, dim=-1)
            tk_ids_chunks.append(idxs.cpu().to(torch.int32))
            tk_val_chunks.append(vals.cpu().to(torch.bfloat16))

        N = len(anchors)
        topk_ids = torch.cat(tk_ids_chunks, dim=0).view(N, n_spec, topk)
        topk_logits = torch.cat(tk_val_chunks, dim=0).view(N, n_spec, topk)

        shard = {
            "taps": taps,
            "tok_ids": torch.tensor(ids[: L + n_spec + 1], dtype=torch.int32),
            "anchors": torch.tensor(anchors, dtype=torch.int32),
            "topk_ids": topk_ids,
            "topk_logits": topk_logits,
        }
        torch.save(shard, os.path.join(out_dir, f"shard_{i:04d}.pt"))
        if (i + 1) % 25 == 0 or i + 1 == len(rows):
            print(f"[extract_5l] {out_dir}: {i+1}/{len(rows)} shards ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pass", type=int, default=5)
    ap.add_argument("--train-jsonl", default="/data/qlora/data/distill_4to2_train.jsonl")
    ap.add_argument("--val-jsonl", default="/data/qlora/data/distill_4to2_val.jsonl")
    ap.add_argument("--out-train", default="/data/shards_5l/train")
    ap.add_argument("--out-val", default="/data/shards_5l/val")
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--max-anchors", type=int, default=32)
    a = ap.parse_args()

    print(f"[extract_5l] loading InklingVarloopQLoRA (n_pass={a.n_pass}, lora_rank=0)...", flush=True)
    model = InklingVarloopQLoRA(
        weights_dir="/data/qlora/weights",
        io_safetensors="/data/dspark/inkling_io.safetensors",
        n_pass=a.n_pass,
        lora_rank=0,
        train_ctrl_lora=False,
        device="cuda",
        core_on_gpu=True,
    )
    model.eval()
    extract_split(model, a.val_jsonl, a.out_val, a.max_len, a.k, a.topk, a.max_anchors)
    extract_split(model, a.train_jsonl, a.out_train, a.max_len, a.k, a.topk, a.max_anchors)
    print("[extract_5l] DONE.", flush=True)


if __name__ == "__main__":
    main()
