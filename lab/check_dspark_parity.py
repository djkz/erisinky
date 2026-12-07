#!/usr/bin/env python3
"""Verify numerical parity between Metal `harvest-dspark --dump-draft` and PyTorch `dspark_model.py`.

Run on `rig`:
  /data/ml/.venv/bin/python /data/dspark/check_dspark_parity.py \
      /data/shards/parity/shard_00000.safetensors \
      /data/shards/parity/shard_00000.draft.safetensors
"""
import argparse
import sys
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

sys.path.insert(0, "/data/dspark")
from dspark_model import Inkling2DSparkModel, DS_E, DS_BLOCK, DS_RANK, DS_LOCAL_WIN, rms_norm


@torch.no_grad()
def forward_autoregressive(model, taps, tok_ids, anchors, draft_ids, tok_embd, tok_norm, lm_head):
    """Run DSpark autoregressively feeding Metal's exact `draft_ids[:, s-1]` into step `s`."""
    device = taps.device
    L = taps.shape[1]
    N, K = draft_ids.shape
    p0_t = anchors.to(device=device, dtype=torch.long)

    alpha = F.softmax(model.fuse_weight.float(), dim=-1).to(taps.dtype)
    mixed = torch.einsum("rc,cle->rle", alpha, taps)
    pos_ctx = torch.arange(0, L, device=device)
    ctx_kv = [model.layers[i].build_ctx_kv(mixed[i], pos_ctx) for i in range(3)]
    f_rnn_all = rms_norm(mixed[3], model.markov_dflare_norm)

    emb0 = rms_norm(tok_embd[tok_ids[p0_t]], tok_norm).unsqueeze(1)
    masks = model.mask_embed.view(1, 1, DS_E).expand(N, DS_BLOCK - 1, DS_E)
    res = torch.cat([emb0, masks], dim=1)

    pos_blk = p0_t.unsqueeze(1) + torch.arange(DS_BLOCK, device=device).unsqueeze(0)
    j = pos_ctx.view(1, L)
    p0_col = p0_t.view(N, 1)
    mask_global = (j < p0_col).view(N, 1, 1, L)
    mask_local = ((j < p0_col) & (j >= (p0_col - DS_LOCAL_WIN))).view(N, 1, 1, L)

    for i, ly in enumerate(model.layers):
        res = ly.forward_blocks_batched(
            res, ctx_kv[i][0], ctx_kv[i][1], p0_t, pos_blk,
            mask_local if ly.is_local else mask_global,
        )

    hidden = rms_norm(res[:, 1 : 1 + K, :], model.norm_weight)
    fr = f_rnn_all[p0_t - 1]
    state = torch.zeros(N, DS_RANK, device=device, dtype=torch.float32)
    rnn_w = model.markov_rnn_proj.weight.float()
    rnn_b = model.markov_rnn_proj.bias.float()

    logits_steps = []
    for s in range(K):
        prev_toks = tok_ids[p0_t] if s == 0 else draft_ids[:, s - 1].to(device=device, dtype=torch.long)
        w1 = model.markov_w1(prev_toks).float()
        inp = torch.cat([state, w1, hidden[:, s, :].float(), fr.float()], dim=-1)
        raw = F.linear(inp, rnn_w, rnn_b)
        r0, r1, r2 = raw.chunk(3, dim=-1)
        g = torch.sigmoid(r0)
        cand = torch.tanh(r1)
        state = g * state + (1.0 - g) * cand
        latent = torch.tanh(r2).to(hidden.dtype)
        eff_h = hidden[:, s, :] + model.markov_hidden_out(latent)
        lg = F.linear(eff_h, lm_head).float()
        if model.softcap > 0.0:
            lg = model.softcap * torch.tanh(lg / model.softcap)
        logits_steps.append(lg)
    return torch.stack(logits_steps, dim=1)  # [N, K, V]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shard", help="shard_NNNNN.safetensors")
    ap.add_argument("draft", help="shard_NNNNN.draft.safetensors")
    ap.add_argument("--mtp", default="/data/dspark/varloop-mtp.safetensors")
    ap.add_argument("--io", default="/data/dspark/inkling_io.safetensors")
    ap.add_argument("--max-anchors", type=int, default=64)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Inkling2DSparkModel(n_vocab=201024, softcap=30.0).to(device)
    model.load_mtp_safetensors(args.mtp)
    io = load_file(args.io)
    tok_embd = io["token_embd.weight"].to(device=device, dtype=torch.bfloat16)
    tok_norm = io["token_embd_norm.weight"].to(device=device, dtype=torch.bfloat16)
    lm_head = io["output.weight"][:200058].to(device=device, dtype=torch.bfloat16)

    sh = load_file(args.shard)
    dr = load_file(args.draft)
    N = min(args.max_anchors, sh["anchors"].shape[0])
    taps = sh["taps"].to(device=device, dtype=torch.bfloat16)
    tok_ids = sh["tok_ids"].to(device=device, dtype=torch.long)
    anchors = sh["anchors"][:N]
    draft_ids = dr["draft_ids"][:N]
    metal_tids = dr["draft_topk_ids"][:N].to(device=device, dtype=torch.long)
    metal_tlg = dr["draft_topk_logits"][:N].to(device=device, dtype=torch.float32)

    pt_logits = forward_autoregressive(model, taps, tok_ids, anchors, draft_ids, tok_embd, tok_norm, lm_head)
    pt_top1 = pt_logits.argmax(dim=-1).cpu()
    K = draft_ids.shape[1]

    print(f"Parity check on {args.shard} ({N} anchors x K={K}):")
    for s in range(K):
        agree = (pt_top1[:, s] == draft_ids[:, s].long()).float().mean().item() * 100.0
        pt_at_metal = pt_logits[:, s, :].gather(dim=-1, index=metal_tids[:, s, :])
        diff = (pt_at_metal - metal_tlg[:, s, :]).abs()
        print(
            f"  step {s}: top-1 agree={agree:6.2f}%  "
            f"top64 logit MAE={diff.mean().item():.4f}  p95={diff.quantile(0.95).item():.4f}  max={diff.max().item():.4f}"
        )


if __name__ == "__main__":
    main()
