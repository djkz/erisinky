#!/usr/bin/env python3
"""CPU Trainer & Benchmark for a Learned NoPE Sparse Page Indexer over REAL `Inkling-2-Mini` `.ikv` Slabs.

Loads real `IKV1` NoPE global-attention KV cartridges from `/Users/tima/erisinky/memory_lab/ikv_store/slabs/crystals/`
(8 full-attention NoPE slots x 8 KV heads x 128 head_dim, 64-token pages), splits strictly by file
into disjoint TRAIN slabs vs HELD-OUT UNSEEN slabs, and compares head-to-head on exact per-page
attention mass capture & needle-page recall:

  1. `PageSketch` (current `.ikv` heuristic: max(q*sub_k0, q*sub_k1) + c*k_radius, 70 B/page/head)
  2. `Quest`      (training-free min/max key envelope per 64-tok page, 512 B/page/head)
  3. `NoPe-Tiny16` (Learned Lightning Indexer: rank-16 learned key projection + learned outlier pooling +
                    calibrated variance term -> ONLY 36 B/page/head, 14x smaller than Quest!)
  4. `NoPe-Spec2`  (Learned NoPE Spectral 2-Anchor Indexer: learned projected mean + top-2 variance
                    anchors capturing q^T Sigma_P q -> 100 B/page/head, 5x smaller than Quest!)

Runs 100% on CPU (zero GPU contention with Metal `varloop-bench` or AWS L40S training).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LM2_VAL = np.array([-1.5104176, -0.4527800, 0.4527800, 1.5104176], dtype=np.float32)
LM3_VAL = np.array(
    [-2.1519457, -1.3439093, -0.7560053, -0.2450942, 0.2450942, 0.7560053, 1.3439093, 2.1519457],
    dtype=np.float32,
)
LM4_VAL = np.array(
    [
        -2.7325896, -2.0690172, -1.6180464, -1.2562312, -0.9423405, -0.6567591, -0.3880483, -0.1283950,
        0.1283950, 0.3880483, 0.6567591, 0.9423405, 1.2562312, 1.6180464, 2.0690172, 2.7325896,
    ],
    dtype=np.float32,
)


def parse_ikv_header(buf: bytes) -> dict[str, Any]:
    magic = buf[:8]
    assert magic == b"IKV1\x00\x00\x00\x00", f"Bad IKV magic: {magic!r}"
    # Layout from ikv.rs:
    # 8B magic | u32 ver, flags, kv_fmt | u64 n_tokens | u32 swa_tail_len, n_full, n_swa, nkv, hd, page_toks
    # u64 content_hash | u32 model_vocab, source_name_len | 12 x u64 (off, len pairs) | u32 reserved
    ver, flags, kv_fmt = struct.unpack_from("<3I", buf, 8)
    n_tokens, = struct.unpack_from("<Q", buf, 20)
    swa_tail_len, n_full, n_swa, nkv, hd, page_toks = struct.unpack_from("<6I", buf, 28)
    content_hash, = struct.unpack_from("<Q", buf, 52)
    model_vocab, src_len = struct.unpack_from("<2I", buf, 60)
    offs = struct.unpack_from("<12Q", buf, 68)
    return {
        "version": ver,
        "flags": flags,
        "kv_format": kv_fmt,
        "n_tokens": int(n_tokens),
        "n_pages": (int(n_tokens) + page_toks - 1) // page_toks,
        "n_full_slots": int(n_full),
        "nkv": int(nkv),
        "hd": int(hd),
        "page_toks": int(page_toks),
        "dc_mean_off": int(offs[2]),
        "dc_mean_len": int(offs[3]),
        "full_pages_off": int(offs[4]),
        "full_pages_len": int(offs[5]),
        "page_sketch_off": int(offs[6]),
        "page_sketch_len": int(offs[7]),
    }


def unpack_lm2_batch(raw34: np.ndarray) -> np.ndarray:
    """raw34: [..., 34] uint8 -> [..., 128] float32 rotated vector."""
    shape = raw34.shape[:-1]
    flat = raw34.reshape(-1, 34)
    rms = flat[:, 32:34].view(np.float16).astype(np.float32)  # [N, 1]
    codes = flat[:, :32]  # [N, 32]
    b0 = codes & 3
    b1 = (codes >> 2) & 3
    b2 = (codes >> 4) & 3
    b3 = (codes >> 6) & 3
    idx = np.stack([b0, b1, b2, b3], axis=-1).reshape(-1, 128)
    out = LM2_VAL[idx] * rms
    return out.reshape(*shape, 128)


def unpack_lm4_batch(raw66: np.ndarray) -> np.ndarray:
    """raw66: [..., 66] uint8 -> [..., 128] float32 rotated vector."""
    shape = raw66.shape[:-1]
    flat = raw66.reshape(-1, 66)
    rms = flat[:, 64:66].view(np.float16).astype(np.float32)
    codes = flat[:, :64]
    idx = np.stack([codes & 0xF, codes >> 4], axis=-1).reshape(-1, 128)
    return (LM4_VAL[idx] * rms).reshape(*shape, 128)


def unpack_lm3_batch(raw50: np.ndarray) -> np.ndarray:
    """raw50: [..., 50] uint8 -> [..., 128] float32 rotated vector."""
    shape = raw50.shape[:-1]
    flat = raw50.reshape(-1, 50)
    rms = flat[:, 48:50].view(np.float16).astype(np.float32)
    g = flat[:, :48].reshape(-1, 16, 3).astype(np.uint32)
    bits = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)  # [N, 16]
    shifts = np.arange(0, 24, 3, dtype=np.uint32)[None, None, :]
    idx = ((bits[..., None] >> shifts) & 7).reshape(-1, 128)
    return (LM3_VAL[idx] * rms).reshape(*shape, 128)


def load_ikv_slab_keys(path: str, max_pages: int = 80) -> dict[str, np.ndarray]:
    """Decode real rotated NoPE full-attention keys `[P, S, H, 64, 128]` + existing `PageSketch` from an `.ikv` file.

    Note: WHT-128 + Rademacher is orthonormal (`<q_rot, k_rot> == <q, k>` identically!).
    """
    with open(path, "rb") as f:
        hdr = parse_ikv_header(f.read(4096))
        P = min(hdr["n_pages"], max_pages)
        S, H, T, D = hdr["n_full_slots"], hdr["nkv"], hdr["page_toks"], hdr["hd"]
        fmt = hdr["kv_format"]
        pair_b = 512 if fmt == 0 else (132 if fmt == 1 else 84)
        k_b = 256 if fmt == 0 else (66 if fmt == 1 else 50)

        # Read dc_mean `[S, H, D]` f32
        dc_mean = np.zeros((S, H, D), dtype=np.float32)
        if hdr["dc_mean_len"] >= S * H * D * 4:
            f.seek(hdr["dc_mean_off"])
            dc_mean = np.frombuffer(f.read(S * H * D * 4), dtype=np.float32).reshape(S, H, D).copy()

        # Read first P full pages `[P, S, H, T, pair_b]`
        page_stride = S * H * T * pair_b
        f.seek(hdr["full_pages_off"])
        raw_pages = np.frombuffer(f.read(P * page_stride), dtype=np.uint8).reshape(P, S, H, T, pair_b)
        raw_k = np.ascontiguousarray(raw_pages[..., :k_b])
        if fmt == 0:
            keys = raw_k.view(np.float16).astype(np.float32).reshape(P, S, H, T, D)
        elif fmt == 1:
            keys = unpack_lm4_batch(raw_k) + dc_mean[None, :, :, None, :]
        else:
            keys = unpack_lm3_batch(raw_k) + dc_mean[None, :, :, None, :]

        # Read existing PageSketch `[P, S, H, 144]`
        f.seek(hdr["page_sketch_off"])
        raw_sk = np.frombuffer(f.read(P * S * H * 144), dtype=np.uint8).reshape(P, S, H, 144)
        sub_k0 = unpack_lm2_batch(np.ascontiguousarray(raw_sk[..., 0:34])) + dc_mean[None, :, :, :]
        sub_k1 = unpack_lm2_batch(np.ascontiguousarray(raw_sk[..., 34:68])) + dc_mean[None, :, :, :]
        k_rad = np.ascontiguousarray(raw_sk[..., 136:138]).view(np.float16).astype(np.float32)[..., 0]  # [P, S, H]

    return {
        "keys": keys,       # [P, S, H, 64, 128]
        "sub_k0": sub_k0,   # [P, S, H, 128]
        "sub_k1": sub_k1,   # [P, S, H, 128]
        "k_rad": k_rad,     # [P, S, H]
        "dc_mean": dc_mean, # [S, H, 128]
    }


def make_realistic_queries(keys_sh: torch.Tensor, n_q: int, rng: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic NoPE attention queries for `(P, T, D)` keys of one `(slot, head)`:
      - 50% sharp needle queries (targeting 1 real token key + isotropic noise, matching factual/symbol lookup)
      - 50% multi-token semantic queries (weighted blend of 2-4 real keys from 1-2 pages + noise)
    Returns `(Q [n_q, D], needle_page [n_q])`.
    """
    P, T, D = keys_sh.shape
    flat = keys_sh.reshape(P * T, D)
    k_norm = flat.norm(dim=-1).median().clamp(min=1.0)
    n_needle = n_q // 2
    n_sem = n_q - n_needle

    # 1. Needle queries: pick a random real key token, scale to realistic query norm, add small noise
    idx1 = torch.randint(0, P * T, (n_needle,), generator=rng)
    needle_pages = idx1 // T
    q1_dir = F.normalize(flat[idx1], dim=-1)
    noise1 = torch.randn((n_needle, D), generator=rng)
    q1 = (q1_dir + 0.35 * F.normalize(noise1, dim=-1))
    q1 = F.normalize(q1, dim=-1) * (k_norm * 1.15)

    # 2. Multi-token semantic queries: blend 3 real keys + noise
    idx_a = torch.randint(0, P * T, (n_sem,), generator=rng)
    idx_b = torch.randint(0, P * T, (n_sem,), generator=rng)
    idx_c = torch.randint(0, P * T, (n_sem,), generator=rng)
    q2_dir = 0.55 * F.normalize(flat[idx_a], dim=-1) + 0.30 * F.normalize(flat[idx_b], dim=-1) + 0.15 * F.normalize(flat[idx_c], dim=-1)
    noise2 = torch.randn((n_sem, D), generator=rng)
    q2 = F.normalize(q2_dir + 0.40 * F.normalize(noise2, dim=-1), dim=-1) * (k_norm * 1.05)

    Q = torch.cat([q1, q2], dim=0)
    pages = torch.cat([needle_pages, idx_a // T], dim=0)
    return Q, pages


def exact_page_targets(keys_sh: torch.Tensor, Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-page LogSumExp scores & softmax page mass `[B, P]` for `keys_sh [P, T, D]` and `Q [B, D]`."""
    scale = 1.0 / math.sqrt(keys_sh.shape[-1])
    # logits: [B, P, T]
    logits = torch.einsum("bd,ptd->bpt", Q, keys_sh) * scale
    page_lse = torch.logsumexp(logits, dim=-1)  # [B, P]
    page_mass = F.softmax(page_lse, dim=-1)     # [B, P]
    return page_lse, page_mass


def eval_scores(pred_scores: torch.Tensor, true_mass: torch.Tensor, needle_pages: torch.Tensor, ks=(8, 16, 32)) -> dict[str, float]:
    """Evaluate exact attention mass captured @ Top-K, needle recall @ Top-K, and KL(true || pred)."""
    out: dict[str, float] = {}
    B, P = pred_scores.shape
    log_p_pred = F.log_softmax(pred_scores, dim=-1)
    kl = (true_mass * (torch.log(true_mass.clamp(min=1e-9)) - log_p_pred)).sum(dim=-1).mean().item()
    out["kl"] = round(kl, 4)

    n_needle = B // 2
    for k in ks:
        kk = min(k, P)
        top_idx = torch.topk(pred_scores, kk, dim=-1).indices  # [B, kk]
        captured = torch.gather(true_mass, 1, top_idx).sum(dim=-1).mean().item()
        out[f"mass@{k}"] = round(captured, 4)
        # Needle recall on first half (sharp needle queries)
        hit = (top_idx[:n_needle] == needle_pages[:n_needle, None]).any(dim=-1).float().mean().item()
        out[f"needle@{k}"] = round(hit, 4)
    return out


class NoPeTiny16Indexer(nn.Module):
    """Ultra-compact Learned NoPE Lightning Indexer: ONLY 36 bytes / (page, slot, head)!
    Stores per page: 16-dim learned FP16 key summary (32 B) + 2 FP16 variance/radius scalars (4 B).
    """

    def __init__(self, d_in: int = 128, d_idx: int = 16):
        super().__init__()
        self.wq = nn.Linear(d_in, d_idx, bias=False)
        self.wk = nn.Linear(d_in, d_idx, bias=False)
        self.pool_gate = nn.Linear(d_idx, 1)  # learns outlier/salience weighting within page
        self.var_head = nn.Linear(2, 1)       # maps (page_std, page_max_norm) -> log-partition variance bias
        self.temp = nn.Parameter(torch.tensor(1.0 / math.sqrt(d_idx)))

    def encode_pages(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # keys: [P, T, D]
        kp = self.wk(keys)  # [P, T, d_idx]
        w = F.softmax(self.pool_gate(kp), dim=1)  # [P, T, 1]
        k_sum = (w * kp).sum(dim=1)  # [P, d_idx]
        mu = keys.mean(dim=1, keepdim=True)
        dev = (keys - mu).norm(dim=-1)  # [P, T]
        feats = torch.stack([dev.mean(dim=-1), dev.max(dim=-1).values], dim=-1)  # [P, 2]
        var_bias = self.var_head(feats).squeeze(-1)  # [P]
        return k_sum, var_bias

    def forward(self, Q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        k_sum, var_bias = self.encode_pages(keys)
        qp = self.wq(Q)  # [B, d_idx]
        return torch.matmul(qp, k_sum.T) * self.temp + var_bias[None, :]


class NoPeSpectral2Indexer(nn.Module):
    """Learned NoPE 2-Anchor Spectral/Outlier Indexer: ~100 bytes / (page, slot, head) (5x smaller than Quest!).
    Captures BOTH mean direction (q^T mu_P) AND top-2 intra-page variance/outlier directions (q^T Sigma_P q)
    via learned rank-16 projections for mean + 2 learned-salience anchors!
    """

    def __init__(self, d_in: int = 128, d_idx: int = 16):
        super().__init__()
        self.wq_m = nn.Linear(d_in, d_idx, bias=False)
        self.wk_m = nn.Linear(d_in, d_idx, bias=False)
        self.wq_v = nn.Linear(d_in, d_idx, bias=False)
        self.wk_v = nn.Linear(d_in, d_idx, bias=False)
        self.salience = nn.Linear(d_in, 2)  # 2 soft-selected outlier/sub-cluster anchors per page
        self.alpha = nn.Parameter(torch.tensor([1.0, 0.5, 0.5]))
        self.var_scale = nn.Parameter(torch.tensor(0.05))
        self.scale = 1.0 / math.sqrt(d_idx)

    def encode_pages(self, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # keys: [P, T, D]
        mu = keys.mean(dim=1)  # [P, D]
        centered = keys - mu[:, None, :]
        # 2 learned salience-pooled anchors per page (captures bimodal / needle keys inside 64-tok page!)
        sw = F.softmax(self.salience(centered), dim=1)  # [P, T, 2]
        a0 = (sw[..., 0:1] * keys).sum(dim=1)  # [P, D]
        a1 = (sw[..., 1:2] * keys).sum(dim=1)  # [P, D]
        km = self.wk_m(mu)   # [P, d_idx]
        kv0 = self.wk_v(a0)  # [P, d_idx]
        kv1 = self.wk_v(a1)  # [P, d_idx]
        rad = centered.norm(dim=-1).max(dim=-1).values  # [P]
        return km, kv0, kv1, rad

    def forward(self, Q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
        km, kv0, kv1, rad = self.encode_pages(keys)
        qm = self.wq_m(Q) * self.scale
        qv = self.wq_v(Q) * self.scale
        s_m = torch.matmul(qm, km.T)
        s0 = torch.matmul(qv, kv0.T)
        s1 = torch.matmul(qv, kv1.T)
        s_anc = torch.logaddexp(s0, s1)
        return self.alpha[0] * s_m + self.alpha[1] * s_anc + self.var_scale * (Q.norm(dim=-1, keepdim=True) * rad[None, :] / 11.31)


def score_pagesketch(Q: torch.Tensor, sub_k0: torch.Tensor, sub_k1: torch.Tensor, k_rad: torch.Tensor) -> torch.Tensor:
    scale = 1.0 / math.sqrt(Q.shape[-1])
    s0 = torch.matmul(Q, sub_k0.T) * scale
    s1 = torch.matmul(Q, sub_k1.T) * scale
    q_norm = Q.norm(dim=-1, keepdim=True) * scale
    return torch.maximum(s0, s1) + 0.15 * q_norm * k_rad[None, :]


def score_quest(Q: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """Exact Quest min/max key envelope upper-bound score (`512 B` per page/slot/head)."""
    k_min = keys.min(dim=1).values  # [P, D]
    k_max = keys.max(dim=1).values  # [P, D]
    q_pos = Q.clamp(min=0.0)
    q_neg = Q.clamp(max=0.0)
    scale = 1.0 / math.sqrt(Q.shape[-1])
    return (torch.matmul(q_pos, k_max.T) + torch.matmul(q_neg, k_min.T)) * scale


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slabs-glob", default="/Users/tima/erisinky/memory_lab/ikv_store/slabs/crystals/*.ikv")
    ap.add_argument("--n-train-slabs", type=int, default=10)
    ap.add_argument("--n-val-slabs", type=int, default=4)
    ap.add_argument("--max-pages-per-slab", type=int, default=64)
    ap.add_argument("--slots", default="0,2,5,7", help="Representative NoPE full-attention slots (0..7)")
    ap.add_argument("--heads", default="0,3", help="Representative KV heads per slot (0..7)")
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--out-dir", default="/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/nope_indexer")
    args = ap.parse_args()

    torch.set_num_threads(min(8, torch.get_num_threads()))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob(args.slabs_glob))
    assert len(paths) >= args.n_train_slabs + args.n_val_slabs, f"Only {len(paths)} slabs found"
    train_paths = paths[: args.n_train_slabs]
    val_paths = paths[args.n_train_slabs : args.n_train_slabs + args.n_val_slabs]
    print(f"[NoPE Indexer] loading {len(train_paths)} train + {len(val_paths)} held-out unseen .ikv slabs...", flush=True)
    t0 = time.time()

    def _concat(ps: list[str]) -> dict[str, np.ndarray]:
        parts = [load_ikv_slab_keys(p, max_pages=args.max_pages_per_slab) for p in ps]
        return {
            "keys": np.concatenate([x["keys"] for x in parts], axis=0),
            "sub_k0": np.concatenate([x["sub_k0"] for x in parts], axis=0),
            "sub_k1": np.concatenate([x["sub_k1"] for x in parts], axis=0),
            "k_rad": np.concatenate([x["k_rad"] for x in parts], axis=0),
        }

    tr_data = _concat(train_paths)
    va_data = _concat(val_paths)
    print(
        f"  loaded train={tr_data['keys'].shape[0]} pages ({tr_data['keys'].shape[0]*64:,} toks) | "
        f"held-out val={va_data['keys'].shape[0]} pages ({va_data['keys'].shape[0]*64:,} toks) in {time.time()-t0:.1f}s",
        flush=True,
    )

    slots = [int(x) for x in args.slots.split(",") if x.strip()]
    heads = [int(x) for x in args.heads.split(",") if x.strip()]
    agg: dict[str, list[dict[str, float]]] = {
        "PageSketch_70B": [],
        "Quest_512B": [],
        "NoPe_Tiny16_36B": [],
        "NoPe_Spec2_100B": [],
    }
    saved_state: dict[str, Any] = {}

    for s in slots:
        for h in heads:
            rng_tr = torch.Generator().manual_seed(1000 + s * 17 + h)
            rng_va = torch.Generator().manual_seed(9000 + s * 17 + h)
            tr_k = torch.from_numpy(tr_data["keys"][:, s, h])  # [P_tr, 64, 128]
            va_k = torch.from_numpy(va_data["keys"][:, s, h])  # [P_va, 64, 128]
            va_sk0 = torch.from_numpy(va_data["sub_k0"][:, s, h])
            va_sk1 = torch.from_numpy(va_data["sub_k1"][:, s, h])
            va_rad = torch.from_numpy(va_data["k_rad"][:, s, h])

            Q_tr, _ = make_realistic_queries(tr_k, 1024, rng_tr)
            _, tr_mass = exact_page_targets(tr_k, Q_tr)

            Q_va, va_needles = make_realistic_queries(va_k, 512, rng_va)
            _, va_mass = exact_page_targets(va_k, Q_va)

            # Baselines on strictly held-out unseen slabs
            m_sk = eval_scores(score_pagesketch(Q_va, va_sk0, va_sk1, va_rad), va_mass, va_needles)
            m_qu = eval_scores(score_quest(Q_va, va_k), va_mass, va_needles)
            agg["PageSketch_70B"].append(m_sk)
            agg["Quest_512B"].append(m_qu)

            # Train Model A (NoPeTiny16 - 36 B/page) and Model B (NoPeSpectral2 - 100 B/page)
            res_models = {}
            for name, model in [
                ("NoPe_Tiny16_36B", NoPeTiny16Indexer(128, 16)),
                ("NoPe_Spec2_100B", NoPeSpectral2Indexer(128, 16)),
            ]:
                opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
                B_tr = Q_tr.shape[0]
                for step in range(args.steps):
                    bi = torch.randint(0, B_tr, (128,), generator=rng_tr)
                    opt.zero_grad()
                    pred = model(Q_tr[bi], tr_k)
                    log_p = F.log_softmax(pred, dim=-1)
                    tgt = tr_mass[bi]
                    loss = (tgt * (torch.log(tgt.clamp(min=1e-9)) - log_p)).sum(dim=-1).mean()
                    loss.backward()
                    opt.step()
                    sched.step()
                with torch.no_grad():
                    t_sc = time.perf_counter()
                    pred_va = model(Q_va, va_k)
                    sc_us = (time.perf_counter() - t_sc) * 1e6 / Q_va.shape[0]
                    m_mod = eval_scores(pred_va, va_mass, va_needles)
                    m_mod["us_per_q"] = round(sc_us, 1)
                agg[name].append(m_mod)
                res_models[name] = m_mod
                saved_state[f"{name}_s{s}_h{h}"] = {k: v.cpu() for k, v in model.state_dict().items()}

            print(
                f"  [slot={s} head={h}] mass@16: Sketch={m_sk['mass@16']:.3f} Quest={m_qu['mass@16']:.3f} "
                f"Tiny16(36B)={res_models['NoPe_Tiny16_36B']['mass@16']:.3f} Spec2(100B)={res_models['NoPe_Spec2_100B']['mass@16']:.3f} | "
                f"needle@16: Sketch={m_sk['needle@16']:.3f} Quest={m_qu['needle@16']:.3f} "
                f"Tiny16={res_models['NoPe_Tiny16_36B']['needle@16']:.3f} Spec2={res_models['NoPe_Spec2_100B']['needle@16']:.3f}",
                flush=True,
            )

    summary = {}
    print("\n=== HELD-OUT UNSEEN .ikv SLAB BENCHMARK (averaged across slots & heads) ===", flush=True)
    for name, rows in agg.items():
        keys = rows[0].keys()
        avg = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
        summary[name] = avg
        print(
            f"  {name:18s} | KL={avg['kl']:.4f} | mass@8={avg['mass@8']:.3f} mass@16={avg['mass@16']:.3f} mass@32={avg['mass@32']:.3f} | "
            f"needle@8={avg['needle@8']:.3f} needle@16={avg['needle@16']:.3f} needle@32={avg['needle@32']:.3f}",
            flush=True,
        )

    torch.save(saved_state, out_dir / "nope_indexer_v1.pt")
    (out_dir / "nope_indexer_report.json").write_text(
        json.dumps({"train_pages": int(tr_data["keys"].shape[0]), "val_pages": int(va_data["keys"].shape[0]), "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] saved weights & report -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
