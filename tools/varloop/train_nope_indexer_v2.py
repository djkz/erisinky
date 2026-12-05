#!/usr/bin/env python3
"""NoPE Sparse Page Indexer v2: True Long-Context (~64K-100K stitched tokens = 1,000+ pages!)
CPU Benchmark & Trainer over REAL `Inkling-2-Mini` `.ikv` Conversation Slabs.

Key discovery from v1:
  NoPE keys in Inkling-2-Mini are high-rank/isotropic after WHT-128, so low-rank truncation (d=16)
  loses precision, while full-128-dim 2-bit WHT sketches (`PageSketch_70B`) beat `Quest_512B` by +9pp
  at 7.3x fewer bytes!

v2 tests 3 full-128-dim learned indexers on STRICTLY UNSEEN stitched `.ikv` slabs (`~64K-100K` tokens,
true 1-3% top-K page sparsity!):
  1. `PageSketch_70B`      (existing `.ikv` heuristic: max(q*sub0, q*sub1) + 0.15*q_norm*k_rad)
  2. `Quest_512B`          (training-free min/max envelope, 512 B/page/head)
  3. `CalibSketch_70B`     (ZERO-BYTE-OVERHEAD learned upgrade on EXISTING `.ikv` sketches:
                            learned per-(slot,head) full-128-dim metric w, logsumexp temp, bg_k + k_rad head!)
  4. `Salience4x16_138B`   (Learned 4-subblock salience-weighted WHT-2bit sketch + calibrated radius:
                            138 B/page/head = 3.7x smaller than Quest, keeps full 128-dim needle precision!)
  5. `KMeans4_138B`        (4-prototype 2-bit WHT page centroids via fast 2-step spherical k-means + learned scorer!)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_nope_indexer import (
    LM2_VAL,
    eval_scores,
    exact_page_targets,
    load_ikv_slab_keys,
    make_realistic_queries,
    score_pagesketch,
    score_quest,
)


def quantize_wht2_sim(x: torch.Tensor) -> torch.Tensor:
    """Exact straight-through simulation of `.ikv` 2-bit Lloyd-Max (`34 B` per 128-dim vector)."""
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    xn = x / rms
    # Thresholds: -0.9815988, 0.0, +0.9815988 -> levels: -1.5104, -0.4528, +0.4528, +1.5104
    q = torch.where(
        xn < -0.9815988,
        torch.full_like(xn, -1.5104176),
        torch.where(
            xn < 0.0,
            torch.full_like(xn, -0.4527800),
            torch.where(xn < 0.9815988, torch.full_like(xn, 0.4527800), torch.full_like(xn, 1.5104176)),
        ),
    )
    q_scaled = q * rms
    return x + (q_scaled - x).detach()


def build_4x16_subblocks(keys: torch.Tensor, dc_mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute 4 x 16-token sub-block 2-bit sketches (centered around dc_mean) + sub-block radii.
    keys: [P, 64, 128], dc_mean: [128] -> (subs [P, 4, 128], rads [P, 4])
    """
    P = keys.shape[0]
    blocks = keys.reshape(P, 4, 16, 128)
    mu = blocks.mean(dim=2)  # [P, 4, 128]
    centered_mu = mu - dc_mean[None, None, :]
    subs = quantize_wht2_sim(centered_mu) + dc_mean[None, None, :]
    rads = (blocks - mu[:, :, None, :]).norm(dim=-1).max(dim=-1).values  # [P, 4]
    return subs, rads


def build_kmeans4_prototypes(keys: torch.Tensor, dc_mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast 2-step 4-prototype clustering inside each 64-tok page (captures outlier/needle clusters!)
    quantized to exact 2-bit WHT (`4 * 34 B + 2 B = 138 B/page/head`).
    """
    P, T, D = keys.shape
    # Initialize 4 prototypes deterministically: mean + 3 farthest-norm/subblock anchors
    c = keys.reshape(P, 4, 16, D).mean(dim=2)  # [P, 4, D]
    # Replace prototype 3 with max-deviation outlier token in page!
    page_mu = keys.mean(dim=1, keepdim=True)
    dev = (keys - page_mu).norm(dim=-1)  # [P, 64]
    far_idx = dev.argmax(dim=-1)  # [P]
    far_k = keys[torch.arange(P), far_idx]  # [P, D]
    c[:, 3, :] = far_k

    # 2 vectorized k-means refinement steps
    for _ in range(2):
        # dists: [P, 64, 4]
        d2 = (keys[:, :, None, :] - c[:, None, :, :]).pow(2).sum(dim=-1)
        assign = d2.argmin(dim=-1)  # [P, 64]
        onehot = F.one_hot(assign, 4).float()  # [P, 64, 4]
        counts = onehot.sum(dim=1).clamp(min=1.0)  # [P, 4]
        new_c = torch.einsum("ptk,ptd->pkd", onehot, keys) / counts[:, :, None]
        # Keep old proto if cluster empty
        empty = onehot.sum(dim=1) < 0.5
        c = torch.where(empty[:, :, None], c, new_c)

    # Quantize centered prototypes to 2-bit WHT
    c_q = quantize_wht2_sim(c - dc_mean[None, None, :]) + dc_mean[None, None, :]
    # Per-prototype max L2 radius
    d2 = (keys[:, :, None, :] - c_q[:, None, :, :]).pow(2).sum(dim=-1).sqrt()
    min_d = d2.min(dim=-1).values  # [P, 64]
    rads = min_d.max(dim=-1).values  # [P]
    return c_q, rads


class CalibExistingSketch(nn.Module):
    """ZERO-EXTRA-BYTES learned upgrade on EXISTING `.ikv` `PageSketch` (`sub_k0`, `sub_k1`, `k_rad`)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.dim_w = nn.Parameter(torch.ones(d))  # learned per-dimension NoPE importance
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.rad_w = nn.Parameter(torch.tensor(0.15))
        self.lse_beta = nn.Parameter(torch.tensor(2.0))  # smooth max between sub_k0 & sub_k1

    def forward(self, Q: torch.Tensor, sk0: torch.Tensor, sk1: torch.Tensor, k_rad: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(Q.shape[-1])
        Qw = Q * self.dim_w[None, :]
        s0 = torch.matmul(Qw, sk0.T) * (scale * self.temp)
        s1 = torch.matmul(Qw, sk1.T) * (scale * self.temp)
        b = self.lse_beta.abs().clamp(min=0.5, max=8.0)
        s_agg = torch.logaddexp(s0 * b, s1 * b) / b
        q_norm = Q.norm(dim=-1, keepdim=True) * scale
        return s_agg + self.rad_w * q_norm * k_rad[None, :]


class LearnedSalience4x16(nn.Module):
    """Learned 4-subblock salience-pooled WHT-2bit sketch (`138 B/page/head`, 3.7x smaller than Quest!)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.sal_w = nn.Linear(d, 1)              # learns which tokens inside each 16-tok block are needles!
        self.dim_w = nn.Parameter(torch.ones(d))  # full-128-dim learned NoPE metric
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.rad_w = nn.Parameter(torch.tensor(0.12))
        self.lse_beta = nn.Parameter(torch.tensor(2.5))

    def encode(self, keys: torch.Tensor, dc_mean: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        P = keys.shape[0]
        blocks = keys.reshape(P, 4, 16, 128)
        centered = blocks - dc_mean[None, None, None, :]
        w = F.softmax(self.sal_w(centered), dim=2)  # [P, 4, 16, 1]
        pooled = (w * centered).sum(dim=2)          # [P, 4, 128]
        subs = quantize_wht2_sim(pooled) + dc_mean[None, None, :]
        rads = (blocks - subs[:, :, None, :]).norm(dim=-1).max(dim=-1).values  # [P, 4]
        return subs, rads

    def forward(self, Q: torch.Tensor, keys: torch.Tensor, dc_mean: torch.Tensor) -> torch.Tensor:
        subs, rads = self.encode(keys, dc_mean)  # [P, 4, 128], [P, 4]
        scale = 1.0 / math.sqrt(128.0)
        Qw = Q * self.dim_w[None, :]
        # [B, P, 4]
        scores = torch.einsum("bd,pkd->bpk", Qw, subs) * (scale * self.temp)
        q_norm = Q.norm(dim=-1, keepdim=True) * scale  # [B, 1]
        scores = scores + self.rad_w * q_norm[:, :, None] * rads[None, :, :]
        b = self.lse_beta.abs().clamp(min=0.5, max=10.0)
        return torch.logsumexp(scores * b, dim=-1) / b


class LearnedKMeans4Scorer(nn.Module):
    """Learned scorer over 4-prototype k-means + outlier WHT-2bit centroids (`138 B/page/head`)."""

    def __init__(self, d: int = 128):
        super().__init__()
        self.dim_w = nn.Parameter(torch.ones(d))
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.rad_w = nn.Parameter(torch.tensor(0.12))
        self.lse_beta = nn.Parameter(torch.tensor(3.0))

    def forward(self, Q: torch.Tensor, protos: torch.Tensor, rads: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(128.0)
        Qw = Q * self.dim_w[None, :]
        scores = torch.einsum("bd,pkd->bpk", Qw, protos) * (scale * self.temp)  # [B, P, 4]
        b = self.lse_beta.abs().clamp(min=0.5, max=10.0)
        agg = torch.logsumexp(scores * b, dim=-1) / b
        q_norm = Q.norm(dim=-1, keepdim=True) * scale
        return agg + self.rad_w * q_norm * rads[None, :]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slabs-glob", default="/Users/tima/erisinky/memory_lab/ikv_store/slabs/v_neocortex_*.ikv")
    ap.add_argument("--n-train-slabs", type=int, default=4)
    ap.add_argument("--n-val-slabs", type=int, default=3)
    ap.add_argument("--max-pages-per-slab", type=int, default=320)
    ap.add_argument("--slots", default="0,3,5,7")
    ap.add_argument("--heads", default="0,4")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--out-dir", default="/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/nope_indexer")
    args = ap.parse_args()

    torch.set_num_threads(min(8, torch.get_num_threads()))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob(args.slabs_glob))
    train_paths = paths[: args.n_train_slabs]
    val_paths = paths[args.n_train_slabs : args.n_train_slabs + args.n_val_slabs]
    print(f"[NoPE Indexer v2 LONG-CTX] loading {len(train_paths)} train + {len(val_paths)} unseen big .ikv slabs...", flush=True)
    t0 = time.time()

    def _concat(ps: list[str]) -> dict[str, np.ndarray]:
        parts = [load_ikv_slab_keys(p, max_pages=args.max_pages_per_slab) for p in ps]
        return {
            "keys": np.concatenate([x["keys"] for x in parts], axis=0),
            "sub_k0": np.concatenate([x["sub_k0"] for x in parts], axis=0),
            "sub_k1": np.concatenate([x["sub_k1"] for x in parts], axis=0),
            "k_rad": np.concatenate([x["k_rad"] for x in parts], axis=0),
            "dc_mean": np.mean([x["dc_mean"] for x in parts], axis=0),
        }

    tr_data = _concat(train_paths)
    va_data = _concat(val_paths)
    P_tr, P_va = tr_data["keys"].shape[0], va_data["keys"].shape[0]
    print(
        f"  loaded train={P_tr} pages ({P_tr*64:,} toks) | "
        f"held-out val={P_va} pages ({P_va*64:,} toks = {P_va*64/1024:.1f}K ctx!) in {time.time()-t0:.1f}s",
        flush=True,
    )

    slots = [int(x) for x in args.slots.split(",") if x.strip()]
    heads = [int(x) for x in args.heads.split(",") if x.strip()]
    ks = (8, 16, 32, 64)
    agg: dict[str, list[dict[str, float]]] = {
        "PageSketch_70B": [],
        "Quest_512B": [],
        "CalibSketch_70B": [],
        "Sub4x16_raw_138B": [],
        "Salience4x16_138B": [],
        "KMeans4_138B": [],
    }
    saved_state: dict[str, Any] = {}

    for s in slots:
        for h in heads:
            rng_tr = torch.Generator().manual_seed(2000 + s * 19 + h)
            rng_va = torch.Generator().manual_seed(8000 + s * 19 + h)
            tr_k = torch.from_numpy(tr_data["keys"][:, s, h])
            tr_sk0 = torch.from_numpy(tr_data["sub_k0"][:, s, h])
            tr_sk1 = torch.from_numpy(tr_data["sub_k1"][:, s, h])
            tr_rad = torch.from_numpy(tr_data["k_rad"][:, s, h])
            tr_dc = torch.from_numpy(tr_data["dc_mean"][s, h])

            va_k = torch.from_numpy(va_data["keys"][:, s, h])
            va_sk0 = torch.from_numpy(va_data["sub_k0"][:, s, h])
            va_sk1 = torch.from_numpy(va_data["sub_k1"][:, s, h])
            va_rad = torch.from_numpy(va_data["k_rad"][:, s, h])
            va_dc = torch.from_numpy(va_data["dc_mean"][s, h])

            Q_tr, _ = make_realistic_queries(tr_k, 512, rng_tr)
            _, tr_mass = exact_page_targets(tr_k, Q_tr)

            Q_va, va_needles = make_realistic_queries(va_k, 384, rng_va)
            _, va_mass = exact_page_targets(va_k, Q_va)

            # 1 & 2: Heuristic Baselines
            m_sk = eval_scores(score_pagesketch(Q_va, va_sk0, va_sk1, va_rad), va_mass, va_needles, ks=ks)
            m_qu = eval_scores(score_quest(Q_va, va_k), va_mass, va_needles, ks=ks)
            agg["PageSketch_70B"].append(m_sk)
            agg["Quest_512B"].append(m_qu)

            # Raw 4x16 uniform subblock baseline
            va_subs_raw, va_rads_raw = build_4x16_subblocks(va_k, va_dc)
            sc_raw4 = (torch.einsum("bd,pkd->bpk", Q_va, va_subs_raw) / math.sqrt(128.0) + 0.12 * (Q_va.norm(dim=-1, keepdim=True) / math.sqrt(128.0))[:, :, None] * va_rads_raw[None, :, :]).max(dim=-1).values
            m_raw4 = eval_scores(sc_raw4, va_mass, va_needles, ks=ks)
            agg["Sub4x16_raw_138B"].append(m_raw4)

            # 3: CalibExistingSketch (0 extra bytes!)
            mod_cal = CalibExistingSketch(128)
            opt = torch.optim.AdamW(mod_cal.parameters(), lr=8e-3, weight_decay=1e-4)
            for _ in range(args.steps):
                bi = torch.randint(0, Q_tr.shape[0], (96,), generator=rng_tr)
                opt.zero_grad()
                lp = F.log_softmax(mod_cal(Q_tr[bi], tr_sk0, tr_sk1, tr_rad), dim=-1)
                tgt = tr_mass[bi]
                loss = (tgt * (torch.log(tgt.clamp(min=1e-9)) - lp)).sum(dim=-1).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                m_cal = eval_scores(mod_cal(Q_va, va_sk0, va_sk1, va_rad), va_mass, va_needles, ks=ks)
            agg["CalibSketch_70B"].append(m_cal)
            saved_state[f"CalibSketch_s{s}_h{h}"] = {k: v.cpu() for k, v in mod_cal.state_dict().items()}

            # 4: LearnedSalience4x16 (138 B/page/head)
            mod_sal = LearnedSalience4x16(128)
            opt = torch.optim.AdamW(mod_sal.parameters(), lr=8e-3, weight_decay=1e-4)
            for _ in range(args.steps):
                bi = torch.randint(0, Q_tr.shape[0], (64,), generator=rng_tr)
                opt.zero_grad()
                lp = F.log_softmax(mod_sal(Q_tr[bi], tr_k, tr_dc), dim=-1)
                tgt = tr_mass[bi]
                loss = (tgt * (torch.log(tgt.clamp(min=1e-9)) - lp)).sum(dim=-1).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                m_sal = eval_scores(mod_sal(Q_va, va_k, va_dc), va_mass, va_needles, ks=ks)
            agg["Salience4x16_138B"].append(m_sal)
            saved_state[f"Salience4x16_s{s}_h{h}"] = {k: v.cpu() for k, v in mod_sal.state_dict().items()}

            # 5: KMeans4 + Outlier Prototype (138 B/page/head)
            tr_km, tr_km_r = build_kmeans4_prototypes(tr_k, tr_dc)
            va_km, va_km_r = build_kmeans4_prototypes(va_k, va_dc)
            mod_km = LearnedKMeans4Scorer(128)
            opt = torch.optim.AdamW(mod_km.parameters(), lr=8e-3, weight_decay=1e-4)
            for _ in range(args.steps):
                bi = torch.randint(0, Q_tr.shape[0], (96,), generator=rng_tr)
                opt.zero_grad()
                lp = F.log_softmax(mod_km(Q_tr[bi], tr_km, tr_km_r), dim=-1)
                tgt = tr_mass[bi]
                loss = (tgt * (torch.log(tgt.clamp(min=1e-9)) - lp)).sum(dim=-1).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                m_km = eval_scores(mod_km(Q_va, va_km, va_km_r), va_mass, va_needles, ks=ks)
            agg["KMeans4_138B"].append(m_km)
            saved_state[f"KMeans4_s{s}_h{h}"] = {k: v.cpu() for k, v in mod_km.state_dict().items()}

            print(
                f"  [s={s} h={h} @ {P_va}p={P_va*64//1024}K] mass@32: Sketch={m_sk['mass@32']:.3f} Quest={m_qu['mass@32']:.3f} "
                f"Calib={m_cal['mass@32']:.3f} Sal4x16={m_sal['mass@32']:.3f} KM4={m_km['mass@32']:.3f} | "
                f"needle@32: Sketch={m_sk['needle@32']:.3f} Quest={m_qu['needle@32']:.3f} Calib={m_cal['needle@32']:.3f} "
                f"Sal4x16={m_sal['needle@32']:.3f} KM4={m_km['needle@32']:.3f}",
                flush=True,
            )

    summary = {}
    print(f"\n=== HELD-OUT UNSEEN {P_va*64//1024}K-TOKEN ({P_va} PAGES) .ikv LONG-CTX BENCHMARK ===", flush=True)
    for name, rows in agg.items():
        keys = rows[0].keys()
        avg = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in keys}
        summary[name] = avg
        print(
            f"  {name:18s} | KL={avg['kl']:.4f} | m@8={avg['mass@8']:.3f} m@16={avg['mass@16']:.3f} m@32={avg['mass@32']:.3f} m@64={avg['mass@64']:.3f} | "
            f"n@8={avg['needle@8']:.3f} n@16={avg['needle@16']:.3f} n@32={avg['needle@32']:.3f} n@64={avg['needle@64']:.3f}",
            flush=True,
        )

    torch.save(saved_state, out_dir / "nope_indexer_v2_longctx.pt")
    (out_dir / "nope_indexer_v2_report.json").write_text(
        json.dumps({"train_pages": P_tr, "val_pages": P_va, "val_tokens": P_va * 64, "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"[DONE] saved v2 weights & report -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
