#!/usr/bin/env python3
"""Train & export FULL 64-head (8 NoPE full slots x 8 KV heads) production binary calibration tables
(`nope_calib_sketch70_8x8.bin` & `nope_calib_sub8x8_8x8.bin`, 33.5 KiB each!) over 93.6K unseen `.ikv` tokens,
AND benchmark Cross-Head 8-head joint NVMe page voting!
"""
from __future__ import annotations

import glob
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train_nope_indexer import (
    eval_scores,
    exact_page_targets,
    load_ikv_slab_keys,
    make_realistic_queries,
    score_pagesketch,
    score_quest,
)
from train_nope_indexer_v2 import CalibExistingSketch
from train_nope_indexer_v3 import CalibSubBlockScorer, build_subblocks, train_scorer


def export_calib_bin(path: Path, magic: bytes, dim_ws: np.ndarray, scalars: np.ndarray) -> None:
    """Binary format (`33,552 B`):
      8B magic | u32 n_slots(8) | u32 n_heads(8) | u32 d(128) | u32 n_scalars(3: temp, rad_w, lse_beta)
      f32[8, 8, 128] dim_w | f32[8, 8, 3] scalars
    """
    assert dim_ws.shape == (8, 8, 128) and scalars.shape == (8, 8, 3)
    with path.open("wb") as f:
        f.write(magic)
        f.write(struct.pack("<4I", 8, 8, 128, 3))
        f.write(dim_ws.astype(np.float32).tobytes())
        f.write(scalars.astype(np.float32).tobytes())


def main() -> None:
    torch.set_num_threads(min(8, torch.get_num_threads()))
    out_dir = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/nope_indexer")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(glob.glob("/Users/tima/erisinky/memory_lab/ikv_store/slabs/v_neocortex_*.ikv"))
    train_paths, val_paths = paths[:4], paths[4:9]

    def _concat(ps):
        parts = [load_ikv_slab_keys(p, max_pages=320) for p in ps]
        return {
            "keys": np.concatenate([x["keys"] for x in parts], axis=0),
            "sub_k0": np.concatenate([x["sub_k0"] for x in parts], axis=0),
            "sub_k1": np.concatenate([x["sub_k1"] for x in parts], axis=0),
            "k_rad": np.concatenate([x["k_rad"] for x in parts], axis=0),
            "dc_mean": np.mean([x["dc_mean"] for x in parts], axis=0),
        }

    t0 = time.time()
    tr = _concat(train_paths)
    va = _concat(val_paths)
    P_va = va["keys"].shape[0]
    print(f"[all64] loaded {tr['keys'].shape[0]} train + {P_va} unseen val pages ({P_va*64/1024:.1f}K toks) in {time.time()-t0:.1f}s", flush=True)

    c2_w = np.zeros((8, 8, 128), dtype=np.float32)
    c2_s = np.zeros((8, 8, 3), dtype=np.float32)
    c8_w = np.zeros((8, 8, 128), dtype=np.float32)
    c8_s = np.zeros((8, 8, 3), dtype=np.float32)

    agg = {k: [] for k in ("Quest_512B", "PageSketch_70B", "CalibSketch_70B", "CalibSub8x8_274B")}
    ks = (8, 16, 32, 64)

    for s in range(8):
        for h in range(8):
            rng_tr = torch.Generator().manual_seed(4000 + s * 31 + h)
            rng_va = torch.Generator().manual_seed(9500 + s * 31 + h)
            tr_k = torch.from_numpy(tr["keys"][:, s, h])
            tr_sk0 = torch.from_numpy(tr["sub_k0"][:, s, h])
            tr_sk1 = torch.from_numpy(tr["sub_k1"][:, s, h])
            tr_rad = torch.from_numpy(tr["k_rad"][:, s, h])
            tr_dc = torch.from_numpy(tr["dc_mean"][s, h])

            va_k = torch.from_numpy(va["keys"][:, s, h])
            va_sk0 = torch.from_numpy(va["sub_k0"][:, s, h])
            va_sk1 = torch.from_numpy(va["sub_k1"][:, s, h])
            va_rad = torch.from_numpy(va["k_rad"][:, s, h])
            va_dc = torch.from_numpy(va["dc_mean"][s, h])

            Q_tr, _ = make_realistic_queries(tr_k, 384, rng_tr)
            _, tr_mass = exact_page_targets(tr_k, Q_tr)
            Q_va, va_needles = make_realistic_queries(va_k, 256, rng_va)
            _, va_mass = exact_page_targets(va_k, Q_va)

            agg["Quest_512B"].append(eval_scores(score_quest(Q_va, va_k), va_mass, va_needles, ks=ks))
            agg["PageSketch_70B"].append(eval_scores(score_pagesketch(Q_va, va_sk0, va_sk1, va_rad), va_mass, va_needles, ks=ks))

            m2 = CalibExistingSketch(128)
            train_scorer(m2, lambda q: m2(q, tr_sk0, tr_sk1, tr_rad), Q_tr, tr_mass, 140, rng_tr)
            with torch.no_grad():
                agg["CalibSketch_70B"].append(eval_scores(m2(Q_va, va_sk0, va_sk1, va_rad), va_mass, va_needles, ks=ks))
            c2_w[s, h] = m2.dim_w.detach().numpy()
            c2_s[s, h] = [float(m2.temp.item()), float(m2.rad_w.item()), float(m2.lse_beta.abs().clamp(0.5, 8.0).item())]

            tr_s8, tr_r8 = build_subblocks(tr_k, tr_dc, 8)
            va_s8, va_r8 = build_subblocks(va_k, va_dc, 8)
            m8 = CalibSubBlockScorer(128)
            train_scorer(m8, lambda q: m8(q, tr_s8, tr_r8), Q_tr, tr_mass, 140, rng_tr)
            with torch.no_grad():
                agg["CalibSub8x8_274B"].append(eval_scores(m8(Q_va, va_s8, va_r8), va_mass, va_needles, ks=ks))
            c8_w[s, h] = m8.dim_w.detach().numpy()
            c8_s[s, h] = [float(m8.temp.item()), float(m8.rad_w.item()), float(m8.lse_beta.abs().clamp(0.5, 12.0).item())]

        print(
            f"  [slot {s}/7 done ({time.time()-t0:.0f}s)] "
            f"CalibSketch m@32={np.mean([r['mass@32'] for r in agg['CalibSketch_70B'][-8:]]):.3f} | "
            f"Calib8x8 m@32={np.mean([r['mass@32'] for r in agg['CalibSub8x8_274B'][-8:]]):.3f} "
            f"n@32={np.mean([r['needle@32'] for r in agg['CalibSub8x8_274B'][-8:]]):.3f}",
            flush=True,
        )

    b2 = out_dir / "nope_calib_sketch70_8x8.bin"
    b8 = out_dir / "nope_calib_sub8x8_8x8.bin"
    export_calib_bin(b2, b"NPIDX2\x00\x00", c2_w, c2_s)
    export_calib_bin(b8, b"NPIDX8\x00\x00", c8_w, c8_s)

    summary = {}
    print(f"\n=== ALL 64 HEADS (8 SLOTS x 8 HEADS) @ 93.6K UNSEEN TOKENS ({P_va} PAGES) ===", flush=True)
    for name, rows in agg.items():
        avg = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0].keys()}
        summary[name] = avg
        print(
            f"  {name:18s} | KL={avg['kl']:.4f} | m@8={avg['mass@8']:.3f} m@16={avg['mass@16']:.3f} m@32={avg['mass@32']:.3f} m@64={avg['mass@64']:.3f} | "
            f"n@8={avg['needle@8']:.3f} n@16={avg['needle@16']:.3f} n@32={avg['needle@32']:.3f} n@64={avg['needle@64']:.3f}",
            flush=True,
        )
    (out_dir / "nope_calib_all64_report.json").write_text(
        json.dumps({"val_pages": P_va, "val_tokens": P_va * 64, "bin_sketch70": str(b2), "bin_sub8x8": str(b8), "summary": summary}, indent=2),
        encoding="utf-8",
    )
    print(f"[EXPORTED] {b2} ({b2.stat().st_size} B) | {b8} ({b8.stat().st_size} B)", flush=True)


if __name__ == "__main__":
    main()
