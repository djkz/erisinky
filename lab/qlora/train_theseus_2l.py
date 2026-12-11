#!/usr/bin/env python3
"""Network-of-Theseus Progressive Distillation (4L -> 3L -> 2L) + blk.17 CKA Alignment
+ Parallel/Frozen L17 Disagreement Escalation Gate & L5 Regime Router on local RTX 4080 (16 GB).

Audited against Astra FIX_FIRST checklist (`docs/ASTRA_REVIEW.md`):
  - Enforces CLI rank in 1..16; logs SHA-256 of train/val JSONLs and imported `inkling_qlora_model.py`.
  - Uses `s0 = lora_start` (no immutable `lora_start - 1` row) and rejects `s0 >= T - 1`.
  - Single-pass chunked logit projection (computes T=1.0 stats + T=kl_temp grad in ONE pass per chunk).
  - Separately tracks full-slice KL and response-only KL/flip% (zero silent "all tokens" fallback).
  - Unconditional paired `2L` AND `3L` evaluation on identical val rows at step 0 and stage end.
  - Exposes BOTH `pre_l17` (exact Metal DSpark Tap 2 before ip=17) and `post_l17` (`bank1` after ip=17).
  - Evaluates `blk16` escalation on the NEXT 16-token block (`b -> b+1`, no same-block leakage)
    and computes exact average-rank AUROC for ties.
  - Atomic paired export of `.ilora` + `_gates.safetensors` with full metadata; supports
    `--freeze-adapter-train-gates` for clean post-selection gate calibration and `--preflight-longest`
    for single-row worst-case VRAM + AdamW preflight before launching training.
"""
import argparse
import collections
import hashlib
import inspect
import json
import math
import os
import random
import struct
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, "/data/qlora")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

import inkling_qlora_model
from inkling_qlora_model import InklingVarloopQLoRA, rms_norm

REGIME_NAMES = ["math", "code_swe", "retrieval", "general"]


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def other_gpu_vram_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        total_used = int(out.splitlines()[0].strip())
        ours = int(torch.cuda.memory_reserved() / (1024 * 1024)) + 350
        return max(0, total_used - ours)
    except Exception:
        return 0


def maybe_pause_for_desktop(pause_mib: int):
    if pause_mib <= 0:
        return
    other = other_gpu_vram_mib()
    if other >= pause_mib:
        print(f"[watchdog] other GPU VRAM={other} MiB >= {pause_mib} MiB; pausing...", flush=True)
        torch.cuda.empty_cache()
        while other_gpu_vram_mib() >= pause_mib:
            time.sleep(15)
        print("[watchdog] GPU clear; resuming training.", flush=True)


class TheseusVarloopModel(InklingVarloopQLoRA):
    """Subclass adding `forward_with_taps` exposing Prelude (L5), pre-L17 (Metal Tap 2),
    post-L17 (`bank1`), and final normed hidden."""

    def forward_with_taps(
        self,
        input_ids: torch.Tensor,
        use_checkpoint: bool = True,
        lora_start: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (h_out, h_prelude_L5, h_l17_pre, h_l17_post), each [T, E] fp32."""
        ids_cpu = input_ids.detach().cpu().long()
        emb = self.tok_embd_cpu.index_select(0, ids_cpu).to(self.device, non_blocking=True).float()
        cur = rms_norm(emb, self.tok_norm, self.eps)

        blocks: List[torch.Tensor] = []

        def run_step(ip, cur_t, blocks_t, m0, m1):
            if use_checkpoint and self.training:
                n_b = len(blocks_t)
                has_m = m0 is not None

                def fn(*args):
                    c_in = args[0]
                    b_in = args[1 : 1 + n_b]
                    mm0 = args[1 + n_b] if has_m else None
                    mm1 = args[2 + n_b] if has_m else None
                    return self._run_layer(ip, c_in, b_in, mm0, mm1, lora_start)

                c_args = (cur_t, *blocks_t) + ((m0, m1) if has_m else ())
                return checkpoint(fn, *c_args, use_reentrant=False)
            return self._run_layer(ip, cur_t, tuple(blocks_t), m0, m1, lora_start)

        # Prelude: 0..6
        for ip in range(0, self.LOOP_START):
            nxt = run_step(ip, cur, blocks, None, None)
            if ip % self.BLOCK == 0:
                blocks.append(cur)
            cur = nxt

        prelude = cur
        prelude_blocks = list(blocks)
        bank0 = bank1 = None
        h_l17_pre = None

        # Looped Core: 6..18 x n_pass
        for p_idx in range(self.n_pass):
            if p_idx > 0:
                cur = prelude
                blocks = list(prelude_blocks)
            m0 = bank0 if p_idx > 0 else None
            m1 = bank1 if p_idx > 0 else None
            for ip in range(self.LOOP_START, self.LOOP_END):
                if p_idx == self.n_pass - 1 and ip == self.LOOP_END - 1:
                    # Exact Metal DSpark Tap 2: `cur` before executing ip=17 on terminal pass
                    h_l17_pre = cur
                nxt = run_step(ip, cur, blocks, m0, m1)
                if ip % self.BLOCK == 0:
                    blocks.append(cur)
                cur = nxt
            bank0 = blocks[len(prelude_blocks) + 1]
            bank1 = cur

        h_l17_post = bank1  # [T, E] post-L17 representation entering Coda

        # Coda: 18..24
        for ip in range(self.LOOP_END, self.N_PHYS):
            nxt = run_step(ip, cur, blocks, None, None)
            if ip % self.BLOCK == 0:
                blocks.append(cur)
            cur = nxt

        h_out = self._attn_res_mix(blocks + [cur], self.output_res_query)[0]
        h_out = rms_norm(h_out, self.output_norm, self.eps)
        return h_out, prelude, h_l17_pre, h_l17_post

    def clone_lora_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}

    def load_lora_state(self, state: Dict[str, torch.Tensor]):
        with torch.no_grad():
            for k, v in self.named_parameters():
                if k in state:
                    v.copy_(state[k].to(v.device, dtype=v.dtype))

    def freeze_prelude(self):
        """Freeze Prelude (L00..L05) LoRA params at exact zero so Prelude stays bitwise synchronized
        with the 4L teacher (eliminates Top-8 MoE routing trajectory de-sync and Prelude KV drift)."""
        with torch.no_grad():
            for i in range(self.LOOP_START):
                for p in self.layers[i].parameters():
                    p.requires_grad_(False)
                for attr in ("wq", "wk", "wv", "wo", "wgate", "wrel", "wsink"):
                    mod = getattr(self.layers[i], attr)
                    if mod.lora_b is not None:
                        mod.lora_b.zero_()

    def load_ilora(self, path: str):
        """Load weights from an ILOR0001 `.ilora` file into matching LoRA parameters."""
        with open(path, "rb") as f:
            raw = f.read()
        assert raw[:8] == b"ILOR0001", f"Invalid .ilora magic in {path}"
        hlen = struct.unpack("<I", raw[8:12])[0]
        hdr = json.loads(raw[12 : 12 + hlen].decode("utf-8"))
        payload = raw[12 + hlen :]
        attn_rev = {
            "wq": "wq", "wk": "wk", "wv": "wv", "wo": "wo",
            "gate_attn": "wgate", "wr": "wrel", "attn_sink_proj": "wsink",
        }
        ctrl_rev = {"ctrl_q": "q", "ctrl_k": "k", "ctrl_v": "v", "ctrl_mlp": "ffn"}
        loaded = 0
        with torch.no_grad():
            for ti in hdr["tensors"]:
                parts = ti["name"].split(".")
                li = int(parts[1])
                ab = parts[-1]  # lora_a or lora_b
                lm = self.layers[li]
                if parts[2] in attn_rev:
                    mod = getattr(lm, attn_rev[parts[2]])
                elif parts[2] in ctrl_rev:
                    mod = getattr(lm, f"ctrl_{ctrl_rev[parts[2]]}_{parts[3]}")
                else:
                    continue
                arr = np.frombuffer(payload[ti["offset"] : ti["offset"] + ti["nbytes"]], dtype=np.float16).reshape(ti["shape"])
                t = torch.from_numpy(arr.copy())
                dst = getattr(mod, ab)
                assert dst is not None and list(dst.shape) == list(t.shape), f"Shape mismatch for {ti['name']}"
                dst.copy_(t.to(dst.device, dtype=dst.dtype))
                loaded += 1
        print(f"[theseus] loaded {loaded} LoRA tensors from {path}", flush=True)

    def export_ilora(self, out_path: str, name: str = "theseus_2l") -> str:
        """Export non-zero Attention (+ Controller) LoRAs to native Metal `ILOR0001` `.ilora`.
        Skips frozen/zero-lora_b layers (e.g. frozen Prelude L00..L05) so Metal runs zero Prelude LoRA kernels."""
        tensors = []
        attn_map = [
            ("wq", "wq"),
            ("wk", "wk"),
            ("wv", "wv"),
            ("wo", "wo"),
            ("wgate", "gate_attn"),
            ("wrel", "wr"),
            ("wsink", "attn_sink_proj"),
        ]
        ctrl_map = [("q", "ctrl_q"), ("k", "ctrl_k"), ("v", "ctrl_v"), ("ffn", "ctrl_mlp")]
        for i, lm in enumerate(self.layers):
            for attr, ilora_name in attn_map:
                mod = getattr(lm, attr)
                if mod.rank > 0 and float(mod.lora_b.abs().max().item()) > 0.0:
                    a = mod.lora_a.detach().cpu().to(torch.float16).numpy()
                    b = mod.lora_b.detach().cpu().to(torch.float16).numpy()
                    tensors.append((f"layers.{i}.{ilora_name}.lora_a", a))
                    tensors.append((f"layers.{i}.{ilora_name}.lora_b", b))
            if self.LOOP_START <= i < self.LOOP_END and self.train_ctrl_lora:
                for cname, ilora_c in ctrl_map:
                    for sub in ("down", "gain", "forget"):
                        mod = getattr(lm, f"ctrl_{cname}_{sub}")
                        if mod.rank > 0 and float(mod.lora_b.abs().max().item()) > 0.0:
                            a = mod.lora_a.detach().cpu().to(torch.float16).numpy()
                            b = mod.lora_b.detach().cpu().to(torch.float16).numpy()
                            tensors.append((f"layers.{i}.{ilora_c}.{sub}.lora_a", a))
                            tensors.append((f"layers.{i}.{ilora_c}.{sub}.lora_b", b))

        meta_tensors = []
        chunks = []
        offset = 0
        for tname, arr in tensors:
            arr = np.ascontiguousarray(arr)
            pad = (-offset) & 15
            if pad:
                chunks.append(b"\x00" * pad)
                offset += pad
            raw = arr.tobytes()
            meta_tensors.append({
                "name": tname,
                "dtype": "f16",
                "shape": list(arr.shape),
                "offset": offset,
                "nbytes": len(raw),
            })
            chunks.append(raw)
            offset += len(raw)

        hdr = {
            "name": name,
            "linear_scale": float(self.lora_alpha / self.lora_rank) if self.lora_rank > 0 else 0.0,
            "moe_scale": 0.0,
            "tensors": meta_tensors,
        }
        hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        tmp = out_path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(b"ILOR0001")
            f.write(struct.pack("<I", len(hdr_bytes)))
            f.write(hdr_bytes)
            for c in chunks:
                f.write(c)
        os.replace(tmp, out_path)
        return out_path


class L17EscalateGate(nn.Module):
    """Lightweight MLP on detached terminal-pass L17 hidden state predicting KL(4L||2L) & P(hard_disagree)."""

    def __init__(self, dim: int = 2304, hidden: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, 2)  # [pred_log1p_kl, disagree_logit]

    def forward(self, h_l17: torch.Tensor) -> torch.Tensor:
        x = rms_norm(h_l17.float(), None, 1e-6)
        return self.fc2(F.silu(self.fc1(x)))


class L5RegimeRouter(nn.Module):
    """Lightweight linear probe on mean-pooled Prelude L5 prompt representation."""

    def __init__(self, dim: int = 2304, num_regimes: int = 4):
        super().__init__()
        self.proj = nn.Linear(dim, num_regimes)

    def forward(self, h_prelude_prompt: torch.Tensor) -> torch.Tensor:
        pooled = rms_norm(h_prelude_prompt.float(), None, 1e-6).mean(dim=0, keepdim=True)
        return self.proj(pooled)


def linear_cka_loss(h_s: torch.Tensor, h_t: torch.Tensor) -> Tuple[torch.Tensor, float]:
    """Differentiable Centered Linear CKA (Network of Theseus, arXiv:2512.04198v2)."""
    xs = h_s.float()
    xt = h_t.detach().float()
    xs = xs - xs.mean(dim=0, keepdim=True)
    xt = xt - xt.mean(dim=0, keepdim=True)
    if xs.shape[0] <= xs.shape[1]:
        ks = xs @ xs.t()
        kt = xt @ xt.t()
        hsic = (ks * kt).sum()
        denom = torch.sqrt((ks * ks).sum().clamp_min(1e-12) * (kt * kt).sum().clamp_min(1e-12))
    else:
        cross = xs.t() @ xt
        gs = xs.t() @ xs
        gt = xt.t() @ xt
        hsic = (cross * cross).sum()
        denom = torch.sqrt((gs * gs).sum().clamp_min(1e-12) * (gt * gt).sum().clamp_min(1e-12))
    cka = (hsic / denom).clamp(0.0, 1.0)
    return 1.0 - cka, float(cka.item())


def cosine_align_loss(h_s: torch.Tensor, h_t: torch.Tensor) -> Tuple[torch.Tensor, float]:
    cos = F.cosine_similarity(h_s.float(), h_t.detach().float(), dim=-1).mean()
    return 1.0 - cos, float(cos.item())


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact rank-based AUROC with average ranks for ties (no sklearn dependency)."""
    pos = labels > 0.5
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_s = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = ranks[pos].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def load_theseus_dataset(path: str, max_len: int) -> List[Dict]:
    rows = []
    skipped = 0
    with open(path) as f:
        for li, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            ids = r["input_ids"][:max_len]
            lbs = r.get("labels", ids)[:max_len]
            if len(ids) < 32 or len(lbs) != len(ids):
                skipped += 1
                continue
            lstart = int(r.get("lora_start", 0))
            if lstart >= len(ids) - 1:
                skipped += 1
                continue
            prompt_len = min(max(1, int(r.get("prompt_len", 16))), len(ids) - 1)
            rows.append({
                "row_id": r.get("row_id", f"row:{li}"),
                "ids": torch.tensor(ids, dtype=torch.long),
                "labels": torch.tensor(lbs, dtype=torch.long),
                "lora_start": lstart,
                "prompt_len": prompt_len,
                "regime": r.get("regime", "general"),
                "regime_id": int(r.get("regime_id", 3)),
            })
    if skipped:
        print(f"[dataset] {path}: skipped {skipped} invalid rows (short or lora_start >= T-1)", flush=True)
    return rows


def chunked_kl_single_pass(
    model: TheseusVarloopModel,
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    labels: torch.Tensor,
    lora_start: int,
    kl_temp: float,
    dis_alpha: float,
    resp_weight: float,
    prompt_weight: float,
    scale_factor: float,
    chunk_size: int = 64,
    do_backward: bool = True,
):
    """Single-pass chunked KL(p_4L || p_2L) over 200,058 vocab.
    Computes exact T=1.0 stats (kl_1, top1 flip, student margin) AND T=kl_temp backward in ONE
    logits projection per chunk (2x fewer 200K-vocab matmuls).
    Active slice starts at `s0 = lora_start` (row `i` predicts token `i+1`, first LoRA-affected row is `lora_start`).
    """
    hs_full = h_student[:-1]
    ht_full = h_teacher[:-1].detach()
    y_full = labels[1:].to(hs_full.device)
    s0 = int(lora_start)
    assert 0 <= s0 < hs_full.shape[0], f"Invalid lora_start={s0} for len={hs_full.shape[0]+1}"

    hs = hs_full[s0:]
    ht = ht_full[s0:]
    y_shift = y_full[s0:]
    M = hs.shape[0]
    is_resp = y_shift != -100

    # Role weights normalized strictly over [s0:] so mean role_w == 1.0
    role_w = torch.where(
        is_resp,
        torch.full((M,), resp_weight, device=hs.device),
        torch.full((M,), prompt_weight, device=hs.device),
    )
    role_w = role_w / role_w.mean().clamp_min(1e-6)
    dis_norm = 1.0 + 0.25 * dis_alpha  # fixed smooth scale -> single pass, zero sequence-wide Pass 1!

    grad_hs_full = torch.zeros_like(hs_full) if do_backward else None
    kl_t_list = []
    kl_1_list = []
    flip_list = []
    neg_margin_list = []

    for s in range(0, M, chunk_size):
        e = min(M, s + chunk_size)
        with torch.no_grad():
            t_lg = model.logits_from_hidden(ht[s:e])
            t_p1 = F.softmax(t_lg, dim=-1)
            t_lp1 = F.log_softmax(t_lg, dim=-1)
            t_top1 = t_lg.argmax(dim=-1)
            if abs(kl_temp - 1.0) < 1e-6:
                t_pt, t_lpt = t_p1, t_lp1
            else:
                t_pt = F.softmax(t_lg / kl_temp, dim=-1)
                t_lpt = F.log_softmax(t_lg / kl_temp, dim=-1)

        h_chunk = hs[s:e].detach().requires_grad_(True) if do_backward else hs[s:e].detach()

        with torch.set_grad_enabled(do_backward):
            s_lg = model.logits_from_hidden(h_chunk)
            with torch.no_grad():
                s_lp1 = F.log_softmax(s_lg.detach(), dim=-1)
                kl_1_c = (t_p1 * (t_lp1 - s_lp1)).sum(dim=-1).clamp_min(0.0)
                flips_c = (t_top1 != s_lg.detach().argmax(dim=-1)).float()
                top2_s = torch.topk(s_lg.detach(), 2, dim=-1).values
                neg_m_c = -(top2_s[:, 0] - top2_s[:, 1])

            if abs(kl_temp - 1.0) < 1e-6:
                s_lpt = F.log_softmax(s_lg, dim=-1)
            else:
                s_lpt = F.log_softmax(s_lg / kl_temp, dim=-1)

            kl_t_c = (t_pt * (t_lpt - s_lpt)).sum(dim=-1) * (kl_temp * kl_temp)

            if do_backward:
                if dis_alpha > 0.0:
                    w_c = role_w[s:e] * (1.0 + dis_alpha * kl_1_c.clamp(0.0, 2.0)) / dis_norm
                else:
                    w_c = role_w[s:e]
                loss_c = (kl_t_c * w_c).sum() / M
                (loss_c * scale_factor).backward()
                grad_hs_full[s0 + s : s0 + e] = h_chunk.grad

            kl_t_list.append(kl_t_c.detach())
            kl_1_list.append(kl_1_c)
            flip_list.append(flips_c)
            neg_margin_list.append(neg_m_c)

    kl_t_tok = torch.cat(kl_t_list, dim=0)
    kl_1_tok = torch.cat(kl_1_list, dim=0)
    flip_tok = torch.cat(flip_list, dim=0)
    neg_margin_tok = torch.cat(neg_margin_list, dim=0)
    return grad_hs_full, kl_t_tok, kl_1_tok, flip_tok, neg_margin_tok, is_resp, s0


@torch.no_grad()
def evaluate_all(
    model: TheseusVarloopModel,
    gate: L17EscalateGate,
    router: L5RegimeRouter,
    val_rows: list,
    teacher_passes: int,
    student_passes: int,
    kl_temp: float,
    kl_thr: float,
    gate_tap: str,
    chunk_size: int = 64,
) -> Dict:
    model.eval()
    gate.eval()
    router.eval()

    reg_stats = collections.defaultdict(lambda: {
        "n": 0, "n_with_resp": 0, "resp_toks": 0,
        "kl_t_all": 0.0, "kl_t_resp": 0.0, "kl_1_resp": 0.0,
        "flip_resp": 0.0, "cos": 0.0, "cka": 0.0,
        "gate_scores": [], "margin_scores": [], "disagree_y": [],
        "next_blk_gate": [], "next_blk_y": [],
    })
    router_ok = 0
    missing_resp_rows = 0
    eval_row_ids = []

    for r in val_rows:
        ids = r["ids"]
        lbs = r["labels"]
        lstart = r["lora_start"]
        plen = r["prompt_len"]
        reg = r["regime"]
        eval_row_ids.append(r["row_id"])

        model.n_pass = teacher_passes
        h_t, _, h_l17_pre_t, h_l17_post_t = model.forward_with_taps(ids, use_checkpoint=False, lora_start=len(ids))

        model.n_pass = student_passes
        h_s, h_pre_s, h_l17_pre_s, h_l17_post_s = model.forward_with_taps(ids, use_checkpoint=False, lora_start=lstart)

        _, kl_t_tok, kl_1_tok, flips_tok, neg_m_tok, is_resp, s0 = chunked_kl_single_pass(
            model, h_s, h_t, lbs, lora_start=lstart, kl_temp=kl_temp, dis_alpha=0.0,
            resp_weight=1.0, prompt_weight=1.0, scale_factor=1.0, chunk_size=chunk_size, do_backward=False,
        )
        _, cos_v = cosine_align_loss(h_l17_post_s[s0:-1], h_l17_post_t[s0:-1])
        _, cka_v = linear_cka_loss(h_l17_post_s[s0:-1], h_l17_post_t[s0:-1])

        st = reg_stats[reg]
        st["n"] += 1
        st["kl_t_all"] += float(kl_t_tok.mean().item())
        st["cos"] += cos_v
        st["cka"] += cka_v

        r_lg = router(h_pre_s[:plen])
        if int(r_lg.argmax(dim=-1).item()) == r["regime_id"]:
            router_ok += 1

        # Strictly require non-empty response mask — NO silent "all tokens" fallback!
        if not is_resp.any():
            missing_resp_rows += 1
            continue

        h_gate_in = h_l17_pre_s[s0:-1] if gate_tap == "pre_l17" else h_l17_post_s[s0:-1]
        g_prob = torch.sigmoid(gate(h_gate_in)[:, 1])
        disagree_y = ((kl_1_tok > kl_thr) | (flips_tok > 0.5)).float()

        st["n_with_resp"] += 1
        st["resp_toks"] += int(is_resp.sum().item())
        st["kl_t_resp"] += float(kl_t_tok[is_resp].mean().item())
        st["kl_1_resp"] += float(kl_1_tok[is_resp].mean().item())
        st["flip_resp"] += float(flips_tok[is_resp].mean().item())
        st["gate_scores"].append(g_prob[is_resp].cpu().numpy())
        st["margin_scores"].append(neg_m_tok[is_resp].cpu().numpy())
        st["disagree_y"].append(disagree_y[is_resp].cpu().numpy())

        # Deployment-matched NEXT-block (b -> b+1) 16-token span escalation check (zero same-block leakage)
        gp_m = g_prob[is_resp]
        dy_m = disagree_y[is_resp]
        n_blks = gp_m.numel() // 16
        for b in range(n_blks - 1):
            cur_score = float(gp_m[b * 16 : (b + 1) * 16].max().item())
            nxt_dis = float(dy_m[(b + 1) * 16 : (b + 2) * 16].sum().item())
            st["next_blk_gate"].append(cur_score)
            st["next_blk_y"].append(1.0 if nxt_dis >= 2.0 else 0.0)

    summary = {
        "eval_passes": student_passes,
        "n_val": len(val_rows),
        "missing_resp_rows": missing_resp_rows,
        "row_ids": eval_row_ids,
        "per_regime": {},
        "router_acc": round(router_ok / max(1, len(val_rows)), 4),
    }
    all_g, all_m, all_y, all_bg, all_by = [], [], [], [], []
    tot_n = tot_nr = tot_rtoks = 0
    tot_kl_all = tot_kl_resp = tot_kl1_resp = tot_flip = tot_cos = tot_cka = 0.0

    for reg in REGIME_NAMES:
        st = reg_stats[reg]
        if st["n"] == 0:
            continue
        tot_n += st["n"]
        tot_nr += st["n_with_resp"]
        tot_rtoks += st["resp_toks"]
        tot_kl_all += st["kl_t_all"]
        tot_kl_resp += st["kl_t_resp"]
        tot_kl1_resp += st["kl_1_resp"]
        tot_flip += st["flip_resp"]
        tot_cos += st["cos"]
        tot_cka += st["cka"]
        if st["n_with_resp"] > 0:
            gs = np.concatenate(st["gate_scores"])
            ms = np.concatenate(st["margin_scores"])
            ys = np.concatenate(st["disagree_y"])
            all_g.append(gs); all_m.append(ms); all_y.append(ys)
            all_bg.extend(st["next_blk_gate"]); all_by.extend(st["next_blk_y"])
            g_auc = compute_auroc(gs, ys)
            m_auc = compute_auroc(ms, ys)
        else:
            g_auc = m_auc = 0.5
        nr = max(1, st["n_with_resp"])
        summary["per_regime"][reg] = {
            "n": st["n"],
            "n_resp_rows": st["n_with_resp"],
            "resp_toks": st["resp_toks"],
            "kl_t_all": round(st["kl_t_all"] / st["n"], 4),
            "kl_t_resp": round(st["kl_t_resp"] / nr, 4),
            "kl_1_resp": round(st["kl_1_resp"] / nr, 4),
            "flip_resp_pct": round(100.0 * st["flip_resp"] / nr, 2),
            "l17_cos": round(st["cos"] / st["n"], 4),
            "l17_cka": round(st["cka"] / st["n"], 4),
            "gate_auroc": round(g_auc, 4),
            "margin_auroc": round(m_auc, 4),
        }

    gs_all = np.concatenate(all_g) if all_g else np.zeros(1)
    ms_all = np.concatenate(all_m) if all_m else np.zeros(1)
    ys_all = np.concatenate(all_y) if all_y else np.zeros(1)
    bg_arr = np.array(all_bg, dtype=np.float64)
    by_arr = np.array(all_by, dtype=np.float64)
    blk_auroc = compute_auroc(bg_arr, by_arr) if len(bg_arr) > 0 else 0.5
    blk_rec30 = 0.0
    if len(bg_arr) > 0 and by_arr.sum() > 0:
        thr30 = np.quantile(bg_arr, 0.70)
        blk_rec30 = float(by_arr[bg_arr >= thr30].sum() / by_arr.sum())

    nr_tot = max(1, tot_nr)
    summary.update({
        "resp_toks": tot_rtoks,
        "val_kl_all": round(tot_kl_all / max(1, tot_n), 4),
        "val_kl_resp": round(tot_kl_resp / nr_tot, 4),
        "val_kl_1_resp": round(tot_kl1_resp / nr_tot, 4),
        "flip_resp_pct": round(100.0 * tot_flip / nr_tot, 2),
        "l17_cos": round(tot_cos / max(1, tot_n), 4),
        "l17_cka": round(tot_cka / max(1, tot_n), 4),
        "gate_auroc": round(compute_auroc(gs_all, ys_all), 4),
        "margin_auroc": round(compute_auroc(ms_all, ys_all), 4),
        "next_blk16_auroc": round(blk_auroc, 4),
        "next_blk16_rec_at_30pct": round(blk_rec30, 4),
    })

    model.train()
    gate.train()
    router.train()
    return summary


def print_eval_summary(tag: str, ev: Dict):
    print(
        f"[{tag} {ev['eval_passes']}L n={ev['n_val']} rtoks={ev['resp_toks']}] "
        f"kl_resp={ev['val_kl_resp']:.4f} kl_all={ev['val_kl_all']:.4f} kl1={ev['val_kl_1_resp']:.4f} "
        f"flip={ev['flip_resp_pct']:.2f}% cos={ev['l17_cos']:.4f} cka={ev['l17_cka']:.4f} "
        f"g_auc={ev['gate_auroc']:.4f} (m_auc={ev['margin_auroc']:.4f}) "
        f"nxt16_auc={ev['next_blk16_auroc']:.4f} rec@30={ev['next_blk16_rec_at_30pct']:.3f} r_acc={ev['router_acc']:.3f}",
        flush=True,
    )
    for rg, rs in ev["per_regime"].items():
        print(
            f"   reg={rg:<9} n={rs['n']:2d} rtoks={rs['resp_toks']:5d} "
            f"kl_resp={rs['kl_t_resp']:.4f} kl_all={rs['kl_t_all']:.4f} flip={rs['flip_resp_pct']:5.2f}% "
            f"cos={rs['l17_cos']:.4f} cka={rs['l17_cka']:.4f} g_auc={rs['gate_auroc']:.4f} (m={rs['margin_auroc']:.4f})",
            flush=True,
        )


def save_gates(gate: L17EscalateGate, router: L5RegimeRouter, out_path: str, meta: Dict[str, str]):
    tensors = {
        "l17_gate.fc1.weight": gate.fc1.weight.detach().cpu().to(torch.float16).contiguous(),
        "l17_gate.fc1.bias": gate.fc1.bias.detach().cpu().to(torch.float16).contiguous(),
        "l17_gate.fc2.weight": gate.fc2.weight.detach().cpu().to(torch.float16).contiguous(),
        "l17_gate.fc2.bias": gate.fc2.bias.detach().cpu().to(torch.float16).contiguous(),
        "l5_router.proj.weight": router.proj.weight.detach().cpu().to(torch.float16).contiguous(),
        "l5_router.proj.bias": router.proj.bias.detach().cpu().to(torch.float16).contiguous(),
    }
    tmp = out_path + ".tmp"
    save_file(tensors, tmp, metadata={k: str(v) for k, v in meta.items()})
    os.replace(tmp, out_path)


def make_fast_val_subset(val_rows: list, per_regime: int) -> list:
    if per_regime <= 0:
        return val_rows
    by_reg = collections.defaultdict(list)
    for r in val_rows:
        by_reg[r["regime"]].append(r)
    out = []
    for reg in REGIME_NAMES:
        out.extend(by_reg[reg][:per_regime])
    return out if out else val_rows


def run_preflight_longest(model: TheseusVarloopModel, gate: L17EscalateGate, router: L5RegimeRouter, train_rows: list, a):
    """Test the single longest training sequence through 4L teacher + student forward + single-pass KL + CKA
    backward + FIRST AdamW step, reporting exact allocated, reserved, free VRAM and synchronized wall time."""
    longest = max(train_rows, key=lambda r: len(r["ids"]))
    T = len(longest["ids"])
    print(f"[preflight] longest row={longest['row_id']} T={T} lora_start={longest['lora_start']} regime={longest['regime']}", flush=True)
    for sp in ([3, 2] if a.stage_3l_epochs > 0 else [2]):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.AdamW(model.lora_parameters(), lr=a.lr_2l, weight_decay=a.weight_decay, betas=(0.9, 0.95))
        opt.zero_grad(set_to_none=True)
        model.train()
        torch.cuda.synchronize()
        t0 = time.time()

        model.n_pass = a.teacher_passes
        with torch.no_grad():
            h_t, _, _, h_l17_post_t = model.forward_with_taps(longest["ids"], use_checkpoint=False, lora_start=T)

        model.n_pass = sp
        h_s, h_pre_s, h_l17_pre_s, h_l17_post_s = model.forward_with_taps(
            longest["ids"], use_checkpoint=True, lora_start=longest["lora_start"]
        )
        grad_hs, kl_t, kl_1, flips, _, is_resp, s0 = chunked_kl_single_pass(
            model, h_s, h_t, longest["labels"], lora_start=longest["lora_start"],
            kl_temp=a.kl_temp, dis_alpha=a.dis_alpha,
            resp_weight=a.resp_weight, prompt_weight=a.prompt_weight,
            scale_factor=1.0, chunk_size=a.chunk_size, do_backward=True,
        )
        l_cos, cos_v = cosine_align_loss(h_l17_post_s[s0:-1], h_l17_post_t[s0:-1])
        l_cka, cka_v = linear_cka_loss(h_l17_post_s[s0:-1], h_l17_post_t[s0:-1])
        l_l17 = a.cos_weight * l_cos + a.cka_weight * l_cka
        torch.autograd.backward([h_s[:-1], l_l17], [grad_hs, torch.ones_like(l_l17)])
        gn = float(torch.nn.utils.clip_grad_norm_(model.lora_parameters(), 1.0))
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = time.time() - t0
        pk_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
        pk_res = torch.cuda.max_memory_reserved() / (1024 ** 3)
        free_b, tot_b = torch.cuda.mem_get_info()
        print(
            f"[preflight {sp}L] T={T} dt={dt:.2f}s kl_resp={kl_t[is_resp].mean().item():.4f} "
            f"cos={cos_v:.4f} cka={cka_v:.4f} gn={gn:.3f} | "
            f"peak_alloc={pk_alloc:.2f}GiB peak_res={pk_res:.2f}GiB free_now={free_b/1024**3:.2f}/{tot_b/1024**3:.2f}GiB",
            flush=True,
        )
        del h_t, h_l17_post_t, h_s, h_pre_s, h_l17_pre_s, h_l17_post_s, grad_hs, opt
        torch.cuda.empty_cache()


def run_stage(
    stage_name: str,
    model: TheseusVarloopModel,
    gate: L17EscalateGate,
    router: L5RegimeRouter,
    train_rows: list,
    val_rows: list,
    fast_val_rows: list,
    student_passes: int,
    epochs: int,
    lr_max: float,
    out_ilora: str,
    out_gates: str,
    val_sha256: str,
    metrics_fp,
    a,
) -> Tuple[bool, Optional[Dict[str, torch.Tensor]]]:
    """Returns (promoted_any, best_lora_state)."""
    if epochs <= 0:
        return False, None

    train_adapter = not a.freeze_adapter_train_gates
    params = model.lora_parameters() if train_adapter else []
    opt = torch.optim.AdamW(params, lr=lr_max, weight_decay=a.weight_decay, betas=(0.9, 0.95)) if train_adapter else None
    gate_opt = torch.optim.AdamW(
        list(gate.parameters()) + list(router.parameters()),
        lr=1e-3,
        weight_decay=1e-2,
    )
    total_opt_steps = max(1, (len(train_rows) * epochs) // a.grad_accum)
    if a.max_steps > 0:
        total_opt_steps = min(total_opt_steps, a.max_steps)
    warmup = max(2, int(0.08 * total_opt_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr_max * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return lr_max * 0.1 + 0.9 * lr_max * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Step-0 full baseline on student_passes (+ fast baseline logged to JSONL if eval_every > 0)
    ev0 = evaluate_all(model, gate, router, val_rows, a.teacher_passes, student_passes, a.kl_temp, a.kl_thr, a.gate_tap, a.chunk_size)
    ev0["stage"] = stage_name
    ev0["step"] = 0
    ev0["fast_val"] = False
    metrics_fp.write(json.dumps(ev0) + "\n")
    metrics_fp.flush()
    print_eval_summary(f"{stage_name} step=0 FULL", ev0)

    if a.eval_every > 0 and len(fast_val_rows) != len(val_rows):
        ev0_f = evaluate_all(model, gate, router, fast_val_rows, a.teacher_passes, student_passes, a.kl_temp, a.kl_thr, a.gate_tap, a.chunk_size)
        ev0_f["stage"] = stage_name
        ev0_f["step"] = 0
        ev0_f["fast_val"] = True
        metrics_fp.write(json.dumps(ev0_f) + "\n")
        metrics_fp.flush()
        print_eval_summary(f"{stage_name} step=0 FAST", ev0_f)

    best_full_kl = ev0["val_kl_resp"]
    best_gate_auc = ev0["gate_auroc"]
    promoted_any = False
    best_lora_state: Optional[Dict[str, torch.Tensor]] = None

    opt_step = 0
    for ep in range(1, epochs + 1):
        order = list(range(len(train_rows)))
        random.shuffle(order)
        model.train()
        gate.train()
        router.train()
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        gate_opt.zero_grad(set_to_none=True)
        acc_kl = acc_cos = acc_cka = acc_gl = acc_rl = 0.0
        micro = 0
        t_step = time.time()

        for idx_i in order:
            maybe_pause_for_desktop(a.pause_vram_mib)
            r = train_rows[idx_i]
            ids = r["ids"]
            lbs = r["labels"]
            lstart = r["lora_start"]
            plen = r["prompt_len"]

            # 1. Frozen 4L teacher
            model.n_pass = a.teacher_passes
            with torch.no_grad():
                h_t, _, _, h_l17_post_t = model.forward_with_taps(ids, use_checkpoint=False, lora_start=len(ids))

            # 2. Student pass (no grad needed if adapter frozen during gate calibration)
            model.n_pass = student_passes
            with torch.set_grad_enabled(train_adapter):
                h_s, h_pre_s, h_l17_pre_s, h_l17_post_s = model.forward_with_taps(
                    ids, use_checkpoint=train_adapter, lora_start=lstart
                )

            # 3. Single-pass chunked KL + exact T=1.0 stats
            grad_hs, kl_t_tok, kl_1_tok, flips_tok, _, is_resp, s0 = chunked_kl_single_pass(
                model, h_s, h_t, lbs,
                lora_start=lstart,
                kl_temp=a.kl_temp,
                dis_alpha=a.dis_alpha,
                resp_weight=a.resp_weight,
                prompt_weight=a.prompt_weight,
                scale_factor=1.0 / a.grad_accum,
                chunk_size=a.chunk_size,
                do_backward=train_adapter,
            )

            # 4. blk.17 CKA + Cosine alignment
            l_cos, cos_v = cosine_align_loss(h_l17_post_s[s0:-1], h_l17_post_t[s0:-1])
            l_cka, cka_v = linear_cka_loss(h_l17_post_s[s0:-1], h_l17_post_t[s0:-1])
            if train_adapter:
                l_l17 = (a.cos_weight * l_cos + a.cka_weight * l_cka) / a.grad_accum
                if a.cos_weight > 0.0 or a.cka_weight > 0.0:
                    torch.autograd.backward([h_s[:-1], l_l17], [grad_hs, torch.ones_like(l_l17)])
                else:
                    h_s[:-1].backward(grad_hs)

            # 5. L17 Disagreement Gate + L5 Router (strictly on non-empty response mask; fixed global pos_weight!)
            if student_passes == 2 and is_resp.any():
                h_gate_in = (h_l17_pre_s[s0:-1] if a.gate_tap == "pre_l17" else h_l17_post_s[s0:-1]).detach()
                g_out = gate(h_gate_in)
                tgt_kl = torch.log1p(kl_1_tok[is_resp].detach())
                tgt_dis = ((kl_1_tok[is_resp] > a.kl_thr) | (flips_tok[is_resp] > 0.5)).float().detach()
                pos_w = torch.tensor(a.gate_pos_weight, device=g_out.device, dtype=torch.float32)
                g_loss = (
                    F.smooth_l1_loss(g_out[is_resp, 0], tgt_kl)
                    + F.binary_cross_entropy_with_logits(g_out[is_resp, 1], tgt_dis, pos_weight=pos_w)
                ) / a.grad_accum
                r_lg = router(h_pre_s[:plen].detach())
                r_tgt = torch.tensor([r["regime_id"]], dtype=torch.long, device=r_lg.device)
                r_loss = F.cross_entropy(r_lg, r_tgt) / a.grad_accum
                (g_loss + r_loss).backward()
                acc_gl += float(g_loss.item()) * a.grad_accum
                acc_rl += float(r_loss.item()) * a.grad_accum

            kl_rep = float(kl_t_tok[is_resp].mean().item()) if is_resp.any() else float(kl_t_tok.mean().item())
            acc_kl += kl_rep
            acc_cos += cos_v
            acc_cka += cka_v
            micro += 1
            del h_t, h_l17_post_t, h_s, h_pre_s, h_l17_pre_s, h_l17_post_s, grad_hs

            if micro % a.grad_accum == 0:
                lr = lr_at(opt_step)
                gnorm = 0.0
                if opt is not None:
                    for pg in opt.param_groups:
                        pg["lr"] = lr
                    gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                if student_passes == 2:
                    torch.nn.utils.clip_grad_norm_(list(gate.parameters()) + list(router.parameters()), 1.0)
                    gate_opt.step()
                    gate_opt.zero_grad(set_to_none=True)
                opt_step += 1
                pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
                dt = time.time() - t_step
                t_step = time.time()
                print(
                    f"[{stage_name} ep {ep}/{epochs} step {opt_step}/{total_opt_steps}] "
                    f"kl_resp={acc_kl/a.grad_accum:.4f} cos={acc_cos/a.grad_accum:.4f} cka={acc_cka/a.grad_accum:.4f} "
                    f"g={acc_gl/a.grad_accum:.3f} r={acc_rl/a.grad_accum:.3f} "
                    f"lr={lr:.2e} gn={gnorm:.3f} pk={pk:.2f}G dt={dt:.1f}s",
                    flush=True,
                )
                acc_kl = acc_cos = acc_cka = acc_gl = acc_rl = 0.0

                if a.eval_every > 0 and opt_step % a.eval_every == 0:
                    ev_f = evaluate_all(model, gate, router, fast_val_rows, a.teacher_passes, student_passes, a.kl_temp, a.kl_thr, a.gate_tap, a.chunk_size)
                    ev_f["stage"] = stage_name
                    ev_f["step"] = opt_step
                    ev_f["fast_val"] = True
                    metrics_fp.write(json.dumps(ev_f) + "\n")
                    metrics_fp.flush()
                    print_eval_summary(f"{stage_name} step={opt_step} FAST", ev_f)

            if a.max_steps > 0 and opt_step >= a.max_steps:
                break

        # Full-val promotion only (never let fast-val and full-val compete against one best score!)
        ev = evaluate_all(model, gate, router, val_rows, a.teacher_passes, student_passes, a.kl_temp, a.kl_thr, a.gate_tap, a.chunk_size)
        ev["stage"] = stage_name
        ev["step"] = opt_step
        ev["epoch_end"] = ep
        ev["fast_val"] = False
        metrics_fp.write(json.dumps(ev) + "\n")
        metrics_fp.flush()
        print_eval_summary(f"{stage_name} ep={ep} FULL", ev)

        should_promote = (ev["val_kl_resp"] < best_full_kl) if train_adapter else (ev["gate_auroc"] > best_gate_auc)
        if should_promote:
            best_full_kl = min(best_full_kl, ev["val_kl_resp"])
            best_gate_auc = max(best_gate_auc, ev["gate_auroc"])
            promoted_any = True
            best_lora_state = model.clone_lora_state()
            ad_name = os.path.splitext(os.path.basename(out_ilora))[0]
            if train_adapter:
                model.export_ilora(out_ilora, name=ad_name)
                print(f"[{stage_name} ep={ep}] promoted paired adapter -> {out_ilora}", flush=True)
            if out_gates and student_passes == 2:
                save_gates(gate, router, out_gates, meta={
                    "adapter_name": ad_name,
                    "gate_tap": a.gate_tap,
                    "norm": "rms_no_weight_eps1e-6",
                    "kl_thr": str(a.kl_thr),
                    "gate_pos_weight": str(a.gate_pos_weight),
                    "val_sha256": val_sha256,
                    "step": str(opt_step),
                    "eval_pop": f"full_{len(val_rows)}",
                    "val_kl_resp": str(ev["val_kl_resp"]),
                    "gate_auroc": str(ev["gate_auroc"]),
                })
                print(f"[{stage_name} ep={ep}] promoted paired gates -> {out_gates}", flush=True)

        if a.max_steps > 0 and opt_step >= a.max_steps:
            break

    return promoted_any, best_lora_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="/data/qlora/weights")
    ap.add_argument("--io-safetensors", default="/data/dspark/inkling_io.safetensors")
    ap.add_argument("--train", default="/data/qlora/theseus/theseus_2l_train.jsonl")
    ap.add_argument("--val", default="/data/qlora/theseus/theseus_2l_val.jsonl")
    ap.add_argument("--out-dir", default="/data/qlora/theseus/out")
    ap.add_argument("--name", default="theseus_2l_v2")
    ap.add_argument("--teacher-passes", type=int, default=4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--stage-3l-epochs", type=int, default=1)
    ap.add_argument("--stage-2l-epochs", type=int, default=2)
    ap.add_argument("--lr-3l", type=float, default=4e-5)
    ap.add_argument("--lr-2l", type=float, default=5e-5)
    ap.add_argument("--kl-temp", type=float, default=1.5)
    ap.add_argument("--kl-thr", type=float, default=0.25)
    ap.add_argument("--gate-tap", choices=["pre_l17", "post_l17"], default="pre_l17", help="pre_l17 matches Metal DSpark Tap 2")
    ap.add_argument("--gate-pos-weight", type=float, default=3.0, help="Fixed global pos_weight for calibrated gate probabilities")
    ap.add_argument("--freeze-adapter-train-gates", action="store_true", help="Freeze LoRA adapter and fit/recalibrate L17 gate + L5 router only")
    ap.add_argument("--dis-alpha", type=float, default=0.0, help="Optional bounded disagreement boost (0.0 for clean baseline)")
    ap.add_argument("--resp-weight", type=float, default=1.0)
    ap.add_argument("--prompt-weight", type=float, default=1.0)
    ap.add_argument("--ctrl-lora", action="store_true", help="Enable recurrent loop-controller LoRAs (pass-conditioned, active on pass>=1)")
    ap.add_argument("--freeze-prelude", action="store_true", help="Freeze Prelude (L00..L05) at zero to preserve bitwise 4L MoE synchronization")
    ap.add_argument("--init-ilora", default="", help="Optional .ilora checkpoint to initialize LoRA weights from")
    ap.add_argument("--cos-weight", type=float, default=0.5)
    ap.add_argument("--cka-weight", type=float, default=0.5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--chunk-size", type=int, default=64)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=3840)
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--fast-val-per-regime", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--val-cap", type=int, default=0)
    ap.add_argument("--preflight-longest", action="store_true", help="Run 1-row longest-seq VRAM+AdamW preflight and exit")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--pause-vram-mib", type=int, default=2000)
    a = ap.parse_args()

    if not (1 <= a.rank <= 16):
        raise ValueError(f"CLI rank={a.rank} outside verified Metal ILOR0001 range 1..16")

    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    np.random.seed(a.seed)

    train_sha = sha256_file(a.train)
    val_sha = sha256_file(a.val)
    model_py_path = inspect.getsourcefile(inkling_qlora_model) or "/data/qlora/inkling_qlora_model.py"
    model_py_sha = sha256_file(model_py_path)
    print(
        f"[provenance] train={a.train} ({train_sha[:12]}) | val={a.val} ({val_sha[:12]}) | "
        f"model_py={model_py_path} ({model_py_sha[:12]}) | gate_tap={a.gate_tap}",
        flush=True,
    )

    t0 = time.time()
    print(f"[theseus] loading TheseusVarloopModel (rank={a.rank}, alpha={a.alpha}, ctrl_lora={a.ctrl_lora}, freeze_prelude={a.freeze_prelude})...", flush=True)
    model = TheseusVarloopModel(
        weights_dir=a.weights_dir,
        io_safetensors=a.io_safetensors,
        n_pass=3,
        lora_rank=a.rank,
        lora_alpha=a.alpha,
        train_ctrl_lora=a.ctrl_lora,
        device="cuda",
        core_on_gpu=True,
    )
    if a.init_ilora:
        model.load_ilora(a.init_ilora)
    if a.freeze_prelude:
        model.freeze_prelude()
    gate = L17EscalateGate(dim=model.E, hidden=64).to("cuda")
    router = L5RegimeRouter(dim=model.E, num_regimes=len(REGIME_NAMES)).to("cuda")
    n_lora = sum(p.numel() for p in model.lora_parameters())
    n_gate = sum(p.numel() for p in gate.parameters()) + sum(p.numel() for p in router.parameters())
    print(f"[theseus] loaded in {time.time()-t0:.1f}s | lora={n_lora/1e6:.2f}M params | gates={n_gate/1e3:.1f}K params", flush=True)

    train_rows = load_theseus_dataset(a.train, a.max_len)
    val_rows = load_theseus_dataset(a.val, a.max_len)
    if a.val_cap > 0:
        val_rows = val_rows[: a.val_cap]
    fast_val_rows = make_fast_val_subset(val_rows, a.fast_val_per_regime)
    tr_lens = sorted(len(r["ids"]) for r in train_rows)
    vl_lens = sorted(len(r["ids"]) for r in val_rows)
    print(
        f"[theseus] train={len(train_rows)} len=[{tr_lens[0]},{tr_lens[len(tr_lens)//2]},{tr_lens[-1]}] | "
        f"val={len(val_rows)} len=[{vl_lens[0]},{vl_lens[len(vl_lens)//2]},{vl_lens[-1]}] | fast_val={len(fast_val_rows)}",
        flush=True,
    )

    if a.preflight_longest:
        run_preflight_longest(model, gate, router, train_rows, a)
        return

    metrics_path = os.path.join(a.out_dir, f"{a.name}_metrics.jsonl")
    with open(metrics_path, "w") as mfp:
        init_lora_state = model.clone_lora_state()

        if a.stage_3l_epochs > 0:
            # Unconditional paired 2L zero-shot baseline BEFORE Stage A (even when --stage-2l-epochs 0!)
            ev_b2 = evaluate_all(model, gate, router, val_rows, a.teacher_passes, 2, a.kl_temp, a.kl_thr, a.gate_tap, a.chunk_size)
            ev_b2["stage"] = "paired_2L_before_stageA"
            ev_b2["step"] = 0
            ev_b2["fast_val"] = False
            mfp.write(json.dumps(ev_b2) + "\n")
            mfp.flush()
            print_eval_summary("paired_2L_before_stageA", ev_b2)

            promoted_a, best_a_state = run_stage(
                stage_name="stageA_4L_to_3L",
                model=model,
                gate=gate,
                router=router,
                train_rows=train_rows,
                val_rows=val_rows,
                fast_val_rows=fast_val_rows,
                student_passes=3,
                epochs=a.stage_3l_epochs,
                lr_max=a.lr_3l,
                out_ilora=os.path.join(a.out_dir, f"{a.name}_stageA_3l.ilora"),
                out_gates="",
                val_sha256=val_sha,
                metrics_fp=mfp,
                a=a,
            )
            # Load promoted Stage A weights (or revert cleanly to step-0 if Stage A did NOT promote!)
            if promoted_a and best_a_state is not None:
                model.load_lora_state(best_a_state)
                print("[theseus] loaded promoted best Stage A weights for paired 2L check / Stage B.", flush=True)
            else:
                print("[theseus] WARNING: Stage A did NOT improve val_kl_resp; checking current weights then reverting before Stage B.", flush=True)

            # Unconditional paired 2L evaluation AFTER Stage A on identical rows!
            ev_a2 = evaluate_all(model, gate, router, val_rows, a.teacher_passes, 2, a.kl_temp, a.kl_thr, a.gate_tap, a.chunk_size)
            ev_a2["stage"] = "paired_2L_after_stageA"
            ev_a2["step"] = a.max_steps if a.max_steps > 0 else (len(train_rows) * a.stage_3l_epochs) // a.grad_accum
            ev_a2["fast_val"] = False
            ev_a2["stageA_promoted"] = promoted_a
            mfp.write(json.dumps(ev_a2) + "\n")
            mfp.flush()
            print_eval_summary("paired_2L_after_stageA", ev_a2)

            if not promoted_a:
                model.load_lora_state(init_lora_state)

        if a.stage_2l_epochs > 0:
            run_stage(
                stage_name="stageB_4L_to_2L",
                model=model,
                gate=gate,
                router=router,
                train_rows=train_rows,
                val_rows=val_rows,
                fast_val_rows=fast_val_rows,
                student_passes=2,
                epochs=a.stage_2l_epochs,
                lr_max=a.lr_2l,
                out_ilora=os.path.join(a.out_dir, f"{a.name}.ilora"),
                out_gates=os.path.join(a.out_dir, f"{a.name}_gates.safetensors"),
                val_sha256=val_sha,
                metrics_fp=mfp,
                a=a,
            )
    print("[theseus] ALL STAGES COMPLETE.", flush=True)


if __name__ == "__main__":
    main()
