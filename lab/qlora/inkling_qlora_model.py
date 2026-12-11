#!/usr/bin/env python3
"""Exact PyTorch CUDA implementation of Inkling 2 Mini (`inkling2_loop` varloop)
for local 16 GB RTX 4080 Attention/Controller QLoRA training -> native `.ilora` (ILOR0001).

Architecture matches `src/engine.rs`, `src/kernels.metal`, `src/prefill.metal`, and `src/persona.rs`:
  - 24 physical layers: Prelude (0..6, 1x), Looped Core (6..18, N_PASS=4x), Coda (18..24, 1x)
  - AttnResMix (RMS-normalized state mixing over block snapshots, BLOCK=6)
  - Loop controllers (q, k, v, ffn) with tanh(gain)/tanh(forget) on passes >= 1
  - Causal depthwise ShortConv (static on SWA; static + dynamic taps on full-attn layers 5,11,17,23)
  - NoPE attention with QK_CLIP, REL_CLIP, log_scale tau, relative position bias (dist < 1024),
    per-head sink + virtual zero-logit sink token, and sigmoid output gate
  - Top-8 Sigmoid+Bias MoE with SiTU activation (beta=4.0, lbeta=25.0, wscale=8.0)
  - Output head sliced to `vocab_size_unpadded = 200058` + softcap = 30.0

Memory layout on 16 GB RTX 4080 (~9.7 GiB static, ~11.5 GiB peak @ 4K ctx):
  - All 24 layers' non-MoE weights (attention, routers, loop controllers, norms, convs): ~1.30 GiB in VRAM
  - 12 Looped Core MoE layers (blk.6..17, 80% of MoE compute): ~6.72 GiB Q4_0 resident in VRAM
  - 12 Outer Prelude/Coda MoE layers (0..5, 18..23): ~6.72 GiB Q4_0 in pinned host RAM, streamed
    into ONE reusable 573 MiB GPU staging buffer per layer
  - `token_embd` on CPU (fast gather per batch -> GPU), `output.weight[:200058]` in VRAM (~0.88 GiB)
  - Trainable BF16 LoRA adapters on attention (+ optional loop controllers), exported straight to `ILOR0001` `.ilora`.
"""
import json
import math
import os
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint

INV_SQRT5 = 0.4472135954999579
INV_SQRT128 = 0.08838834764831845


def rms_norm(x: torch.Tensor, w: Optional[torch.Tensor] = None, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    r = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * r
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


def dequant_q4_expert(q_u8: torch.Tensor, s_f16: torch.Tensor) -> torch.Tensor:
    """Dequantize one expert weight: q_u8 [Out, In//2] uint8, s_f16 [Out, In//32] fp16 -> [Out, In] bf16."""
    Out, nblk = s_f16.shape
    q = q_u8.view(Out, nblk, 16)
    lo = (q & 0x0F).to(torch.bfloat16) - 8.0
    hi = (q >> 4).to(torch.bfloat16) - 8.0
    w = torch.cat((lo, hi), dim=-1) * s_f16.unsqueeze(-1).to(torch.bfloat16)
    return w.reshape(Out, nblk * 32)


class Q4MoEFunction(torch.autograd.Function):
    """Memory-lean frozen Q4_0 Top-8 SiTU MoE with exact backward w.r.t. x_f and routing weights."""

    @staticmethod
    def forward(
        ctx,
        x_f: torch.Tensor,         # [T, E] bf16/fp32
        sel_idx: torch.Tensor,     # [T, TOPK] int64
        sel_w: torch.Tensor,       # [T, TOPK] fp32
        gu_q: torch.Tensor,        # [NEXP, 2*FF, E//2] uint8 (on GPU)
        gu_s: torch.Tensor,        # [NEXP, 2*FF, E//32] fp16 (on GPU)
        dn_q: torch.Tensor,        # [NEXP, E, FF//2] uint8 (on GPU)
        dn_s: torch.Tensor,        # [NEXP, E, FF//32] fp16 (on GPU)
        beta: float,
        lbeta: float,
    ) -> torch.Tensor:
        T, E = x_f.shape
        FF = gu_q.shape[1] // 2
        x_bf = x_f.to(torch.bfloat16)
        out = torch.zeros((T, E), device=x_f.device, dtype=torch.float32)

        flat_idx = sel_idx.reshape(-1)
        flat_w = sel_w.reshape(-1)
        flat_tok = torch.arange(T, device=x_f.device).unsqueeze(1).expand_as(sel_idx).reshape(-1)

        order = torch.argsort(flat_idx)
        s_exp = flat_idx[order]
        s_tok = flat_tok[order]
        s_w = flat_w[order]

        uniq_exps, counts = torch.unique_consecutive(s_exp, return_counts=True)
        uniq_list = uniq_exps.tolist()
        counts_list = counts.tolist()

        pos = 0
        for e_id, cnt in zip(uniq_list, counts_list):
            toks = s_tok[pos : pos + cnt]
            ws = s_w[pos : pos + cnt].unsqueeze(-1)  # [cnt, 1] fp32
            pos += cnt

            xe = x_bf.index_select(0, toks)  # [cnt, E]
            w_gu = dequant_q4_expert(gu_q[e_id], gu_s[e_id])  # [2*FF, E]
            gu_out = F.linear(xe, w_gu).float()
            gt, up = gu_out[:, :FF], gu_out[:, FF:]
            act = beta * torch.tanh(gt / beta) * torch.sigmoid(gt)
            if lbeta > 0.0:
                act = act * (lbeta * torch.tanh(up / lbeta))
            else:
                act = act * up

            w_dn = dequant_q4_expert(dn_q[e_id], dn_s[e_id])  # [E, FF]
            ye = F.linear(act.to(torch.bfloat16), w_dn).float() * ws
            out.index_add_(0, toks, ye)

        ctx.save_for_backward(x_bf, sel_idx, sel_w)
        ctx.moe_src = (gu_q, gu_s, dn_q, dn_s)
        ctx.beta = beta
        ctx.lbeta = lbeta
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_bf, sel_idx, sel_w = ctx.saved_tensors
        gu_q, gu_s, dn_q, dn_s = ctx.moe_src
        beta, lbeta = ctx.beta, ctx.lbeta
        T, E = x_bf.shape
        FF = gu_q.shape[1] // 2
        go_f = grad_out.float()

        grad_x = torch.zeros((T, E), device=x_bf.device, dtype=torch.float32)
        grad_w_flat = torch.zeros(sel_w.numel(), device=x_bf.device, dtype=torch.float32)

        flat_idx = sel_idx.reshape(-1)
        flat_w = sel_w.reshape(-1)
        flat_tok = torch.arange(T, device=x_bf.device).unsqueeze(1).expand_as(sel_idx).reshape(-1)

        order = torch.argsort(flat_idx)
        s_exp = flat_idx[order]
        s_tok = flat_tok[order]
        s_w = flat_w[order]

        uniq_exps, counts = torch.unique_consecutive(s_exp, return_counts=True)
        uniq_list = uniq_exps.tolist()
        counts_list = counts.tolist()

        pos = 0
        for e_id, cnt in zip(uniq_list, counts_list):
            sl = slice(pos, pos + cnt)
            toks = s_tok[sl]
            ws = s_w[sl].unsqueeze(-1)
            orig_slots = order[sl]
            pos += cnt

            xe = x_bf.index_select(0, toks)
            goe = go_f.index_select(0, toks)  # [cnt, E]

            w_gu = dequant_q4_expert(gu_q[e_id], gu_s[e_id])  # [2*FF, E]
            gu_out = F.linear(xe, w_gu).float()
            gt, up = gu_out[:, :FF], gu_out[:, FF:]

            th_g = torch.tanh(gt / beta)
            sg_g = torch.sigmoid(gt)
            f_gt = beta * th_g * sg_g
            # d/dgt [beta * tanh(gt/beta) * sigm(gt)]
            df_gt = (1.0 - th_g * th_g) * sg_g + beta * th_g * sg_g * (1.0 - sg_g)

            if lbeta > 0.0:
                th_u = torch.tanh(up / lbeta)
                f_up = lbeta * th_u
                df_up = 1.0 - th_u * th_u
            else:
                f_up = up
                df_up = torch.ones_like(up)

            act = f_gt * f_up  # [cnt, FF]
            w_dn = dequant_q4_expert(dn_q[e_id], dn_s[e_id])  # [E, FF]
            ye_raw = F.linear(act.to(torch.bfloat16), w_dn).float()  # [cnt, E]

            # grad w.r.t. routing weight w
            grad_w_flat.index_copy_(0, orig_slots, (goe * ye_raw).sum(dim=-1))

            # grad w.r.t. act -> gt, up -> xe
            grad_ye_raw = (goe * ws).to(torch.bfloat16)
            grad_act = (grad_ye_raw @ w_dn).float()  # [cnt, FF]
            grad_gt = grad_act * f_up * df_gt
            grad_up = grad_act * f_gt * df_up
            grad_gu = torch.cat((grad_gt, grad_up), dim=-1).to(torch.bfloat16)  # [cnt, 2*FF]
            grad_xe = (grad_gu @ w_gu).float()
            grad_x.index_add_(0, toks, grad_xe)

        return (
            grad_x.to(x_bf.dtype),
            None,
            grad_w_flat.view_as(sel_w),
            None,
            None,
            None,
            None,
            None,
            None,
        )


class LoRALinear(nn.Module):
    """Frozen BF16 base weight + trainable BF16 LoRA (y = x @ W.T + scale * (x @ A.T) @ B.T)."""

    def __init__(self, weight_bf16: torch.Tensor, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.register_buffer("weight", weight_bf16)  # [out_dim, in_dim] bf16
        out_dim, in_dim = weight_bf16.shape
        self.rank = rank
        self.scale = alpha / rank if rank > 0 else 0.0
        if rank > 0:
            self.lora_a = nn.Parameter(torch.empty(rank, in_dim, dtype=torch.bfloat16, device=weight_bf16.device))
            self.lora_b = nn.Parameter(torch.zeros(out_dim, rank, dtype=torch.bfloat16, device=weight_bf16.device))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.lora_a = None
            self.lora_b = None

    def forward(self, x: torch.Tensor, lora_start: int = 0) -> torch.Tensor:
        xb = x.to(torch.bfloat16)
        y = F.linear(xb, self.weight)
        if self.rank > 0:
            if lora_start <= 0:
                y = y + (F.linear(F.linear(xb, self.lora_a), self.lora_b) * self.scale)
            elif lora_start < xb.shape[0]:
                # Deployment-matched side-role mode: base weights ONLY on mounted bank (< lora_start),
                # adapter active ONLY on the aside's own seam/answer tokens (>= lora_start)!
                tail = xb[lora_start:]
                delta = F.linear(F.linear(tail, self.lora_a), self.lora_b) * self.scale
                y = torch.cat((y[:lora_start], y[lora_start:] + delta), dim=0)
        return y.float()


class InklingVarloopQLoRA(nn.Module):
    def __init__(
        self,
        weights_dir: str,
        io_safetensors: str,
        n_pass: int = 4,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        train_ctrl_lora: bool = True,
        device: str = "cuda",
        core_on_gpu: bool = True,
        q_chunk: int = 256,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.n_pass = n_pass
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.train_ctrl_lora = train_ctrl_lora
        self.q_chunk = q_chunk

        with open(os.path.join(weights_dir, "config.json")) as f:
            self.cfg = json.load(f)
        c = self.cfg
        self.E = c["E"]
        self.N_PHYS = c["N_PHYS"]
        self.NEXP = c["NEXP"]
        self.TOPK = c["TOPK"]
        self.FF = c["FF"]
        self.NH = c["NH"]
        self.NKV = c["NKV"]
        self.HD = c["HD"]
        self.NREL = c["NREL"]
        self.EXT = c["EXT"]
        self.BLOCK = c["BLOCK"]
        self.LOOP_START = c["LOOP_START"]
        self.LOOP_END = c["LOOP_END"]
        self.n_vocab = c["vocab_size_unpadded"]
        self.eps = c["eps"]
        self.log_alpha = c["log_alpha"]
        self.log_floor = float(c["log_floor"])
        self.qk_clip = c["qk_clip"]
        self.rel_clip = c["rel_clip"]
        self.situ_beta = c["situ_beta"]
        self.situ_lbeta = c["situ_lbeta"]
        self.wscale = c["wscale"]
        self.softcap = c["softcap"]
        self.swa_pattern = c["swa_pattern"]

        # Load IO weights (keep token_embd on CPU to save 0.9 GiB VRAM; output[:200058] on GPU)
        with safe_open(io_safetensors, framework="pt", device="cpu") as f:
            self.tok_embd_cpu = f.get_tensor("token_embd.weight").to(torch.bfloat16).pin_memory()
            self.register_buffer("tok_norm", f.get_tensor("token_embd_norm.weight").float().to(self.device))
            out_w = f.get_tensor("output.weight")[: self.n_vocab].to(torch.bfloat16).contiguous()
            self.register_buffer("output_weight", out_w.to(self.device))

        # Load non-MoE weights onto GPU
        nm_path = os.path.join(weights_dir, "non_moe.safetensors")
        nm = {}
        with safe_open(nm_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                nm[k] = f.get_tensor(k)

        self.register_buffer("output_norm", nm["output_norm.weight"].float().to(self.device))
        self.register_buffer("output_res_query", nm["output_res_query.weight"].float().view(1, self.E).to(self.device))

        self.layers = nn.ModuleList()
        for i in range(self.N_PHYS):
            p = f"blk.{i}."
            swa = self.swa_pattern[i]
            lm = nn.Module()
            lm.swa = swa
            lm.wq = LoRALinear(nm[p + "attn_q.weight"].to(self.device), lora_rank, lora_alpha)
            lm.wk = LoRALinear(nm[p + "attn_k.weight"].to(self.device), lora_rank, lora_alpha)
            lm.wv = LoRALinear(nm[p + "attn_v.weight"].to(self.device), lora_rank, lora_alpha)
            lm.wo = LoRALinear(nm[p + "attn_output.weight"].to(self.device), lora_rank, lora_alpha)
            lm.wgate = LoRALinear(nm[p + "attn_gate.weight"].to(self.device), lora_rank, lora_alpha)
            lm.wrel = LoRALinear(nm[p + "attn_rel.weight"].to(self.device), lora_rank, lora_alpha)
            lm.wsink = LoRALinear(nm[p + "attn_sink_proj.weight"].to(self.device), lora_rank, lora_alpha)
            lm.register_buffer("router", nm[p + "ffn_gate_inp.weight"].to(torch.bfloat16).to(self.device))
            lm.register_buffer("exp_bias", nm[p + "exp_probs_b.bias"].float().to(self.device))

            if not swa:
                lm.register_buffer("kconvp", nm[p + "attn_k_conv_proj.weight"].to(torch.bfloat16).to(self.device))
                lm.register_buffer("vconvp", nm[p + "attn_v_conv_proj.weight"].to(torch.bfloat16).to(self.device))
                lm.register_buffer("q_inp_norm", nm[p + "attn_q_inp_norm.weight"].float().to(self.device))
                lm.register_buffer("k_inp_norm", nm[p + "attn_k_inp_norm.weight"].float().to(self.device))
                lm.register_buffer("v_inp_norm", nm[p + "attn_v_inp_norm.weight"].float().to(self.device))
                lm.register_buffer("attn_res_query", nm[p + "attn_res_query.weight"].float().view(3, self.E).to(self.device))
            else:
                lm.register_buffer("attn_norm", nm[p + "attn_norm.weight"].float().to(self.device))
                if (p + "attn_res_query.weight") in nm:
                    lm.register_buffer("attn_res_query", nm[p + "attn_res_query.weight"].float().view(1, self.E).to(self.device))
                else:
                    lm.attn_res_query = None

            lm.register_buffer("ffn_res_query", nm[p + "ffn_res_query.weight"].float().view(1, self.E).to(self.device))
            lm.register_buffer("ffn_norm", nm[p + "ffn_norm.weight"].float().to(self.device))
            lm.register_buffer("q_clip", nm[p + "attn_q_clip.weight"].float().reshape(self.NH, self.HD).to(self.device))
            lm.register_buffer("rel_clip", nm[p + "attn_rel_clip.weight"].float().reshape(self.NH, self.NREL).to(self.device))
            lm.register_buffer("rel_bias", nm[p + "attn_rel_bias.weight"].float().reshape(self.EXT, self.NREL).to(self.device))
            lm.register_buffer("k_conv", nm[p + "attn_k_conv.weight"].float().reshape(self.NKV * self.HD, 1, 4).to(self.device))
            lm.register_buffer("v_conv", nm[p + "attn_v_conv.weight"].float().reshape(self.NKV * self.HD, 1, 4).to(self.device))
            lm.register_buffer("attn_post_conv", nm[p + "attn_post_conv.weight"].float().reshape(self.E, 1, 4).to(self.device))
            lm.register_buffer("ffn_post_conv", nm[p + "ffn_post_conv.weight"].float().reshape(self.E, 1, 4).to(self.device))

            if self.LOOP_START <= i < self.LOOP_END:
                lm.register_buffer("loop_msg_query", nm[p + "loop_msg_query.weight"].float().reshape(4, self.E).to(self.device))
                cr = lora_rank if train_ctrl_lora else 0
                for cname in ("q", "k", "v", "ffn"):
                    setattr(lm, f"ctrl_{cname}_down", LoRALinear(nm[p + f"loop_{cname}_ctrl_down.weight"].to(self.device), cr, lora_alpha))
                    setattr(lm, f"ctrl_{cname}_gain", LoRALinear(nm[p + f"loop_{cname}_ctrl_gain.weight"].to(self.device), cr, lora_alpha))
                    setattr(lm, f"ctrl_{cname}_forget", LoRALinear(nm[p + f"loop_{cname}_ctrl_forget.weight"].to(self.device), cr, lora_alpha))

            self.layers.append(lm)

        # Load frozen Q4_0 MoE experts: Core (6..17) in VRAM, Outer (0..5, 18..23) in pinned host RAM!
        self.moe_on_gpu: Dict[int, bool] = {}
        self.moe_tensors: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for i in range(self.N_PHYS):
            mp = os.path.join(weights_dir, f"moe_q4_L{i:02d}.safetensors")
            on_gpu = core_on_gpu and (self.LOOP_START <= i < self.LOOP_END)
            self.moe_on_gpu[i] = on_gpu
            with safe_open(mp, framework="pt", device="cpu") as f:
                gu_q = f.get_tensor("gu_q")
                gu_s = f.get_tensor("gu_s")
                dn_q = f.get_tensor("dn_q")
                dn_s = f.get_tensor("dn_s")
            if on_gpu:
                self.moe_tensors[i] = (
                    gu_q.to(self.device),
                    gu_s.to(self.device),
                    dn_q.to(self.device),
                    dn_s.to(self.device),
                )
            else:
                self.moe_tensors[i] = (
                    gu_q.pin_memory(),
                    gu_s.pin_memory(),
                    dn_q.pin_memory(),
                    dn_s.pin_memory(),
                )

        # Single reusable GPU staging buffer for outer MoE layers (573 MiB)
        ref = self.moe_tensors[0]
        self._stage_gu_q = torch.empty_like(ref[0], device=self.device)
        self._stage_gu_s = torch.empty_like(ref[1], device=self.device)
        self._stage_dn_q = torch.empty_like(ref[2], device=self.device)
        self._stage_dn_s = torch.empty_like(ref[3], device=self.device)

    def _get_moe_gpu(self, layer_idx: int):
        gu_q, gu_s, dn_q, dn_s = self.moe_tensors[layer_idx]
        if self.moe_on_gpu[layer_idx]:
            return gu_q, gu_s, dn_q, dn_s
        self._stage_gu_q.copy_(gu_q, non_blocking=True)
        self._stage_gu_s.copy_(gu_s, non_blocking=True)
        self._stage_dn_q.copy_(dn_q, non_blocking=True)
        self._stage_dn_s.copy_(dn_s, non_blocking=True)
        return self._stage_gu_q, self._stage_gu_s, self._stage_dn_q, self._stage_dn_s

    def _attn_res_mix(self, states: List[torch.Tensor], Q: Optional[torch.Tensor]) -> torch.Tensor:
        """Exact k_mix: states list of [T, E] fp32, Q [nQ, E] fp32 -> [nQ, T, E] fp32."""
        if Q is None:
            return states[0].unsqueeze(0)
        S = torch.stack(states, dim=0).float()  # [nS, T, E]
        rr = torch.rsqrt(S.pow(2).mean(dim=-1, keepdim=True) + 1e-6)  # [nS, T, 1]
        Sn = S * rr  # [nS, T, E] (RMS-normalized states)
        # scores[q, i, t] = dot(Sn[i, t], Q[q]) / 48.0
        scores = torch.einsum("ite,qe->qit", Sn, Q) * (1.0 / 48.0)  # [nQ, nS, T]
        w = torch.softmax(scores, dim=1)  # [nQ, nS, T]
        return torch.einsum("qit,ite->qte", w, Sn)  # [nQ, T, E]

    def _apply_loop_ctrl(
        self, lm: nn.Module, cname: str, u: torch.Tensor, m: torch.Tensor, norm_w: torch.Tensor, lora_start: int = 0
    ) -> torch.Tensor:
        un = u * torch.rsqrt(u.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        mn = m * torch.rsqrt(m.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        cat = torch.cat((un, mn), dim=-1)  # [T, 2*E]
        g = getattr(lm, f"ctrl_{cname}_down")(cat, lora_start)   # [T, 64]
        dg = getattr(lm, f"ctrl_{cname}_gain")(g, lora_start)    # [T, E]
        df = getattr(lm, f"ctrl_{cname}_forget")(g, lora_start)  # [T, E]
        o = u - torch.tanh(df) * u + torch.tanh(dg) * m
        return rms_norm(o, norm_w, self.eps)

    def _short_conv(self, x: torch.Tensor, w: torch.Tensor, dyn: Optional[torch.Tensor], is_full: bool) -> torch.Tensor:
        """Exact causal depthwise short-conv (k=4) + optional dynamic taps for K/V."""
        # x: [T, C] fp32, w: [C, 1, 4] fp32, dyn: [T, NKV, 4] or None
        T, C = x.shape
        xt = x.transpose(0, 1).unsqueeze(0)  # [1, C, T]
        xp = F.pad(xt, (3, 0))               # [1, C, T+3]
        acc = F.conv1d(xp, w, groups=C).squeeze(0).transpose(0, 1)  # [T, C]
        if dyn is not None:
            # tp[0]*x_t + tp[1]*x_{t-1} + tp[2]*x_{t-2} + tp[3]*x_{t-3}
            # xp[:, :, 3:] = x_t, xp[:, :, 2:-1] = x_{t-1}, ...
            x_g = x.view(T, self.NKV, self.HD)
            x_pad = F.pad(x_g, (0, 0, 0, 0, 3, 0))  # [T+3, NKV, HD]
            tp = dyn.view(T, self.NKV, 4)
            d_acc = (
                tp[:, :, 0:1] * x_pad[3 : 3 + T]
                + tp[:, :, 1:2] * x_pad[2 : 2 + T]
                + tp[:, :, 2:3] * x_pad[1 : 1 + T]
                + tp[:, :, 3:4] * x_pad[0:T]
            ).reshape(T, C)
            acc = acc + d_acc
            return (x + acc) * (1.0 / 3.0)
        return (x + acc) * INV_SQRT5

    def _tiled_attention(
        self,
        q: torch.Tensor,         # [T, NH, HD] fp32 (already clipped & scaled by tau/sqrt(128))
        k: torch.Tensor,         # [T, NKV, HD] fp32 (already clipped)
        v: torch.Tensor,         # [T, NKV, HD] fp32 (already rms-normed)
        r: torch.Tensor,         # [T, NH, NREL] fp32 (already clipped & scaled by tau)
        sink: torch.Tensor,      # [T, NH] fp32
        gate: torch.Tensor,      # [T, NH, HD] fp32
        rel_bias: torch.Tensor,  # [EXT, NREL] fp32
        swa: bool,
    ) -> torch.Tensor:
        """Exact causal attention with relative-position bias (dist<1024), SWA (window=1024),
        per-head sink subtraction, virtual zero-logit sink (m_init=0, l_init=1), and sigmoid gate."""
        T = q.shape[0]
        # Expand K/V across GQA groups (3 query heads per KV head)
        k_exp = k.unsqueeze(2).expand(T, self.NKV, 3, self.HD).reshape(T, self.NH, self.HD)
        v_exp = v.unsqueeze(2).expand(T, self.NKV, 3, self.HD).reshape(T, self.NH, self.HD)

        # Transpose to [NH, T, D]
        qt = q.permute(1, 0, 2).to(torch.bfloat16)
        kt = k_exp.permute(1, 0, 2).to(torch.bfloat16)
        vt = v_exp.permute(1, 0, 2).to(torch.bfloat16)
        rt = r.permute(1, 0, 2)       # [NH, T, NREL] fp32
        st = sink.permute(1, 0)       # [NH, T] fp32

        out_chunks = []
        qc = min(self.q_chunk, 128) if T > 6144 else self.q_chunk
        use_tile_ckpt = self.training and T > qc

        def _attn_tile(q_sub, k_sub, v_sub, r_sub, s_sub, rb, q0_i: int, k0_i: int):
            nq = q_sub.shape[1]
            nk = k_sub.shape[1]
            q1_i = q0_i + nq
            scores = torch.bmm(q_sub, k_sub.transpose(1, 2)).float()
            qp = torch.arange(q0_i, q1_i, device=q_sub.device).unsqueeze(1)
            kp = torch.arange(k0_i, k0_i + nk, device=q_sub.device).unsqueeze(0)
            dist = qp - kp
            valid = (dist >= 0) & (dist < self.EXT if swa else True)
            in_rel = (dist >= 0) & (dist < self.EXT)
            max_d = min(self.EXT, q1_i - k0_i)
            rb_sub = rb[:max_d]
            r_scores = torch.matmul(r_sub, rb_sub.transpose(0, 1))
            d_idx = dist.clamp(0, max_d - 1).unsqueeze(0).expand(self.NH, nq, nk)
            rel_add = torch.gather(r_scores, 2, d_idx)
            scores = scores + torch.where(in_rel.unsqueeze(0), rel_add, 0.0)
            scores = scores - s_sub.unsqueeze(-1)
            scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
            mx = torch.clamp(scores.max(dim=-1, keepdim=True).values, min=0.0)
            exp_s = torch.exp(scores - mx)
            denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(-mx)
            probs = (exp_s / denom).to(torch.bfloat16)
            return torch.bmm(probs, v_sub).float()

        for q0 in range(0, T, qc):
            q1 = min(T, q0 + qc)
            k0 = max(0, q0 + 1 - self.EXT) if swa else 0
            k1 = q1
            q_sub = qt[:, q0:q1, :]
            k_sub = kt[:, k0:k1, :]
            v_sub = vt[:, k0:k1, :]
            r_sub = rt[:, q0:q1, :]
            s_sub = st[:, q0:q1]
            if use_tile_ckpt:
                o_tile = checkpoint(
                    _attn_tile, q_sub, k_sub, v_sub, r_sub, s_sub, rel_bias, q0, k0, use_reentrant=False
                )
            else:
                o_tile = _attn_tile(q_sub, k_sub, v_sub, r_sub, s_sub, rel_bias, q0, k0)
            out_chunks.append(o_tile)

        out = torch.cat(out_chunks, dim=1).permute(1, 0, 2)  # [T, NH, HD]
        return (out * torch.sigmoid(gate)).reshape(T, self.NH * self.HD)

    def _run_layer(
        self,
        ip: int,
        cur: torch.Tensor,
        blocks: Tuple[torch.Tensor, ...],
        msg0: Optional[torch.Tensor],
        msg1: Optional[torch.Tensor],
        lora_start: int = 0,
    ) -> torch.Tensor:
        lm = self.layers[ip]
        T = cur.shape[0]
        st = list(blocks) + [cur]
        has_ctl = msg0 is not None

        # 1. Attention inputs (AttnResMix + optional Loop Controller)
        if has_ctl:
            u_all = self._attn_res_mix(st, lm.attn_res_query)  # [1 or 3, T, E]
            m_all = self._attn_res_mix([msg0, msg1], lm.loop_msg_query)  # [4, T, E]
            if lm.swa:
                xq = self._apply_loop_ctrl(lm, "q", u_all[0], m_all[0], lm.attn_norm, lora_start)
                xk = self._apply_loop_ctrl(lm, "k", u_all[0], m_all[1], lm.attn_norm, lora_start)
                xv = self._apply_loop_ctrl(lm, "v", u_all[0], m_all[2], lm.attn_norm, lora_start)
            else:
                xq = self._apply_loop_ctrl(lm, "q", u_all[0], m_all[0], lm.q_inp_norm, lora_start)
                xk = self._apply_loop_ctrl(lm, "k", u_all[1], m_all[1], lm.k_inp_norm, lora_start)
                xv = self._apply_loop_ctrl(lm, "v", u_all[2], m_all[2], lm.v_inp_norm, lora_start)
        else:
            u_all = self._attn_res_mix(st, lm.attn_res_query)
            if lm.swa:
                x0 = rms_norm(u_all[0], lm.attn_norm, self.eps)
                xq = xk = xv = x0
            else:
                xq = rms_norm(u_all[0], lm.q_inp_norm, self.eps)
                xk = rms_norm(u_all[1], lm.k_inp_norm, self.eps)
                xv = rms_norm(u_all[2], lm.v_inp_norm, self.eps)

        # 2. Projections (with BF16 Attention LoRA active only on >= lora_start!)
        q = lm.wq(xq, lora_start).view(T, self.NH, self.HD)
        gate = lm.wgate(xq, lora_start).view(T, self.NH, self.HD)
        r = lm.wrel(xq, lora_start).view(T, self.NH, self.NREL)
        sink = lm.wsink(xq, lora_start)  # [T, NH]
        k_raw = lm.wk(xk, lora_start)    # [T, NKV*HD]
        v_raw = lm.wv(xv, lora_start)    # [T, NKV*HD]

        if not lm.swa:
            kdyn = F.linear(xk.to(torch.bfloat16), lm.kconvp).float()
            vdyn = F.linear(xv.to(torch.bfloat16), lm.vconvp).float()
        else:
            kdyn = vdyn = None

        # 3. K/V short-conv + Q/K/R clipping + V RMSNorm + log-scale tau
        k_c = self._short_conv(k_raw, lm.k_conv, kdyn, not lm.swa).view(T, self.NKV, self.HD)
        v_c = self._short_conv(v_raw, lm.v_conv, vdyn, not lm.swa).view(T, self.NKV, self.HD)

        if not lm.swa:
            pos = torch.arange(1, T + 1, device=cur.device, dtype=torch.float32)
            tau = (1.0 + self.log_alpha * torch.log(torch.clamp(pos / self.log_floor, min=1.0))).view(T, 1, 1)
        else:
            tau = 1.0

        q = q * lm.q_clip.unsqueeze(0)
        q_norm = torch.sqrt(q.pow(2).sum(dim=-1, keepdim=True))
        q = q * torch.clamp(self.qk_clip / (q_norm + 1e-6), 0.0, 1.0) * tau * INV_SQRT128

        r = r * lm.rel_clip.unsqueeze(0)
        r_norm = torch.sqrt(r.pow(2).sum(dim=-1, keepdim=True))
        r = r * torch.clamp(self.rel_clip / (r_norm + 1e-6), 0.0, 1.0) * tau

        k_norm = torch.sqrt(k_c.pow(2).sum(dim=-1, keepdim=True))
        k = k_c * torch.clamp(self.qk_clip / (k_norm + 1e-6), 0.0, 1.0)
        v = v_c * torch.rsqrt(v_c.pow(2).mean(dim=-1, keepdim=True) + 1e-6)

        # 4. Causal attention + output projection + post-conv + residual
        attn_out = self._tiled_attention(q, k, v, r, sink, gate, lm.rel_bias, lm.swa)
        wo_y = lm.wo(attn_out, lora_start)  # [T, E]
        post_a = self._short_conv(wo_y, lm.attn_post_conv, None, False)
        block_start = (ip % self.BLOCK) == 0
        mid = post_a if block_start else (cur + post_a)

        # 5. FFN input (with updated blocks list if block_start)
        st_f = (list(blocks) + [cur, mid]) if block_start else (list(blocks) + [mid])
        u_f = self._attn_res_mix(st_f, lm.ffn_res_query)[0]
        if has_ctl:
            x_f = self._apply_loop_ctrl(lm, "ffn", u_f, m_all[3], lm.ffn_norm, lora_start)
        else:
            x_f = rms_norm(u_f, lm.ffn_norm, self.eps)

        # 6. Top-8 Router + Frozen Q4_0 MoE + FFN post-conv + residual
        rlog = F.linear(x_f.to(torch.bfloat16), lm.router).float()
        pr = torch.sigmoid(rlog)
        sel_scores = pr + lm.exp_bias.unsqueeze(0)
        _, sel_idx = torch.topk(sel_scores, self.TOPK, dim=-1)
        sel_pr = torch.gather(pr, 1, sel_idx)
        sel_w = sel_pr / (sel_pr.sum(dim=-1, keepdim=True) + 1e-20) * self.wscale

        gu_q, gu_s, dn_q, dn_s = self._get_moe_gpu(ip)
        ffn_y = Q4MoEFunction.apply(x_f, sel_idx, sel_w, gu_q, gu_s, dn_q, dn_s, self.situ_beta, self.situ_lbeta)
        post_f = self._short_conv(ffn_y, lm.ffn_post_conv, None, False)
        return mid + post_f

    def forward_hidden(self, input_ids: torch.Tensor, use_checkpoint: bool = True, lora_start: int = 0) -> torch.Tensor:
        """input_ids: [T] int64 (CPU or CUDA) -> final normed hidden [T, E] fp32.
        lora_start > 0 matches inkarus side-role deployment: tokens < lora_start (mounted bank)
        run through base weights ONLY so K/V is 100% base-packed; LoRA activates only on >= lora_start!
        """
        ids_cpu = input_ids.detach().cpu().long()
        emb = self.tok_embd_cpu.index_select(0, ids_cpu).to(self.device, non_blocking=True).float()
        cur = rms_norm(emb, self.tok_norm, self.eps)

        blocks: List[torch.Tensor] = []

        bf16_ckpt = use_checkpoint and self.training and int(ids_cpu.numel()) > 6144
        if bf16_ckpt:
            cur = cur.to(torch.bfloat16)

        def run_step(ip, cur_t, blocks_t, m0, m1):
            if use_checkpoint and self.training:
                # Pack variable-length blocks into tuple for checkpoint.
                # For long >6K sequences, keep inter-layer boundary tensors in shared bf16 on GPU
                # (zero per-layer duplicate copies, zero host-RAM pinning) while all layer math stays fp32.
                n_b = len(blocks_t)
                has_m = m0 is not None
                def fn(*args):
                    c_in = args[0].float() if bf16_ckpt else args[0]
                    b_in = tuple(b.float() for b in args[1 : 1 + n_b]) if bf16_ckpt else args[1 : 1 + n_b]
                    mm0 = (args[1 + n_b].float() if bf16_ckpt else args[1 + n_b]) if has_m else None
                    mm1 = (args[2 + n_b].float() if bf16_ckpt else args[2 + n_b]) if has_m else None
                    out_t = self._run_layer(ip, c_in, b_in, mm0, mm1, lora_start)
                    return out_t.to(torch.bfloat16) if bf16_ckpt else out_t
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

        # Looped Core: 6..18 x n_pass
        for p_idx in range(self.n_pass):
            if p_idx > 0:
                cur = prelude
                blocks = list(prelude_blocks)
            m0 = bank0 if p_idx > 0 else None
            m1 = bank1 if p_idx > 0 else None
            for ip in range(self.LOOP_START, self.LOOP_END):
                nxt = run_step(ip, cur, blocks, m0, m1)
                if ip % self.BLOCK == 0:
                    blocks.append(cur)
                cur = nxt
            bank0 = blocks[len(prelude_blocks) + 1]
            bank1 = cur

        # Coda: 18..24
        for ip in range(self.LOOP_END, self.N_PHYS):
            nxt = run_step(ip, cur, blocks, None, None)
            if ip % self.BLOCK == 0:
                blocks.append(cur)
            cur = nxt

        # Output AttnResMix + output_norm
        out_stack = ([b.float() for b in blocks] + [cur.float()]) if bf16_ckpt else (blocks + [cur])
        h_out = self._attn_res_mix(out_stack, self.output_res_query)[0]
        return rms_norm(h_out, self.output_norm, self.eps)

    def logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        raw = F.linear(h.to(torch.bfloat16), self.output_weight).float()
        if self.softcap > 0.0:
            raw = self.softcap * torch.tanh(raw / self.softcap)
        return raw

    def chunked_ce_loss(self, h: torch.Tensor, labels: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
        """Memory-lean chunked cross-entropy over [T, 200058] with ignore_index=-100 (for eval/no_grad)."""
        # Predict position t+1 from hidden state at t
        h_shift = h[:-1]
        y_shift = labels[1:].to(h.device)
        valid_mask = y_shift != -100
        n_valid = valid_mask.sum()
        if n_valid == 0:
            return h.sum() * 0.0
        h_v = h_shift[valid_mask]
        y_v = y_shift[valid_mask]
        M = h_v.shape[0]
        total_loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for s in range(0, M, chunk_size):
            e = min(M, s + chunk_size)
            lg = self.logits_from_hidden(h_v[s:e])
            total_loss = total_loss + F.cross_entropy(lg, y_v[s:e], reduction="sum")
        return total_loss / n_valid

    def chunked_ce_loss_backward(
        self,
        h: torch.Tensor,
        labels: torch.Tensor,
        scale: float = 1.0,
        chunk_size: int = 128,
    ) -> float:
        """Exact chunked-backward cross-entropy (O(1) peak LM-head VRAM regardless of supervised length M).

        Backpropagates each `[<=chunk_size, 200058]` logit chunk immediately into a detached `h_shift`
        gradient buffer so PyTorch never holds multiple `[chunk, V]` graphs simultaneously, then runs
        one single `h[:-1].backward(d_h)` through the LoRA backbone. Bit-equivalent to `loss.backward()`.
        """
        h_shift = h[:-1]
        y_shift = labels[1:].to(h.device)
        valid_idx = torch.nonzero(y_shift != -100, as_tuple=False).squeeze(-1)
        n_valid = int(valid_idx.numel())
        if n_valid == 0:
            return 0.0

        h_det = h_shift.detach().requires_grad_(True)
        total_loss = 0.0
        inv_denom = float(scale) / float(n_valid)
        for s in range(0, n_valid, chunk_size):
            e = min(n_valid, s + chunk_size)
            idx_c = valid_idx[s:e]
            lg = self.logits_from_hidden(h_det[idx_c])
            loss_sum = F.cross_entropy(lg, y_shift[idx_c], reduction="sum")
            total_loss += float(loss_sum.detach().item())
            (loss_sum * inv_denom).backward()
            del lg, loss_sum

        if h_det.grad is not None:
            h_shift.backward(h_det.grad)
        return total_loss / float(n_valid)

    def lora_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def export_ilora(self, out_path: str, name: str = "archivist_qlora") -> str:
        """Export trainable Attention (+ Controller) LoRAs directly to native Metal `ILOR0001` `.ilora`!"""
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
                mod: LoRALinear = getattr(lm, attr)
                if mod.rank > 0:
                    a = mod.lora_a.detach().cpu().to(torch.float16).numpy()
                    b = mod.lora_b.detach().cpu().to(torch.float16).numpy()
                    tensors.append((f"layers.{i}.{ilora_name}.lora_a", a))
                    tensors.append((f"layers.{i}.{ilora_name}.lora_b", b))
            if self.LOOP_START <= i < self.LOOP_END and self.train_ctrl_lora:
                for cname, ilora_c in ctrl_map:
                    for sub in ("down", "gain", "forget"):
                        mod: LoRALinear = getattr(lm, f"ctrl_{cname}_{sub}")
                        if mod.rank > 0:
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
