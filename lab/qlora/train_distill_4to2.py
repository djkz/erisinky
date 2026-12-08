#!/usr/bin/env python3
"""Forward-Pass Loop-Depth KL Distillation (4L -> 2L) on local RTX 4080 (16 GB) -> native Metal `.ilora`.

Uses the EXACT same `InklingVarloopQLoRA` weights on a single 16 GB RTX 4080:
  1. Teacher (`n_pass=4`, frozen base weights, `lora_start=T`): computes exact post-softcap `4L` hidden states
     under `torch.no_grad()`.
  2. Student (`n_pass=2`, trainable rank-8 Attention + Core Loop Controller LoRA): runs at half the loop depth
     (1.7x faster decode on Mac Metal!) with gradient checkpointing.
  3. Zero-bloat chunked KL + optional CE anchor over the full 200,058 vocabulary:
     accumulates exact `dL/dh_student` in 64-token chunks (~50 MiB VRAM!) so we can distill over thousands of
     tokens per step without ever materializing a `[T, 200058]` logits tensor!
  4. Exports a drop-in `17 MiB` `ILOR0001` `.ilora` adapter usable directly under `policy="2L+ws5p+dspark"`.
"""
import argparse
import json
import math
import os
import random
import subprocess
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from inkling_qlora_model import InklingVarloopQLoRA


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
        print("[watchdog] GPU clear; resuming distillation.", flush=True)


def load_jsonl_dataset(path: str, max_len: int):
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            ids = r["input_ids"][:max_len]
            lbs = r.get("labels", ids)[:max_len]
            lora_start = min(int(r.get("lora_start", 0)), len(ids))
            if len(ids) >= 16:
                rows.append((
                    torch.tensor(ids, dtype=torch.long),
                    torch.tensor(lbs, dtype=torch.long),
                    lora_start,
                ))
    return rows


def chunked_kl_ce_backward(
    model: InklingVarloopQLoRA,
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    labels: torch.Tensor,
    distill_all: bool,
    kl_temp: float,
    ce_weight: float,
    scale_factor: float,
    chunk_size: int = 64,
    do_backward: bool = True,
):
    """Exact chunked KL(p_4L || p_2L) + optional CE over 200,058 vocab in ~50 MiB peak VRAM."""
    hs = h_student[:-1]
    ht = h_teacher[:-1].detach()
    y_shift = labels[1:].to(hs.device)
    if distill_all:
        valid = torch.ones_like(y_shift, dtype=torch.bool)
    else:
        valid = y_shift != -100
    idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    M = int(idx.numel())
    if M == 0:
        return 0.0, 0.0

    grad_hs = torch.zeros_like(hs) if do_backward else None
    kl_sum = 0.0
    ce_sum = 0.0
    ce_n = 0

    for s in range(0, M, chunk_size):
        e = min(M, s + chunk_size)
        ci = idx[s:e]
        with torch.no_grad():
            t_logits = model.logits_from_hidden(ht[ci])
            t_probs = F.softmax(t_logits / kl_temp, dim=-1)

        if do_backward:
            h_chunk = hs[ci].detach().requires_grad_(True)
        else:
            h_chunk = hs[ci].detach()

        with torch.set_grad_enabled(do_backward):
            s_logits = model.logits_from_hidden(h_chunk)
            s_logp = F.log_softmax(s_logits / kl_temp, dim=-1)
            kl_c = F.kl_div(s_logp, t_probs, reduction="sum") * (kl_temp * kl_temp)
            loss_c = kl_c / M
            y_c = y_shift[ci]
            has_y = y_c != -100
            if ce_weight > 0.0 and has_y.any():
                ce_c = F.cross_entropy(s_logits[has_y], y_c[has_y], reduction="sum")
                loss_c = (1.0 - ce_weight) * loss_c + ce_weight * (ce_c / M)
                ce_sum += float(ce_c.item())
                ce_n += int(has_y.sum())
            kl_sum += float(kl_c.item())
            if do_backward:
                (loss_c * scale_factor).backward()
                grad_hs[ci] = h_chunk.grad

    if do_backward:
        hs.backward(grad_hs)

    return kl_sum / M, (ce_sum / ce_n if ce_n > 0 else 0.0)


@torch.no_grad()
def evaluate_kl(
    model: InklingVarloopQLoRA,
    val_rows,
    teacher_passes: int,
    student_passes: int,
    distill_all: bool,
    kl_temp: float,
    ce_weight: float,
):
    model.eval()
    tot_kl = 0.0
    tot_ce = 0.0
    for ids, lbs, lstart in val_rows:
        model.n_pass = teacher_passes
        h_t = model.forward_hidden(ids, use_checkpoint=False, lora_start=len(ids))
        model.n_pass = student_passes
        h_s = model.forward_hidden(ids, use_checkpoint=False, lora_start=lstart)
        kl, ce = chunked_kl_ce_backward(
            model, h_s, h_t, lbs, distill_all, kl_temp, ce_weight, scale_factor=1.0, do_backward=False
        )
        tot_kl += kl
        tot_ce += ce
    model.train()
    n = max(1, len(val_rows))
    return tot_kl / n, tot_ce / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="/data/qlora/weights")
    ap.add_argument("--io-safetensors", default="/data/dspark/inkling_io.safetensors")
    ap.add_argument("--train", required=True, help="Tokenized train JSONL")
    ap.add_argument("--val", default="", help="Optional val JSONL")
    ap.add_argument("--out", default="/data/qlora/out/distill_4to2_v1.ilora")
    ap.add_argument("--name", default="distill_4to2_v1")
    ap.add_argument("--teacher-passes", type=int, default=4)
    ap.add_argument("--student-passes", type=int, default=2)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--kl-temp", type=float, default=1.5)
    ap.add_argument("--ce-weight", type=float, default=0.15)
    ap.add_argument("--distill-all", action="store_true", help="Distill on all tokens (not just label != -100)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--eval-every", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pause-vram-mib", type=int, default=2000)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    t0 = time.time()
    print(
        f"[distill] loading InklingVarloopQLoRA (teacher={a.teacher_passes}L -> student={a.student_passes}L, rank={a.rank})...",
        flush=True,
    )
    model = InklingVarloopQLoRA(
        weights_dir=a.weights_dir,
        io_safetensors=a.io_safetensors,
        n_pass=a.student_passes,
        lora_rank=a.rank,
        lora_alpha=a.alpha,
        train_ctrl_lora=True,
        device="cuda",
        core_on_gpu=True,
    )
    params = model.lora_parameters()
    print(
        f"[distill] loaded in {time.time()-t0:.1f}s | trainable={sum(p.numel() for p in params)/1e6:.2f}M params",
        flush=True,
    )

    train_rows = load_jsonl_dataset(a.train, a.max_len)
    val_rows = load_jsonl_dataset(a.val, a.max_len) if a.val else []
    print(f"[distill] train={len(train_rows)} val={len(val_rows)} max_len={a.max_len}", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95))
    total_opt_steps = max(1, (len(train_rows) * a.epochs) // a.grad_accum)
    warmup = max(2, int(0.08 * total_opt_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return a.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_opt_steps - warmup)
        return a.lr * 0.1 + 0.9 * a.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    best_val = float("inf")
    if val_rows:
        vk, vc = evaluate_kl(model, val_rows, a.teacher_passes, a.student_passes, a.distill_all, a.kl_temp, a.ce_weight)
        best_val = vk
        print(f"[eval ep=0] val_kl={vk:.4f} val_ce={vc:.4f}", flush=True)

    opt_step = 0
    for ep in range(1, a.epochs + 1):
        order = list(range(len(train_rows)))
        random.shuffle(order)
        model.train()
        opt.zero_grad(set_to_none=True)
        acc_kl = acc_ce = 0.0
        micro = 0
        for idx_i in order:
            maybe_pause_for_desktop(a.pause_vram_mib)
            ids, lbs, lstart = train_rows[idx_i]

            # 1. Frozen 4L base teacher
            model.n_pass = a.teacher_passes
            with torch.no_grad():
                h_teacher = model.forward_hidden(ids, use_checkpoint=False, lora_start=len(ids))

            # 2. Trainable 2L LoRA student
            model.n_pass = a.student_passes
            h_student = model.forward_hidden(ids, use_checkpoint=True, lora_start=lstart)

            # 3. Exact chunked KL + CE backward
            kl_v, ce_v = chunked_kl_ce_backward(
                model, h_student, h_teacher, lbs, a.distill_all, a.kl_temp, a.ce_weight,
                scale_factor=1.0 / a.grad_accum, do_backward=True,
            )
            acc_kl += kl_v
            acc_ce += ce_v
            micro += 1
            del h_teacher, h_student

            if micro % a.grad_accum == 0:
                lr = lr_at(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"[ep {ep}/{a.epochs} step {opt_step}/{total_opt_steps}] "
                    f"kl={acc_kl/a.grad_accum:.4f} ce={acc_ce/a.grad_accum:.4f} lr={lr:.2e} gnorm={gnorm:.3f} peak={pk:.2f}G",
                    flush=True,
                )
                acc_kl = acc_ce = 0.0
                if val_rows and a.eval_every > 0 and opt_step % a.eval_every == 0:
                    vk, vc = evaluate_kl(
                        model, val_rows, a.teacher_passes, a.student_passes, a.distill_all, a.kl_temp, a.ce_weight
                    )
                    print(f"[eval step={opt_step}] val_kl={vk:.4f} val_ce={vc:.4f} (best={best_val:.4f})", flush=True)
                    if vk < best_val:
                        best_val = vk
                        model.export_ilora(a.out, name=a.name)
                        print(f"[eval step={opt_step}] promoted best -> {a.out}", flush=True)

        if val_rows:
            vk, vc = evaluate_kl(
                model, val_rows, a.teacher_passes, a.student_passes, a.distill_all, a.kl_temp, a.ce_weight
            )
            print(f"[eval ep={ep}] val_kl={vk:.4f} val_ce={vc:.4f} (best={best_val:.4f})", flush=True)
            if vk < best_val:
                best_val = vk
                model.export_ilora(a.out, name=a.name)
                print(f"[eval ep={ep}] promoted best -> {a.out}", flush=True)
        else:
            model.export_ilora(a.out, name=a.name)
            print(f"[ep={ep}] exported -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
