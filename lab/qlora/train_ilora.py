#!/usr/bin/env python3
"""Production local RTX 4080 (16 GB) QLoRA trainer for Inkling 2 Mini (`inkling2_loop` varloop) -> native `.ilora` (ILOR0001).

Features:
  - Graphics-aware RTX 4080 watchdog (`--pause-vram-mib 2000`): pauses cleanly if a game/desktop app grabs VRAM.
  - Masked assistant-only chunked cross-entropy loss over unpadded vocab `200,058`.
  - Input dataset format: JSONL where each line has `{"input_ids": [...], "labels": [...]}` (`-100` on prompt tokens).
  - Warmup + cosine LR schedule, gradient clipping, gradient accumulation, val-loss best `.ilora` promotion.
  - Built-in `--smoke` mode: runs 5 synthetic steps at `--smoke-len` (default 2048), reports exact peak VRAM, s/step,
    loss drop, and exports a verified `smoke.ilora`!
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
        print(f"[watchdog] other GPU VRAM={other} MiB >= {pause_mib} MiB; emptying cache & pausing...", flush=True)
        torch.cuda.empty_cache()
        while other_gpu_vram_mib() >= pause_mib:
            time.sleep(15)
        print("[watchdog] GPU clear; resuming training.", flush=True)


EOS_TOKEN_ID = 200006


def load_jsonl_dataset(path: str, max_len: int, allow_truncate: bool = False):
    rows = []
    with open(path) as f:
        for lno, line in enumerate(f, 1):
            if not line.strip():
                continue
            r = json.loads(line)
            ids = r["input_ids"]
            lbs = r["labels"]
            if len(ids) != len(lbs):
                raise ValueError(f"{path}:{lno}: input_ids ({len(ids)}) != labels ({len(lbs)})")
            if len(ids) > max_len:
                if not allow_truncate:
                    raise ValueError(
                        f"{path}:{lno}: row length {len(ids)} exceeds --max-len {max_len}; "
                        f"refusing to silently truncate away final answers/EOS! "
                        f"(Raise --max-len or rebuild dataset within budget; pass --allow-truncate only for debugging.)"
                    )
                ids = ids[:max_len]
                lbs = lbs[:max_len]
            if not allow_truncate and (not ids or ids[-1] != EOS_TOKEN_ID or lbs[-1] != EOS_TOKEN_ID):
                raise ValueError(
                    f"{path}:{lno}: row does not end with supervised EOS {EOS_TOKEN_ID} "
                    f"(got ids[-1]={ids[-1] if ids else None}, lbs[-1]={lbs[-1] if lbs else None})"
                )
            lora_start = min(int(r.get("lora_start", 0)), len(ids))
            if len(ids) >= 8 and any(x != -100 for x in lbs[1:]):
                rows.append((
                    torch.tensor(ids, dtype=torch.long),
                    torch.tensor(lbs, dtype=torch.long),
                    lora_start,
                ))
    return rows


@torch.no_grad()
def evaluate(model: InklingVarloopQLoRA, val_rows) -> float:
    model.eval()
    tot = 0.0
    for ids, lbs, lstart in val_rows:
        h = model.forward_hidden(ids, use_checkpoint=False, lora_start=lstart)
        loss = model.chunked_ce_loss(h, lbs)
        tot += float(loss.item())
    model.train()
    return tot / max(1, len(val_rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", default="/data/qlora/weights")
    ap.add_argument("--io-safetensors", default="/data/dspark/inkling_io.safetensors")
    ap.add_argument("--train", default="", help="Train JSONL (`input_ids`, `labels`)")
    ap.add_argument("--val", default="", help="Optional val JSONL")
    ap.add_argument("--out", default="/data/qlora/out/archivist_qlora.ilora")
    ap.add_argument("--name", default="archivist_qlora")
    ap.add_argument("--n-pass", type=int, default=4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--no-ctrl-lora", action="store_true")
    ap.add_argument("--no-core-on-gpu", action="store_true", help="Stream core MoE weights from RAM (2.7 GiB static VRAM; needed for >8K rows on 16GB GPU)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-len", type=int, default=11264)
    ap.add_argument("--allow-truncate", action="store_true", help="Debug only: allow slicing rows past --max-len")
    ap.add_argument("--ce-chunk", type=int, default=128, help="Chunk size for O(1)-VRAM chunked CE backward")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=0, help="Evaluate & promote best .ilora every N opt steps (0=end of epoch only)")
    ap.add_argument("--pause-vram-mib", type=int, default=2000)
    ap.add_argument("--smoke", action="store_true", help="Run 5-step synthetic VRAM/speed/loss/export smoke test")
    ap.add_argument("--smoke-len", type=int, default=2048)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)

    t0 = time.time()
    print(f"[train_ilora] loading InklingVarloopQLoRA (n_pass={a.n_pass}, rank={a.rank}, ctrl_lora={not a.no_ctrl_lora})...", flush=True)
    model = InklingVarloopQLoRA(
        weights_dir=a.weights_dir,
        io_safetensors=a.io_safetensors,
        n_pass=a.n_pass,
        lora_rank=a.rank,
        lora_alpha=a.alpha,
        train_ctrl_lora=(not a.no_ctrl_lora),
        device="cuda",
        core_on_gpu=(not a.no_core_on_gpu),
    )
    params = model.lora_parameters()
    n_trainable = sum(p.numel() for p in params)
    alloc_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    res_gib = torch.cuda.memory_reserved() / (1024 ** 3)
    print(
        f"[train_ilora] loaded in {time.time()-t0:.1f}s | trainable={n_trainable/1e6:.2f}M params | "
        f"static VRAM alloc={alloc_gib:.2f} GiB reserved={res_gib:.2f} GiB",
        flush=True,
    )

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay, betas=(0.9, 0.95))

    if a.smoke:
        model.train()
        torch.cuda.reset_peak_memory_stats()
        # Synthetic sequence of length smoke_len with last 256 tokens supervised
        g = torch.Generator().manual_seed(123)
        ids = torch.randint(100, 50000, (a.smoke_len,), generator=g)
        lbs = ids.clone()
        lbs[: a.smoke_len - 256] = -100
        losses = []
        for step in range(1, 6):
            maybe_pause_for_desktop(a.pause_vram_mib)
            ts = time.time()
            opt.zero_grad(set_to_none=True)
            h = model.forward_hidden(ids, use_checkpoint=True, lora_start=a.smoke_len - 256)
            loss_val = model.chunked_ce_loss_backward(h, lbs, scale=1.0, chunk_size=a.ce_chunk)
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            dt = time.time() - ts
            pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
            losses.append(loss_val)
            print(f"[smoke step {step}/5] T={a.smoke_len} loss={loss_val:.4f} gnorm={float(gnorm):.3f} dt={dt:.2f}s peak_alloc={pk:.2f} GiB", flush=True)
        model.export_ilora(a.out, name=a.name)
        mb = os.path.getsize(a.out) / (1024 * 1024)
        print(f"[smoke] exported {a.out} ({mb:.2f} MiB) | loss {losses[0]:.4f} -> {losses[-1]:.4f}", flush=True)
        return

    assert a.train, "Pass --train <jsonl> (or --smoke)"
    train_rows = load_jsonl_dataset(a.train, a.max_len, allow_truncate=a.allow_truncate)
    val_rows = load_jsonl_dataset(a.val, a.max_len, allow_truncate=a.allow_truncate) if a.val else []
    print(f"[train_ilora] loaded train={len(train_rows)} val={len(val_rows)} (max_len={a.max_len})", flush=True)

    steps_per_epoch = max(1, (len(train_rows) + a.grad_accum - 1) // a.grad_accum)
    total_opt_steps = max(1, steps_per_epoch * a.epochs)
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    def get_lr(step_i: int) -> float:
        if step_i < warmup_steps:
            return a.lr * (step_i + 1) / warmup_steps
        prog = (step_i - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return a.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    best_val = float("inf")
    if val_rows:
        best_val = evaluate(model, val_rows)
        print(f"[eval ep=0] val_loss={best_val:.4f}", flush=True)

    opt_step = 0
    model.train()
    for ep in range(1, a.epochs + 1):
        idxs = list(range(len(train_rows)))
        random.shuffle(idxs)
        opt.zero_grad(set_to_none=True)
        acc_loss = 0.0
        acc_cnt = 0
        t_ep = time.time()

        n_train = len(idxs)
        for k, idx in enumerate(idxs):
            maybe_pause_for_desktop(a.pause_vram_mib)
            ids, lbs, lstart = train_rows[idx]
            # Exact window size for the current accumulation group (prevents underweighting the final partial window!)
            win_start = (k // a.grad_accum) * a.grad_accum
            win_size = min(a.grad_accum, n_train - win_start)
            # Never pin host RAM with save_on_cpu(pin_memory=True); long >6K rows use bf16 GPU checkpointing inside forward_hidden.
            h = model.forward_hidden(ids, use_checkpoint=True, lora_start=lstart)
            loss_val = model.chunked_ce_loss_backward(h, lbs, scale=1.0 / win_size, chunk_size=a.ce_chunk)
            del h
            acc_loss += loss_val
            acc_cnt += 1

            if acc_cnt == win_size or (k + 1) == n_train:
                lr_now = get_lr(opt_step)
                for pg in opt.param_groups:
                    pg["lr"] = lr_now
                gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                pk = torch.cuda.max_memory_allocated() / (1024 ** 3)
                print(
                    f"[ep {ep}/{a.epochs} step {opt_step}/{total_opt_steps}] "
                    f"loss={acc_loss/acc_cnt:.4f} lr={lr_now:.2e} gnorm={float(gnorm):.3f} peak={pk:.2f}G",
                    flush=True,
                )
                acc_loss = 0.0
                acc_cnt = 0

                if a.eval_every > 0 and val_rows and (opt_step % a.eval_every == 0):
                    vl = evaluate(model, val_rows)
                    print(f"[eval step={opt_step}] val_loss={vl:.4f} (best={best_val:.4f})", flush=True)
                    if vl < best_val:
                        best_val = vl
                        model.export_ilora(a.out, name=a.name)
                        print(f"  -> promoted best .ilora to {a.out}", flush=True)

        if val_rows:
            vl = evaluate(model, val_rows)
            print(f"[eval ep={ep}] val_loss={vl:.4f} (best={best_val:.4f}) ep_time={time.time()-t_ep:.1f}s", flush=True)
            if vl < best_val:
                best_val = vl
                model.export_ilora(a.out, name=a.name)
                print(f"  -> promoted best .ilora to {a.out}", flush=True)
        else:
            model.export_ilora(a.out, name=a.name)
            print(f"[ep {ep}] exported {a.out} in {time.time()-t_ep:.1f}s", flush=True)


if __name__ == "__main__":
    main()
