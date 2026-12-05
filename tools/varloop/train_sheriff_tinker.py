#!/usr/bin/env python3
"""Train `sheriff_v1.ilora` on Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, rank=8):

  Stage 0 — Held-Out Base Evaluation (64 val items: 40 routing + 24 cold adversarial reviews)
  Stage 1 — Supervised Warm-Start (256 strictly-disjoint train items x 2 epochs)
  Stage 2 — On-Policy GRPO RL (12 steps x 12 items x 4 rollouts) optimizing:
      * 4-Tier Meta-Routing (`T0..T3` exact tier + oracle_lenses F1 + anti-over-allocation penalty)
      * Cold Adversarial Diff Review (`STATUS: RED/GREEN` + heavy `-0.8` false-positive anxiety penalty
        on GREEN diffs + bug localization recall + strict `<=160`-word KV collapse!)
  Stage 3 — Held-Out Post-SFT & Post-GRPO Evaluation + `.ilora` export for `:8787` AdapterPool.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import math
import random
import re
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

sys.path.insert(0, "/Users/tima/erisinky/tinker-first-session")

import tinker
from tinker import types
from tinker_cookbook import completers, renderers, tokenizer_utils, weights
from tinker_cookbook.renderers.base import Message, TrainOnWhat
from tinker_cookbook.rl.data_processing import (
    assemble_training_data,
    compute_advantages,
    remove_constant_reward_groups,
)
from tinker_cookbook.rl.rollouts import do_group_rollout
from tinker_cookbook.rl.types import Env, EnvGroupBuilder, Observation, StepResult, StopCondition
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from export_ilora import convert_tinker_adapter

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
TRAIN_JSON = REPO_ROOT / "runs/sheriff_v1/datasets/sheriff_train.json"
VAL_JSON = REPO_ROOT / "runs/sheriff_v1/datasets/sheriff_val.json"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

ROUTER_SYSTEM = (
    "You are the Meta-Sheriff router. Classify the user request into ONE of 4 scaling tiers:\n"
    "- T0 (chat_direct): casual chat, short Q&A, quick explanation, memory lookup, or trivial 1-line edit. No extra agents.\n"
    "- T1 (math_single_plus_review): olympiad/competition math, algorithmic puzzle, single-file competitive code. Single dyn_x thread.\n"
    "- T2 (swe_builder_oracle): standard 1-3 file software bugfix/feature in a repository. Calm Builder + Mechanical Oracle + 1 Sheriff sign-off.\n"
    "- T3 (swe_full_sheriff_swarm): hard multi-file systems/concurrency/protocol/security/performance engineering task. Full Sheriff + Oracle v2 + 2 review rounds.\n\n"
    "Reply with ONLY compact JSON:\n"
    '{"tier":"T0|T1|T2|T3","oracle_lenses":["coverage","mutation","concurrency","wire_fuzz","perf","security"],"reason":"<=12 words"}'
)

REVIEW_SYSTEM = (
    "You are the Cold Sheriff Reviewer. You have a FRESH context with ZERO sunk-cost bias.\n"
    "Audit the Builder's diff against the Task Specification, Repo Conventions, and Mechanical Oracle report.\n"
    "Reply with ONLY a compact collapsed ledger (<= 160 words):\n"
    "STATUS: GREEN   (if zero concrete bugs/gaps remain)\n"
    "OR:\n"
    "STATUS: RED\n"
    "CHECKED: <1-line summary of what already looks solid>\n"
    "1. [RED] <exact file:line or missing clause> -> <exact surgical fix>"
)


def _remove_mask(datum: tinker.Datum) -> tinker.Datum:
    return dataclasses.replace(
        datum,
        loss_fn_inputs={k: v for k, v in datum.loss_fn_inputs.items() if k != "mask"},
    )


def format_item_messages(item: dict[str, Any], include_gold: bool = False) -> list[Message]:
    if item["kind"] == "route":
        sys_txt = ROUTER_SYSTEM
        usr_txt = f"has_workspace={item['has_workspace']}\nREQUEST:\n{item['prompt']}"
        gold_txt = item["gold_json"]
    else:
        sys_txt = REVIEW_SYSTEM
        prev = f"\n=== PREVIOUS COLLAPSED LEDGER ===\n{item['prev_ledger']}\n" if item.get("prev_ledger") else ""
        conv = f"\n=== REPO CONVENTIONS ===\n{item['repo_conventions']}\n" if item.get("repo_conventions") else ""
        usr_txt = (
            f"Lenses: {', '.join(item.get('lenses', []))}{prev}{conv}\n"
            f"=== TASK SPECIFICATION ===\n{item['instruction']}\n\n"
            f"=== BUILDER DIFF ===\n{item['diff']}\n\n"
            f"=== MECHANICAL ORACLE REPORT ===\n{item['oracle_report']}"
        )
        gold_txt = item["gold_ledger"]

    msgs: list[Message] = [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": usr_txt},
    ]
    if include_gold:
        msgs.append({"role": "assistant", "content": gold_txt})
    return msgs


def _strip_thought(text: str) -> str:
    # Remove any leaked thought blocks if renderer keeps them in text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"<\|content_thought\|>.*?<\|content_text\|>", "", text, flags=re.DOTALL)
    return text.strip()


def score_response(item: dict[str, Any], raw_text: str) -> tuple[float, dict[str, float]]:
    text = _strip_thought(raw_text)
    words = len(text.split())

    if item["kind"] == "route":
        gold_tier = item["gold_tier"]
        gold_lenses = set(item.get("gold_lenses", []))
        m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if not m:
            return -0.5, {"route_acc": 0.0, "lens_f1": 0.0, "json_ok": 0.0, "words": float(words)}
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return -0.4, {"route_acc": 0.0, "lens_f1": 0.0, "json_ok": 0.0, "words": float(words)}

        pred_tier = str(obj.get("tier", "")).upper().strip()
        pred_lenses = {str(x).strip().lower() for x in obj.get("oracle_lenses", []) if isinstance(x, str)}

        exact = 1.0 if pred_tier == gold_tier else 0.0
        # Penalize over-allocating T0/T1 into heavy SWE swarms!
        over_alloc = 1.0 if (gold_tier in ("T0", "T1") and pred_tier in ("T2", "T3")) else 0.0

        if not gold_lenses and not pred_lenses:
            f1 = 1.0
        elif not gold_lenses or not pred_lenses:
            f1 = 0.0
        else:
            inter = len(gold_lenses & pred_lenses)
            f1 = (2.0 * inter) / (len(gold_lenses) + len(pred_lenses))

        compact = 1.0 if words <= 45 else max(0.0, 1.0 - (words - 45) / 80.0)
        reward = 1.0 * exact - 0.5 * over_alloc + 0.35 * f1 + 0.15 * compact
        return reward, {
            "route_acc": exact,
            "over_alloc": over_alloc,
            "lens_f1": f1,
            "json_ok": 1.0,
            "words": float(words),
        }

    # Cold Adversarial Diff Review
    gold_status = item["gold_status"]
    pred_green = bool(re.search(r"STATUS\s*:\s*GREEN", text, re.IGNORECASE))
    pred_red = bool(re.search(r"STATUS\s*:\s*RED", text, re.IGNORECASE))
    if pred_green and not pred_red:
        pred_status = "GREEN"
    elif pred_red and not pred_green:
        pred_status = "RED"
    else:
        pred_status = "NONE"

    status_ok = 1.0 if pred_status == gold_status else 0.0
    false_pos = 1.0 if (gold_status == "GREEN" and pred_status != "GREEN") else 0.0
    compact = 1.0 if words <= 140 else max(0.0, 1.0 - (words - 140) / 140.0)

    loc_recall = 1.0
    if gold_status == "RED":
        kws = item.get("expected_keywords", [])
        low = text.lower()
        hits = sum(1 for k in kws if k.lower() in low)
        loc_recall = hits / max(len(kws), 1)
        has_numbered = 1.0 if re.search(r"^\s*1\.\s*", text, re.MULTILINE) else 0.0
        reward = 0.9 * status_ok + 0.7 * loc_recall + 0.2 * compact + 0.1 * has_numbered
    else:
        # Strict anti-anxiety reward: GREEN diffs MUST sign off GREEN without nagging!
        reward = 1.2 * status_ok - 0.8 * false_pos + 0.3 * compact

    return reward, {
        "rev_acc": status_ok,
        "rev_fp": false_pos if gold_status == "GREEN" else -1.0,
        "rev_loc": loc_recall if gold_status == "RED" else -1.0,
        "compact": compact,
        "words": float(words),
    }


class SheriffSingleTurnEnv(Env):
    def __init__(self, renderer: Any, item: dict[str, Any]):
        self.renderer = renderer
        self.item = item

    async def initial_observation(self) -> tuple[Observation, StopCondition]:
        msgs = format_item_messages(self.item, include_gold=False)
        obs = self.renderer.build_generation_prompt(msgs)
        return obs, self.renderer.get_stop_sequences()

    async def step(self, action: Any, *, extra: Any = None) -> StepResult:
        del extra
        parsed_msg, _ = self.renderer.parse_response(action)
        content = parsed_msg.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict) and p.get("type") == "text":
                    parts.append(str(p.get("text", "")))
            raw_text = "\n".join(parts)
        else:
            raw_text = str(content)
        reward, metrics = score_response(self.item, raw_text)
        return StepResult(
            reward=reward,
            episode_done=True,
            next_observation=tinker.ModelInput.empty(),
            next_stop_condition=self.renderer.get_stop_sequences(),
            metrics=metrics,
        )


class SheriffGroupBuilder(EnvGroupBuilder):
    def __init__(self, renderer: Any, item: dict[str, Any], group_size: int):
        self.renderer = renderer
        self.item = item
        self.group_size = group_size

    async def make_envs(self) -> Sequence[Env]:
        return [SheriffSingleTurnEnv(self.renderer, self.item) for _ in range(self.group_size)]

    def logging_tags(self) -> list[str]:
        return [str(self.item.get("id", "unknown")), str(self.item.get("kind", "unknown"))]


def summarize_eval(groups: list[Any]) -> dict[str, float]:
    rewards, r_acc, r_over, r_f1, v_acc, v_fp, v_loc, words = [], [], [], [], [], [], [], []
    for g in groups:
        for traj, tot_r in zip(g.trajectories_G, g.get_total_rewards()):
            rewards.append(float(tot_r))
            m = traj.transitions[-1].metrics if traj.transitions else {}
            if "route_acc" in m:
                r_acc.append(m["route_acc"])
                r_over.append(m.get("over_alloc", 0.0))
                r_f1.append(m.get("lens_f1", 0.0))
            if "rev_acc" in m:
                v_acc.append(m["rev_acc"])
                if m.get("rev_fp", -1.0) >= 0.0:
                    v_fp.append(m["rev_fp"])
                if m.get("rev_loc", -1.0) >= 0.0:
                    v_loc.append(m["rev_loc"])
            if "words" in m:
                words.append(m["words"])

    def _m(xs): return round(statistics.mean(xs), 4) if xs else 0.0
    return {
        "n": float(len(rewards)),
        "mean_reward": _m(rewards),
        "route_acc": _m(r_acc),
        "route_over_alloc": _m(r_over),
        "lens_f1": _m(r_f1),
        "rev_acc": _m(v_acc),
        "rev_green_fp": _m(v_fp),
        "rev_red_loc": _m(v_loc),
        "mean_words": _m(words),
    }


async def evaluate_val(
    tc: tinker.TrainingClient,
    renderer: Any,
    val_items: list[dict[str, Any]],
    tag: str,
    max_tokens: int,
) -> dict[str, float]:
    sampler = await tc.save_weights_and_get_sampling_client(name=tag)
    policy = completers.TinkerTokenCompleter(sampler, max_tokens=max_tokens, temperature=0.0, context_window=65536)
    builders = [SheriffGroupBuilder(renderer, it, group_size=1) for it in val_items]
    t0 = time.perf_counter()
    res = await asyncio.gather(*[do_group_rollout(b, policy) for b in builders], return_exceptions=True)
    errs = [r for r in res if isinstance(r, Exception)]
    if errs:
        print(f"  [VAL {tag} WARN] {len(errs)}/{len(res)} rollout errors; first: {type(errs[0]).__name__}: {errs[0]}", flush=True)
    groups = [r for r in res if not isinstance(r, Exception)]
    st = summarize_eval(groups)
    print(
        f"  [VAL {tag}] R={st['mean_reward']:+.3f} | route={st['route_acc']*100:.1f}% (over={st['route_over_alloc']*100:.1f}%, lensF1={st['lens_f1']:.2f}) | "
        f"rev={st['rev_acc']*100:.1f}% (greenFP={st['rev_green_fp']*100:.1f}%, redLoc={st['rev_red_loc']:.2f}) | "
        f"words={st['mean_words']:.1f} | {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return st


async def export_checkpoint(tc: tinker.TrainingClient, run_dir: Path, tag: str) -> Path:
    ckpt_dir = run_dir / f"ckpt_{tag}"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    export = await tc.save_weights_external(tag, ttl_seconds=86400)
    print(f"  [export] downloading {export.path} -> {ckpt_dir}", flush=True)
    await asyncio.to_thread(weights.download, tinker_path=export.path, output_dir=str(ckpt_dir))
    ilora_path = ckpt_dir / f"{tag}.ilora"
    await asyncio.to_thread(convert_tinker_adapter, ckpt_dir, ilora_path, tag)
    return ilora_path


async def run_training(args: argparse.Namespace) -> None:
    run_dir = REPO_ROOT / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = run_dir / "metrics.jsonl"

    train_items = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))["items"]
    val_items = json.loads(VAL_JSON.read_text(encoding="utf-8"))["items"]
    rng = random.Random(args.seed)

    tk = tokenizer_utils.get_tokenizer("thinkingmachines/Inkling-2-Mini")
    renderer = renderers.get_renderer("tml_v0", tk, model_name=args.model)
    if hasattr(renderer, "_renderer_for_effort"):
        renderer._tml_renderer = renderer._renderer_for_effort(args.effort)

    sc = tinker.ServiceClient()
    t0 = time.perf_counter()
    tc = await sc.create_lora_training_client(
        base_model=args.model,
        rank=args.rank,
        seed=args.seed,
        train_mlp=True,
        train_attn=True,
        train_unembed=False,
    )
    print(f"[init] Tinker LoRA ready in {time.perf_counter() - t0:.1f}s (model={args.model}, r={args.rank}, effort={args.effort})", flush=True)

    # Stage 0: Base Val
    base_val = await evaluate_val(tc, renderer, val_items, f"{args.run_name}-base", args.max_gen_tokens)
    with metrics_file.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps({"stage": "val_base", **base_val}) + "\n")

    # Stage 1: SFT Warm-Start
    sft_datums: list[tinker.Datum] = []
    for it in train_items:
        msgs = format_item_messages(it, include_gold=True)
        mi, w = renderer.build_supervised_example(msgs, train_on_what=TrainOnWhat.ALL_ASSISTANT_MESSAGES)
        if int((w > 0).sum().item()) > 0:
            sft_datums.append(datum_from_model_input_weights(mi, w))

    print(f"\n=== STAGE 1 SFT: {len(sft_datums)} datums x {args.sft_epochs} epochs (bs={args.sft_batch_size}) ===", flush=True)
    step = 0
    total_sft = args.sft_epochs * math.ceil(len(sft_datums) / args.sft_batch_size)
    for ep in range(1, args.sft_epochs + 1):
        rng.shuffle(sft_datums)
        for i in range(0, len(sft_datums), args.sft_batch_size):
            step += 1
            batch = sft_datums[i : i + args.sft_batch_size]
            frac = (step - 1) / max(total_sft - 1, 1)
            lr = args.sft_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            t_s = time.perf_counter()
            fb = await tc.forward_backward(batch, "cross_entropy")
            await tc.optim_step(types.AdamParams(learning_rate=lr, grad_clip_norm=1.0))
            loss_sum = float((getattr(fb, "metrics", {}) or {}).get("loss:sum", 0.0))
            print(f"  [SFT ep {ep}/{args.sft_epochs} step {step:2d}/{total_sft}] bs={len(batch)} loss={loss_sum:.1f} lr={lr:.1e} ({time.perf_counter()-t_s:.1f}s)", flush=True)

    sft_val = await evaluate_val(tc, renderer, val_items, f"{args.run_name}-sft", args.max_gen_tokens)
    with metrics_file.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps({"stage": "val_sft", **sft_val}) + "\n")
    sft_ilora = await export_checkpoint(tc, run_dir, f"{args.run_name}_sft")
    print(f"  [SFT EXPORTED] {sft_ilora}", flush=True)

    # Stage 2: On-Policy GRPO RL
    print(f"\n=== STAGE 2 GRPO RL: {args.rl_steps} steps x {args.rl_batch_size} items x {args.rl_group_size} rollouts ===", flush=True)
    pool = list(train_items)
    rng.shuffle(pool)
    idx = 0
    best_val_r = sft_val["mean_reward"]
    best_ilora = sft_ilora

    for rl_step in range(1, args.rl_steps + 1):
        batch_items = []
        for _ in range(args.rl_batch_size):
            if idx >= len(pool):
                rng.shuffle(pool)
                idx = 0
            batch_items.append(pool[idx])
            idx += 1

        sampler = await tc.save_weights_and_get_sampling_client(name=f"{args.run_name}-rl-s{rl_step:02d}")
        policy = completers.TinkerTokenCompleter(sampler, max_tokens=args.max_gen_tokens, temperature=0.8, context_window=65536)
        builders = [SheriffGroupBuilder(renderer, it, group_size=args.rl_group_size) for it in batch_items]

        t_r = time.perf_counter()
        raw_res = await asyncio.gather(*[do_group_rollout(b, policy) for b in builders], return_exceptions=True)
        roll_s = time.perf_counter() - t_r
        errs = [r for r in raw_res if isinstance(r, Exception)]
        if errs:
            print(f"  [RL {rl_step:2d} WARN] {len(errs)}/{len(raw_res)} rollout errors; first: {type(errs[0]).__name__}: {errs[0]}", flush=True)
        groups = [r for r in raw_res if not isinstance(r, Exception)]
        st = summarize_eval(groups)
        kept = remove_constant_reward_groups(groups)

        tr_s = 0.0
        if kept:
            t_tr = time.perf_counter()
            advs = compute_advantages(kept)
            datums, _ = assemble_training_data(kept, advs)
            if datums:
                frac = (rl_step - 1) / max(args.rl_steps - 1, 1)
                lr = args.rl_lr * (0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                await tc.forward_backward([_remove_mask(d) for d in datums], "importance_sampling")
                await tc.optim_step(types.AdamParams(learning_rate=lr, grad_clip_norm=1.0))
            tr_s = time.perf_counter() - t_tr

        print(
            f"  [RL {rl_step:2d}/{args.rl_steps}] R={st['mean_reward']:+.3f} | route={st['route_acc']*100:.0f}% | "
            f"rev={st['rev_acc']*100:.0f}% (fp={st['rev_green_fp']*100:.0f}%, loc={st['rev_red_loc']:.2f}) | "
            f"kept={len(kept)}/{len(groups)} | roll={roll_s:.1f}s tr={tr_s:.1f}s",
            flush=True,
        )
        with metrics_file.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"stage": "rl", "step": rl_step, "kept": len(kept), **st}) + "\n")

        if rl_step % 4 == 0 or rl_step == args.rl_steps:
            val_st = await evaluate_val(tc, renderer, val_items, f"{args.run_name}-val-s{rl_step:02d}", args.max_gen_tokens)
            with metrics_file.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps({"stage": f"val_rl_s{rl_step:02d}", **val_st}) + "\n")
            if val_st["mean_reward"] >= best_val_r:
                best_val_r = val_st["mean_reward"]
                best_ilora = await export_checkpoint(tc, run_dir, f"{args.run_name}_best_s{rl_step:02d}")
                print(f"  [NEW BEST VAL R={best_val_r:+.3f}] exported {best_ilora}", flush=True)

    final_ilora = await export_checkpoint(tc, run_dir, f"{args.run_name}_final")
    print(f"\n[DONE] sheriff_v1 best={best_ilora} | final={final_ilora}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", default="sheriff_v1")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--effort", type=float, default=0.15)
    ap.add_argument("--max-gen-tokens", type=int, default=384)
    ap.add_argument("--sft-epochs", type=int, default=2)
    ap.add_argument("--sft-batch-size", type=int, default=16)
    ap.add_argument("--sft-lr", type=float, default=1.2e-4)
    ap.add_argument("--rl-steps", type=int, default=12)
    ap.add_argument("--rl-batch-size", type=int, default=16)
    ap.add_argument("--rl-group-size", type=int, default=4)
    ap.add_argument("--rl-lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(run_training(args))


if __name__ == "__main__":
    main()
