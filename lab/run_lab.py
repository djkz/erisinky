#!/usr/bin/env python3
"""Composable POC experiment runner for exp-lab (Mac M5 Max + Linux RTX 4080 `rig`).

Experiments:
  baseline  : Exp 0  - 4L+ws5p+LoopCD with stock varloop-mtp.safetensors on Holdout (6 tasks)
  parity    : Exp 0b - 1-sequence Metal (--dump-draft --dspark-bf16) vs PyTorch DSpark parity check on rig
  dspark_ft : Exp 1  - Harvest Train (6) + Holdout (6) shards -> train DSpark on rig -> re-eval Holdout (6)
  span5l    : Exp 2  - Compare 4L vs 5L (and custom --alt-policy) on Holdout (6)
  ride      : Exp 3  - Multi-stream ride-along (`bench-ride`) with stock vs tuned DSpark on Holdout (6)
  combo     : Exp 4  - Stacked best policy + tuned DSpark + ride-along -> render lab/results/scoreboard.md

Safety: pass `--dry-run` to inspect every command without touching the Mac GPU or `rig`.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAB = os.path.join(ROOT, "lab")
RES = os.path.join(LAB, "results")

DEFAULT_MODEL = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DEFAULT_MTP = "/Users/tima/erisinky/models/varloop-mtp.safetensors"
TUNED_MTP = os.path.join(RES, "varloop-mtp-poc.safetensors")
DEFAULT_POLICY = "4L+ws5p+loopcd:0.25+dspark"


def run_cmd(cmd: list[str], dry_run: bool, capture: bool = False) -> str:
    pretty = " ".join(cmd)
    print(f"\n$ {pretty}", flush=True)
    if dry_run:
        return ""
    if capture:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
        print(out, flush=True)
        return out
    subprocess.check_call(cmd)
    return ""


def parse_harvest_metrics(output: str) -> dict:
    # Matches: [i] prompt X tok, gen Y tok in S steps (R tok/step), M ms; ...
    pat = re.compile(r"\[(\d+)\] prompt (\d+) tok, gen (\d+) tok in (\d+) steps \(([0-9.]+) tok/step\), ([0-9.]+) ms")
    rows = []
    for m in pat.finditer(output):
        gen_tok = int(m.group(3))
        steps = int(m.group(4))
        ms = float(m.group(6))
        rows.append({
            "idx": int(m.group(1)),
            "prompt_tok": int(m.group(2)),
            "gen_tok": gen_tok,
            "steps": steps,
            "tok_per_step": float(m.group(5)),
            "ms": ms,
            "tok_per_s": gen_tok / (ms / 1000.0) if ms > 0 else 0.0,
        })
    if not rows:
        return {"rows": [], "mean_tok_per_step": 0.0, "mean_tok_per_s": 0.0}
    tot_tok = sum(r["gen_tok"] for r in rows)
    tot_steps = sum(r["steps"] for r in rows)
    tot_ms = sum(r["ms"] for r in rows)
    return {
        "rows": rows,
        "mean_tok_per_step": tot_tok / max(1, tot_steps),
        "mean_tok_per_s": tot_tok / max(1e-6, tot_ms / 1000.0),
    }


def save_metric(name: str, data: dict):
    os.makedirs(RES, exist_ok=True)
    p = os.path.join(RES, "metrics.json")
    cur = json.load(open(p)) if os.path.exists(p) else {}
    cur[name] = {**data, "updated_at": datetime.now().isoformat(timespec="seconds")}
    with open(p, "w") as f:
        json.dump(cur, f, indent=2)


def render_scoreboard():
    p = os.path.join(RES, "metrics.json")
    if not os.path.exists(p):
        return
    cur = json.load(open(p))
    lines = [
        "# exp-lab POC Scoreboard (6 Train / 6 Holdout)",
        "",
        "| Experiment | Policy | Drafter | Mean tok/step | Mean tok/s | Notes |",
        "|---|---|---|---:|---:|---|",
    ]
    for name, d in cur.items():
        lines.append(
            f"| `{name}` | `{d.get('policy', '-')}` | `{os.path.basename(d.get('dspark', '-'))}` | "
            f"{d.get('mean_tok_per_step', 0.0):.2f} | {d.get('mean_tok_per_s', 0.0):.1f} | {d.get('notes', '')} |"
        )
    out = os.path.join(RES, "scoreboard.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True, choices=["baseline", "parity", "dspark_ft", "span5l", "ride", "combo", "all"])
    ap.add_argument("--bin", default=os.path.join(ROOT, "target/release/inkling"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--dspark", default=DEFAULT_MTP)
    ap.add_argument("--policy", default=DEFAULT_POLICY)
    ap.add_argument("--alt-policy", default="5L+ws5p+loopcd:0.25+dspark")
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--spec-k", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    exps = ["parity", "baseline", "dspark_ft", "span5l", "ride", "combo"] if a.exp == "all" else [a.exp]
    train_p = os.path.join(LAB, "train_prompts.txt")
    hold_p = os.path.join(LAB, "holdout_prompts.txt")

    for ex in exps:
        print(f"\n==================== EXP: {ex} ====================")
        if ex == "parity":
            one_p = os.path.join(RES, "parity_prompt.txt")
            if not a.dry_run:
                os.makedirs(os.path.join(RES, "parity_shards"), exist_ok=True)
                first_line = open(train_p).readline()
                open(one_p, "w").write(first_line)
            run_cmd([
                a.bin, "harvest-dspark", "-m", a.model,
                "--dspark", a.dspark, "--policy", a.policy,
                "--prompts", one_p, "-n", "128", "--spec-k", str(a.spec_k),
                "--harvest-k", "4", "--stride", "2", "--dump-draft", "--dspark-bf16", "--check",
                "--out", os.path.join(RES, "parity_shards"),
            ], a.dry_run)
            run_cmd(["ssh", "rig", "mkdir -p /data/shards/poc_parity"], a.dry_run)
            run_cmd([
                "scp",
                os.path.join(LAB, "check_dspark_parity.py"),
                "rig:/data/dspark/check_dspark_parity.py",
            ], a.dry_run)
            run_cmd([
                "scp",
                os.path.join(RES, "parity_shards/shard_00000.safetensors"),
                os.path.join(RES, "parity_shards/shard_00000.draft.safetensors"),
                "rig:/data/shards/poc_parity/",
            ], a.dry_run)
            run_cmd([
                "ssh", "rig",
                "/data/ml/.venv/bin/python /data/dspark/check_dspark_parity.py "
                "/data/shards/poc_parity/shard_00000.safetensors "
                "/data/shards/poc_parity/shard_00000.draft.safetensors",
            ], a.dry_run)

        elif ex == "baseline":
            out_dir = os.path.join(RES, "shards_holdout_base")
            if not a.dry_run:
                os.makedirs(out_dir, exist_ok=True)
            out = run_cmd([
                a.bin, "harvest-dspark", "-m", a.model,
                "--dspark", a.dspark, "--policy", a.policy,
                "--prompts", hold_p, "-n", str(a.max_new), "--spec-k", str(a.spec_k),
                "--harvest-k", "4", "--stride", "2", "--out", out_dir,
            ], a.dry_run, capture=True)
            if not a.dry_run:
                m = parse_harvest_metrics(out)
                save_metric("exp0_baseline", {**m, "policy": a.policy, "dspark": a.dspark, "notes": "stock DSpark on 6 holdout"})

        elif ex == "dspark_ft":
            tr_dir = os.path.join(RES, "shards_train")
            va_dir = os.path.join(RES, "shards_val")
            if not a.dry_run:
                for d in (tr_dir, va_dir):
                    os.makedirs(d, exist_ok=True)
            run_cmd([
                a.bin, "harvest-dspark", "-m", a.model,
                "--dspark", a.dspark, "--policy", a.policy,
                "--prompts", train_p, "-n", str(a.max_new), "--spec-k", str(a.spec_k),
                "--harvest-k", "4", "--stride", "1", "--out", tr_dir,
            ], a.dry_run)
            run_cmd([
                a.bin, "harvest-dspark", "-m", a.model,
                "--dspark", a.dspark, "--policy", a.policy,
                "--prompts", hold_p, "-n", str(a.max_new), "--spec-k", str(a.spec_k),
                "--harvest-k", "4", "--stride", "2", "--out", va_dir,
            ], a.dry_run)
            run_cmd([
                "ssh", "rig",
                "rm -rf /data/shards/poc && mkdir -p /data/shards/poc/st_train /data/shards/poc/st_val /data/shards/poc/train /data/shards/poc/val",
            ], a.dry_run)
            run_cmd([
                "bash", "-c",
                f"scp {tr_dir}/shard_*.safetensors rig:/data/shards/poc/st_train/ && "
                f"scp {va_dir}/shard_*.safetensors rig:/data/shards/poc/st_val/",
            ], a.dry_run)
            run_cmd([
                "ssh", "rig",
                "/data/ml/.venv/bin/python /data/dspark/dspark_st2pt.py /data/shards/poc/st_train --out /data/shards/poc/train --logits-fp16 && "
                "/data/ml/.venv/bin/python /data/dspark/dspark_st2pt.py /data/shards/poc/st_val --out /data/shards/poc/val --logits-fp16",
            ], a.dry_run)
            run_cmd([
                "ssh", "rig",
                f"/data/ml/.venv/bin/python /data/dspark/train_dspark.py "
                f"--mtp /data/dspark/varloop-mtp.safetensors "
                f"--io /data/dspark/inkling_io.safetensors "
                f"--shards-dir /data/shards/poc/train "
                f"--val-shard /data/shards/poc/val "
                f"--out /data/dspark/varloop-mtp-poc.safetensors "
                f"--k 4 --batch-anchors 32 --lr {a.lr} --epochs {a.epochs} --pause-vram-mib 2000",
            ], a.dry_run)
            run_cmd(["scp", "rig:/data/dspark/varloop-mtp-poc.safetensors", TUNED_MTP], a.dry_run)
            eval_dir = os.path.join(RES, "shards_holdout_tuned")
            if not a.dry_run:
                os.makedirs(eval_dir, exist_ok=True)
            out = run_cmd([
                a.bin, "harvest-dspark", "-m", a.model,
                "--dspark", TUNED_MTP, "--policy", a.policy,
                "--prompts", hold_p, "-n", str(a.max_new), "--spec-k", str(a.spec_k),
                "--harvest-k", "4", "--stride", "4", "--check", "--out", eval_dir,
            ], a.dry_run, capture=True)
            if not a.dry_run:
                m = parse_harvest_metrics(out)
                save_metric("exp1_dspark_ft", {**m, "policy": a.policy, "dspark": TUNED_MTP, "notes": "POC DSpark tuned on 6 train, eval on 6 holdout"})

        elif ex == "span5l":
            out_dir = os.path.join(RES, "shards_holdout_5l")
            if not a.dry_run:
                os.makedirs(out_dir, exist_ok=True)
            out = run_cmd([
                a.bin, "harvest-dspark", "-m", a.model,
                "--dspark", a.dspark, "--policy", a.alt_policy,
                "--prompts", hold_p, "-n", str(a.max_new), "--spec-k", str(a.spec_k),
                "--harvest-k", "4", "--stride", "4", "--out", out_dir,
            ], a.dry_run, capture=True)
            if not a.dry_run:
                m = parse_harvest_metrics(out)
                save_metric("exp2_alt_depth", {**m, "policy": a.alt_policy, "dspark": a.dspark, "notes": "alt depth policy on 6 holdout"})

        elif ex == "ride":
            for tag, mtp in [("exp3_ride_base", a.dspark), ("exp3_ride_tuned", TUNED_MTP)]:
                if tag == "exp3_ride_tuned" and not a.dry_run and not os.path.exists(TUNED_MTP):
                    print(f"Skipping {tag} ({TUNED_MTP} not built yet)")
                    continue
                run_cmd([
                    a.bin, "bench-ride", "-m", a.model,
                    "--dspark", mtp, "--policy", a.policy,
                    "--prompts", hold_p, "-n", "128", "--spec-k", str(a.spec_k),
                ], a.dry_run)

        elif ex == "combo":
            mtp = TUNED_MTP if (a.dry_run or os.path.exists(TUNED_MTP)) else a.dspark
            out_dir = os.path.join(RES, "shards_holdout_combo")
            if not a.dry_run:
                os.makedirs(out_dir, exist_ok=True)
            out = run_cmd([
                a.bin, "harvest-dspark", "-m", a.model,
                "--dspark", mtp, "--policy", a.alt_policy,
                "--prompts", hold_p, "-n", str(a.max_new), "--spec-k", str(a.spec_k),
                "--harvest-k", "4", "--stride", "4", "--out", out_dir,
            ], a.dry_run, capture=True)
            if not a.dry_run:
                m = parse_harvest_metrics(out)
                save_metric("exp4_combo", {**m, "policy": a.alt_policy, "dspark": mtp, "notes": "alt policy + tuned DSpark"})

    if not a.dry_run:
        render_scoreboard()


if __name__ == "__main__":
    main()
