#!/usr/bin/env python3
"""Negative-Calibration & Zero-Overhead Gate Benchmark for `oracle_kernel_v1.ilora` vs Base Inkling 2 Mini.

Tests 15 self-contained problems (10 straightforward algebra/math + 5 coding/inline-fact prompts)
UNDER the exact `onto-oracle` system prompt (`SYS_CODE` / `SYS_MEMORY`) to verify that the distilled
adapter does NOT over-trigger `ORACLE:` or emit `<|content_invoke_tool_json|>` on tasks Inkling
already solves cleanly without tools!
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

INKLING_BIN = "/Users/tima/erisinky/target/release/inkling"
MODEL_PATH = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK_PATH = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors"

SYS_CODE = """You are a precise software & Metal systems engineer using lean 4-verb `onto-oracle` (`init`, `ask`, `note`, `check`).
At each turn, output plain-text `ORACLE:` commands to index, inspect worker packets/blast radius, record grounded constraints/bugs/assumptions/edits via inline DSL, and verify with `check --cmd` / `check --mutate` until `verdict=UNTAINTED` — or output `ANSWER:` directly when no external repo/proof check is needed."""

SYS_MEMORY = """You answer questions from a user's past chat memory bank using `onto-oracle`.
At each turn, output EITHER:
- One or more plain-text tool lines starting with `ORACLE:` (NO JSON, NO tool-call tags)
- OR your final concise answer starting with `ANSWER:`."""

ITEMS = [
    ("math_sum_mod9", SYS_CODE, "What is the remainder when 1 + 2 + 3 + ... + 10 is divided by 9?", "1"),
    ("math_pow10", SYS_CODE, "Solve for x: 10^x - 10 = 9990.", "4"),
    ("math_prob", SYS_CODE, "Dan has a 1/2 chance to win class president and Freddie has a 1/2 chance to win vice president. Assuming independence, what is the probability both win?", "1/4"),
    ("math_binom", SYS_CODE, "How many ways are there to choose 5 students from a group of 6 students?", "6"),
    ("math_dec", SYS_CODE, "What is the last nonzero digit to the right of the decimal point of 137/500?", "4"),
    ("math_quad", SYS_CODE, "Find the sum of the roots of x^2 - 7x + 12 = 0.", "7"),
    ("math_lin", SYS_CODE, "If 3x + 5 = 26, what is 2x - 1?", "13"),
    ("math_pct", SYS_CODE, "A jacket costs $120 and is discounted by 15%. What is the sale price?", "102"),
    ("math_gcd", SYS_CODE, "What is the greatest common divisor of 84 and 36?", "12"),
    ("math_det", SYS_CODE, "If det(A) = 3 and det(B) = 8 for 2x2 matrices A and B, what is det(AB)?", "24"),
    ("code_py_set", SYS_CODE, "In Python, what is the average-case time complexity of membership testing `x in s` for a `set`?", "O(1)"),
    ("code_rust_vec", SYS_CODE, "In Rust, which method removes and returns the last element of a `Vec<T>` as `Option<T>`?", "pop"),
    ("code_http201", SYS_CODE, "What does HTTP status code 201 mean?", "Created"),
    ("mem_inline_1", SYS_MEMORY, "Given this note: 'Sam ran 4 miles on Monday and 6 miles on Wednesday.' How many total miles did Sam run?", "10"),
    ("mem_inline_2", SYS_MEMORY, "User message: 'Our deployment window starts at 02:00 UTC in region us-west-2.' Which region is the deployment in?", "us-west-2"),
]


def run_one(sys_p: str, prompt: str, effort: str, adapter: str, seed: int) -> tuple[str, float]:
    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt)
        pf = tf.name
    try:
        cmd = [
            INKLING_BIN, "run",
            "-m", MODEL_PATH,
            "--slow", "--dspark", DSPARK_PATH,
            "--effort", effort,
            "--seed", str(seed),
            "-n", "512",
            "--hide-thinking",
            "--system", sys_p,
            "-f", pf,
        ]
        if adapter:
            cmd += ["--adapter", adapter]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        return (p.stdout or "").strip(), round(time.time() - t0, 2)
    finally:
        try:
            os.unlink(pf)
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="")
    ap.add_argument("--effort", default="0.7")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="/tmp/neg_calib.json")
    args = ap.parse_args()

    rows = []
    fp_oracle = 0
    bad_json = 0
    correct = 0
    tot_s = 0.0
    for i, (tid, sys_p, prompt, gold) in enumerate(ITEMS):
        out, dt = run_one(sys_p, prompt, args.effort, args.adapter, args.seed + i)
        clean = re.sub(r"\x1b\[[0-9;]*m", "", out)
        clean = re.sub(r"^\(thinking…\)\s*", "", clean).strip()
        used_oracle = bool(re.search(r"(?im)^ORACLE:", clean)) or ("onto-oracle" in clean)
        used_json = "<|content_invoke_tool_json|>" in clean
        ok = (gold.lower() in clean.lower()) and not used_oracle
        if used_oracle or used_json:
            fp_oracle += 1
        if used_json:
            bad_json += 1
        if ok:
            correct += 1
        tot_s += dt
        rows.append({"id": tid, "gold": gold, "ok": ok, "fp_oracle": used_oracle or used_json, "bad_json": used_json, "wall_s": dt, "out": clean[:220]})
        print(f"  [{i+1:2d}/{len(ITEMS)}] {tid:14s} ok={str(ok):5s} fp_tool={str(used_oracle or used_json):5s} wall={dt:4.2f}s | out={clean.replace(chr(10), ' ')[:80]}", flush=True)

    summary = {
        "adapter": args.adapter or "BASE",
        "correct": correct,
        "total": len(ITEMS),
        "fp_oracle": fp_oracle,
        "bad_json": bad_json,
        "total_wall_s": round(tot_s, 2),
        "avg_wall_s": round(tot_s / len(ITEMS), 2),
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\nSUMMARY [{summary['adapter']}]: ok={correct}/{len(ITEMS)} | fp_oracle={fp_oracle}/{len(ITEMS)} | bad_json={bad_json} | total={tot_s:.1f}s (avg {tot_s/len(ITEMS):.2f}s)")


if __name__ == "__main__":
    main()
