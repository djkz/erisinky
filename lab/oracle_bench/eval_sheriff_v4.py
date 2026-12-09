#!/usr/bin/env python3
"""Evaluate local Inkling 2 Mini (Base vs `--adapter oracle_sheriff_v2.ilora`) on held-out Sheriff v4 cases.

Measures:
  - Exact `STATUS:` accuracy (`RED` / `GREEN` / `UNWIND`)
  - Exact `BYPASS_CLASS:` accuracy (`SPEC_OMISSION`, `DYNAMIC_ORDERING`, `SEMANTIC_INCOMPLETENESS`,
    `ORACLE_CAUGHT_HARD_GATE`, `NONE`, `UNWIND:CLARIFY_SPEC`, `UNWIND:SPLIT_SLICE`, `UNWIND:CRYSTALLIZE_PROGRESS`)
  - Format discipline: 5-field plain text, zero `<|content_invoke_tool_json|>` tags, zero `<|end|>` leaks
  - Per-category breakdown and mean latency.

Usage (ONLY when local Mac GPU is active):
  python3 eval_sheriff_v4.py --cases /tmp/oracle_sheriff_v2/sheriff_v4_val_cases.jsonl --out /tmp/sheriff_v4_base.json
  python3 eval_sheriff_v4.py --cases /tmp/oracle_sheriff_v2/sheriff_v4_val_cases.jsonl \
      --adapter /tmp/oracle_sheriff_v2/oracle_sheriff_v2.ilora --out /tmp/sheriff_v4_lora.json
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import time
from pathlib import Path

from build_oracle_sheriff_v2_dataset import SYS_SHERIFF_V4, format_sheriff_user_prompt

INKLING_BIN = "/Users/tima/erisinky/target/release/inkling"
MODEL_PATH = "/Users/tima/erisinky/models/TML-d24-varloop-research-Q8_HYBRID.gguf"
DSPARK_PATH = "/Users/tima/erisinky-wt/exp-lab/lab/results/varloop-mtp-scale300-best-acc.safetensors"


def clean_output(text: str) -> str:
    s = re.sub(r"\x1b\[[0-9;]*m", "", text)
    s = re.sub(r"^\(thinking…\)\s*", "", s.strip())
    return s.strip()


def parse_fields(text: str) -> dict[str, str]:
    cleaned = clean_output(text)
    out = {}
    for key in ("STATUS", "BYPASS_CLASS", "WHY_ORACLE_MISSED", "FINDING", "ORACLE_UPGRADE"):
        m = re.search(rf"^{key}:\s*(.+)$", cleaned, re.M)
        out[key] = m.group(1).strip() if m else ""
    return out


def run_inkling(prompt: str, adapter: str | None, effort: str, max_tokens: int, ctx: int) -> tuple[str, float]:
    cmd = [
        INKLING_BIN, "run",
        "-m", MODEL_PATH,
        "--slow",
        "--dspark", DSPARK_PATH,
        "--hide-thinking",
        "-c", str(ctx),
        "-n", str(max_tokens),
        "--effort", effort,
        "--system", SYS_SHERIFF_V4,
        "-p", prompt,
    ]
    if adapter:
        cmd.extend(["--adapter", adapter])
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    dt = time.monotonic() - t0
    if p.returncode != 0:
        raise RuntimeError(f"inkling failed rc={p.returncode}: {p.stderr[-400:]}")
    return p.stdout.strip(), dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench/sheriff_v4_val_cases.jsonl")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--effort", default="0.7")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases = [json.loads(l) for l in Path(args.cases).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit > 0:
        cases = cases[: args.limit]

    results = []
    by_cat: dict[str, list[bool]] = collections.defaultdict(list)
    status_ok = 0
    bypass_ok = 0
    fmt_ok = 0
    bad_tags = 0
    eos_leaks = 0
    total_sec = 0.0

    for i, c in enumerate(cases, 1):
        prompt = format_sheriff_user_prompt(c)
        raw, dt = run_inkling(prompt, args.adapter, args.effort, args.max_tokens, args.ctx)
        total_sec += dt

        gold = parse_fields(c["sheriff_answer"])
        pred = parse_fields(raw)
        has_bad_tag = "<|content_invoke_tool_json|>" in raw or "<|call" in raw
        has_eos_leak = "<|end|>" in raw or "<|start|>" in raw or "<|message_user|>" in raw
        is_fmt_ok = all(bool(pred[k]) for k in ("STATUS", "BYPASS_CLASS", "WHY_ORACLE_MISSED", "FINDING", "ORACLE_UPGRADE")) and not has_bad_tag and not has_eos_leak
        is_status_ok = pred["STATUS"] == gold["STATUS"]
        is_bypass_ok = pred["BYPASS_CLASS"] == gold["BYPASS_CLASS"]

        status_ok += int(is_status_ok)
        bypass_ok += int(is_bypass_ok)
        fmt_ok += int(is_fmt_ok)
        bad_tags += int(has_bad_tag)
        eos_leaks += int(has_eos_leak)
        by_cat[c["category"]].append(is_status_ok and is_bypass_ok)

        results.append({
            "id": c["id"],
            "lang": c["lang"],
            "category": c["category"],
            "oracle_verdict": c["oracle_verdict"],
            "gold_status": gold["STATUS"],
            "pred_status": pred["STATUS"],
            "gold_bypass": gold["BYPASS_CLASS"],
            "pred_bypass": pred["BYPASS_CLASS"],
            "status_ok": is_status_ok,
            "bypass_ok": is_bypass_ok,
            "fmt_ok": is_fmt_ok,
            "bad_tag": has_bad_tag,
            "eos_leak": has_eos_leak,
            "elapsed_s": round(dt, 2),
            "raw_output": raw,
        })
        print(
            f"[{i}/{len(cases)}] {c['id']} ({c['category']}) -> "
            f"status={pred['STATUS']}/{gold['STATUS']} bypass={pred['BYPASS_CLASS']}/{gold['BYPASS_CLASS']} "
            f"fmt={is_fmt_ok} {dt:.1f}s",
            flush=True,
        )

    n = len(cases)
    summary = {
        "adapter": args.adapter or "BASE",
        "total": n,
        "status_acc": round(status_ok / n, 4) if n else 0.0,
        "bypass_acc": round(bypass_ok / n, 4) if n else 0.0,
        "fmt_acc": round(fmt_ok / n, 4) if n else 0.0,
        "status_ok": status_ok,
        "bypass_ok": bypass_ok,
        "fmt_ok": fmt_ok,
        "bad_tags": bad_tags,
        "eos_leaks": eos_leaks,
        "avg_s": round(total_sec / n, 2) if n else 0.0,
        "by_category": {
            k: {"ok": sum(v), "total": len(v)} for k, v in sorted(by_cat.items())
        },
        "results": results,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
