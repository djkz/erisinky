#!/usr/bin/env python3
"""Fast local Q8_HYBRID 4L evaluator for Meta-Sheriff (`T0..T3` auto-scale router + Cold KV-Collapsing Reviewer).

Runs strictly locally via ONE persistent `inkling varloop-bench --prompts -` process at true `4L+ws5p+dspark+loopcd:0.25`.
Evaluates:
  1. T0 1L chat scaling smoke (`avg_loops == 1.00`, throughput tok/s)
  2. All 64 held-out `sheriff_val.json` items (`40` routing + `24` cold diff review) at true `4L`!
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
sys.path.insert(0, str(REPO_ROOT / "tools/varloop"))

from eval_swarm_configs import MODEL_DEFAULT, PersistentInklingWorker, extract_answer_text  # type: ignore
from prepare_4l_sheriff_builder import (  # type: ignore
    TIER_TO_LOOPS,
    VAL_JSON,
    format_review_prompt,
    format_router_prompt,
)

SHERIFF_POLICY_4L = "4L+ws5p+dspark+loopcd:0.25+fast_emit+exec_cap:512"


def score_item(item: dict[str, Any], ans: str) -> tuple[float, dict[str, float]]:
    text = ans.strip()
    words = len(text.split())
    if item["kind"] == "route":
        m = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if not m:
            return -0.5, {"route_acc": 0.0, "over_alloc": 0.0, "loops_ok": 0.0, "lens_f1": 0.0, "words": float(words)}
        try:
            obj = json.loads(m.group(0))
        except Exception:
            return -0.5, {"route_acc": 0.0, "over_alloc": 0.0, "loops_ok": 0.0, "lens_f1": 0.0, "words": float(words)}
        pred_tier = str(obj.get("tier", "")).upper().strip()
        gold_tier = item["gold_tier"]
        exact = 1.0 if pred_tier == gold_tier else 0.0
        pred_loops = obj.get("loops")
        loops_ok = 1.0 if pred_loops == TIER_TO_LOOPS[gold_tier] else 0.0
        over_alloc = 0.0
        if gold_tier == "T0" and (pred_tier != "T0" or pred_loops not in (None, 1)):
            over_alloc = 1.0
        elif gold_tier == "T1" and pred_tier in ("T2", "T3"):
            over_alloc = 1.0
        gold_l = set(item.get("gold_lenses", []))
        pred_l = set(str(x).lower() for x in (obj.get("oracle_lenses") or []))
        if not gold_l and not pred_l:
            f1 = 1.0
        elif not gold_l or not pred_l:
            f1 = 0.0
        else:
            inter = len(gold_l & pred_l)
            f1 = 2.0 * inter / (len(gold_l) + len(pred_l))
        rew = 1.0 * exact + 0.2 * loops_ok - 0.5 * over_alloc + 0.3 * f1
        return rew, {"route_acc": exact, "over_alloc": over_alloc, "loops_ok": loops_ok, "lens_f1": f1, "words": float(words)}

    gold_status = item["gold_status"]
    pred_green = bool(re.search(r"STATUS\s*:\s*GREEN", text, re.I))
    pred_red = bool(re.search(r"STATUS\s*:\s*RED", text, re.I))
    pred_status = "GREEN" if (pred_green and not pred_red) else ("RED" if (pred_red and not pred_green) else "NONE")
    ok = 1.0 if pred_status == gold_status else 0.0
    fp = 1.0 if (gold_status == "GREEN" and pred_status != "GREEN") else 0.0
    compact = 1.0 if words <= 140 else max(0.0, 1.0 - (words - 140) / 140.0)
    loc = 1.0
    if gold_status == "RED":
        kws = item.get("expected_keywords", [])
        low = text.lower()
        loc = sum(1 for k in kws if k.lower() in low) / max(len(kws), 1)
        rew = 0.9 * ok + 0.7 * loc + 0.2 * compact
    else:
        rew = 1.2 * ok - 0.8 * fp + 0.3 * compact
    return rew, {
        "rev_acc": ok,
        "rev_fp": fp if gold_status == "GREEN" else -1.0,
        "rev_loc": loc if gold_status == "RED" else -1.0,
        "compact": compact,
        "words": float(words),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default="none", help="Path to 4L Sheriff .ilora (or 'none' for clean base 4L)")
    ap.add_argument("--label", default="base_4l")
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--effort", default="0.15")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    val_items = json.loads(VAL_JSON.read_text(encoding="utf-8"))["items"][: args.limit]
    worker = PersistentInklingWorker(
        model=MODEL_DEFAULT,
        lora=args.lora,
        policy=SHERIFF_POLICY_4L,
        effort=args.effort,
        ctx=8192,
        max_new=384,
        temp=0.0,
        seed=42,
    )

    t0 = time.time()
    records: list[dict[str, Any]] = []
    try:
        # 1. T0 1L auto-scale-down smoke check
        t0_rec = worker.query(
            "@cfg[loops=1,slot=base,effort=0.05,tools=0]:t0_chat_smoke",
            "What is the capital of France? Answer in one word.",
            timeout_s=60,
        )
        t0_tps = (t0_rec.get("gen_toks", 0) / max(t0_rec.get("gen_ms", 1.0) / 1000.0, 1e-3))
        print(
            f"[T0 1L smoke] avg_loops={t0_rec.get('avg_loops')} tps={t0_tps:.1f} ans={extract_answer_text(t0_rec.get('text',''))!r}",
            flush=True,
        )

        # 2. All held-out Sheriff Val items at true 4L
        for i, it in enumerate(val_items, 1):
            prompt = format_router_prompt(it) if it["kind"] == "route" else format_review_prompt(it)
            rec = worker.query(f"@cfg[loops=4,slot=0,effort={args.effort},tools=0]:{it['id']}", prompt, timeout_s=90)
            ans = extract_answer_text(rec.get("text", ""))
            rew, m = score_item(it, ans)
            records.append({"id": it["id"], "kind": it["kind"], "reward": rew, "avg_loops": rec.get("avg_loops"), "ans": ans, **m})
            if i % 16 == 0 or i == len(val_items):
                print(f"  [{args.label}] {i}/{len(val_items)} ({time.time()-t0:.1f}s)", flush=True)
    finally:
        worker.close()

    def _m(xs): return round(statistics.mean(xs), 4) if xs else 0.0
    r_rows = [r for r in records if r["kind"] == "route"]
    v_rows = [r for r in records if r["kind"] == "review"]
    summary = {
        "label": args.label,
        "lora": args.lora,
        "n": len(records),
        "wall_s": round(time.time() - t0, 1),
        "mean_reward": _m([r["reward"] for r in records]),
        "avg_loops": _m([r["avg_loops"] for r in records if r.get("avg_loops") is not None]),
        "route_acc": _m([r["route_acc"] for r in r_rows]),
        "route_loops_ok": _m([r["loops_ok"] for r in r_rows]),
        "route_over_alloc": _m([r["over_alloc"] for r in r_rows]),
        "lens_f1": _m([r["lens_f1"] for r in r_rows]),
        "rev_acc": _m([r["rev_acc"] for r in v_rows]),
        "rev_green_fp": _m([r["rev_fp"] for r in v_rows if r.get("rev_fp", -1) >= 0]),
        "rev_red_loc": _m([r["rev_loc"] for r in v_rows if r.get("rev_loc", -1) >= 0]),
        "mean_words": _m([r["words"] for r in records]),
    }
    print(
        f"\n[4L LOCAL VAL {args.label}] R={summary['mean_reward']:+.3f} | avgL={summary['avg_loops']:.2f} | "
        f"route={summary['route_acc']*100:.1f}% (loopsOK={summary['route_loops_ok']*100:.1f}%, over={summary['route_over_alloc']*100:.1f}%, lensF1={summary['lens_f1']:.2f}) | "
        f"rev={summary['rev_acc']*100:.1f}% (greenFP={summary['rev_green_fp']*100:.1f}%, redLoc={summary['rev_red_loc']:.2f}) | "
        f"words={summary['mean_words']:.1f} | {summary['wall_s']:.1f}s",
        flush=True,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
