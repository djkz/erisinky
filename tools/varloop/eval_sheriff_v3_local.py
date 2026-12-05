#!/usr/bin/env python3
"""Local True-4L Validator for Sheriff v3 on the strictly held-out 25-case 5-language v3 val set."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
sys.path.insert(0, str(REPO_ROOT / "tools/varloop"))

from collect_sheriff_v3_grpo import MERGED_VAL_JSON, build_v3_sheriff_prompt, score_v3_case  # type: ignore
from eval_sheriff_4l_local import SHERIFF_POLICY_4L  # type: ignore
from eval_swarm_configs import MODEL_DEFAULT, PersistentInklingWorker, extract_answer_text  # type: ignore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", required=True)
    ap.add_argument("--val-json", default=str(MERGED_VAL_JSON))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cases: list[dict[str, Any]] = json.loads(Path(args.val_json).read_text(encoding="utf-8"))
    worker = PersistentInklingWorker(
        model=MODEL_DEFAULT,
        lora=args.lora,
        policy=SHERIFF_POLICY_4L,
        effort="0.20",
        ctx=16384,
        max_new=512,
        temp=0.0,
        seed=42,
    )
    rows = []
    tags = Counter()
    t0 = time.time()
    try:
        for i, c in enumerate(cases, 1):
            p = build_v3_sheriff_prompt(c)
            rec = worker.query(f"@cfg[loops=4,slot=0,effort=0.20,tools=0]:{c['id']}", p, timeout_s=90)
            ans = extract_answer_text(rec.get("text", ""))
            rew, ok, tag, m = score_v3_case(c, ans)
            tags[tag] += 1
            rows.append({
                "id": c["id"], "lang": c["lang"], "archetype": c["archetype"],
                "is_clean": c["is_clean"], "reward": rew, "ok": ok, "tag": tag, **m,
                "answer": ans[:400],
            })
            print(f"  [{i:2d}/{len(cases)}] {c['id']:18s} ({c['lang']:10s} {'CLEAN' if c['is_clean'] else 'BUGGY':5s}) -> {tag:24s} R={rew:+.2f}", flush=True)
    finally:
        worker.close()

    n = len(rows)
    clean_rows = [r for r in rows if r["is_clean"]]
    bug_rows = [r for r in rows if not r["is_clean"]]
    summary = {
        "lora": args.lora,
        "n": n,
        "mean_reward": round(sum(r["reward"] for r in rows) / max(n, 1), 4),
        "rev_acc": round(sum(r["rev_acc"] for r in rows) / max(n, 1), 4),
        "clean_green_fp": round(sum(r["green_fp"] for r in clean_rows) / max(len(clean_rows), 1), 4),
        "clean_inv_hit": round(sum(r["inv_hit"] for r in clean_rows) / max(len(clean_rows), 1), 4),
        "bug_recall": round(sum(r["rev_acc"] for r in bug_rows) / max(len(bug_rows), 1), 4),
        "bug_localized": round(sum(1.0 for r in bug_rows if r["ok"]) / max(len(bug_rows), 1), 4),
        "tags": dict(tags),
        "wall_s": round(time.time() - t0, 1),
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[VAL v3 SUMMARY] {Path(args.lora).name}: R={summary['mean_reward']:+.3f} | "
        f"acc={summary['rev_acc']*100:.1f}% | bug_rec={summary['bug_recall']*100:.1f}% "
        f"(loc={summary['bug_localized']*100:.1f}%) | greenFP={summary['clean_green_fp']*100:.1f}% | "
        f"invHit={summary['clean_inv_hit']*100:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
