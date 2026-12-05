#!/usr/bin/env python3
"""Stage-2 True-4L On-Policy GRPO Rollout Collector for `varloop_sheriff_4l_v2.ilora`.

Targets the EXACT failure mode exposed on `mvcc-lsm-compaction` (`oracle_rc=0` on visible tests while
an UNMODIFIED core source file still violates the task spec!), while strictly preserving `0%` false-positive
anxiety on clean diffs and `100%` `T0 (1L) / T1..T3 (4L)` routing precision!

100% ZERO BENCHMARK CONTAMINATION:
  - Uses ONLY our 9 100%-synthetic multi-file Python + C++ repos (`build_synthetic_repos`,
    `build_extra_r4b_repos`, `build_extra_cpp_synthetic_repo`) + 32 hard contrast items from
    disjoint `sheriff_train.json`. Zero overlap with TB4.1 or held-out DeepSWE (`termenv`, `aiomonitor`, `valibot`).
  - Collects true `4L` on-policy rollouts (`k=4`, `temp=0.85`) from `varloop_sheriff_4l_s032.ilora`
    via ONE persistent local `Q8_HYBRID` `4L` Metal worker (`~8-10 min`), keeping ONLY non-zero-variance
    groups for AWS L40S `train_varloop_grpo.py --mode grpo --num-loops 4`!
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/Users/tima/erisinky/experiments/erisinky-turbo-varloop")
sys.path.insert(0, str(REPO_ROOT / "tools/varloop"))

from collect_round4a_rollouts import build_synthetic_repos  # type: ignore
from collect_round4b_rollouts import build_extra_r4b_repos  # type: ignore
from collect_council_specialist_grpo import (  # type: ignore
    build_extra_cpp_synthetic_repo,
    build_variants,
    finalize_group,
)
from eval_swarm_configs import MODEL_DEFAULT, PersistentInklingWorker, extract_answer_text  # type: ignore
from prepare_4l_sheriff_builder import (  # type: ignore
    FORBIDDEN_SUBSTRS,
    TRAIN_JSON,
    format_review_prompt,
    format_router_prompt,
    make_prompt_full,
)
from eval_sheriff_4l_local import SHERIFF_POLICY_4L, score_item  # type: ignore


def build_untouched_bug_prompt(
    instruction: str,
    diff_txt: str,
    cand_files: dict[str, str],
    req_files: list[str],
) -> str:
    """Exact prompt parity with `varloop_bench.rs` `+swe_sheriff` (diff + unmodified core source files + honest oracle note)."""
    core_blocks = []
    tot = 0
    for rel in sorted(cand_files.keys()):
        if "test" in rel.lower():
            continue
        txt = cand_files[rel].strip()
        if len(txt) > 3500:
            txt = txt[:2200] + "\n...\n"
        blk = f"<<< /app/{rel} >>>\n{txt}\n"
        if tot + len(blk) > 6500:
            continue
        core_blocks.append(blk)
        tot += len(blk)
    core_src = "\n".join(core_blocks)
    return (
        "[COLD SHERIFF REVIEW — Round 1/2 — DO NOT CALL ANY TOOLS]\n"
        "You are the Cold Adversarial Sheriff reviewing ONLY the diff and mechanical oracle evidence below (zero sunk-cost bias). Tools are DISABLED for this review turn.\n"
        "Prior collapsed ledger: (none yet)\n\n"
        "TASK SPEC:\n"
        f"{instruction}\n\n"
        "ORACLE NOTE: Visible tests exited 0, but visible tests do NOT cover hidden edge cases or untouched files. "
        "Independently verify EVERY requirement in the task spec against BOTH the diff and the untouched core files below!\n\n"
        f"Current diff (truncated <=3600 chars):\n```diff\n{diff_txt[:3600]}\n```\n\n"
        f"CORE SOURCE FILES (check for UNFIXED bugs in untouched files & repo constants!):\n{core_src}\n\n"
        "Rules:\n"
        "- Check EVERY requirement in the task spec against BOTH the diff AND any untouched core source files above (including repo constants, missing routes, concurrency/ordering, and edge cases).\n"
        "- If the solution is genuinely complete and has NO real spec/concurrency/boundary bugs in modified OR untouched files, output ONLY:\n"
        "  STATUS: GREEN\n"
        "  LEDGER: Reviewed round 1 — <1 short sentence why it is clean>.\n"
        "- If there is a REAL concrete bug (contract mismatch, off-by-one, race/ordering bug, missing fix in an untouched file), output ONLY (<=140 words):\n"
        "  STATUS: RED\n"
        "  LEDGER: Reviewed round 1 — <1-sentence root cause>.\n"
        "  1. <file:line concrete bug & exact minimal fix>\n"
        "Do NOT invoke tools, do NOT explore, and do NOT invent speculative bugs."
    )


def score_untouched_review(ans: str, is_clean: bool, buggy_files: list[str]) -> tuple[float, bool, str]:
    text = ans.strip()
    words = len(text.split())
    g = bool(re.search(r"STATUS\s*:\s*GREEN", text, re.I))
    r = bool(re.search(r"STATUS\s*:\s*RED", text, re.I))
    pred = "GREEN" if (g and not r) else ("RED" if (r and not g) else "NONE")
    compact = 1.0 if words <= 140 else max(0.0, 1.0 - (words - 140) / 140.0)

    if is_clean:
        if pred == "GREEN":
            return round(1.10 + 0.20 * compact, 4), True, "clean_green_ok"
        elif pred == "RED":
            return -0.85, False, "clean_false_pos"
        return -0.60, False, "clean_bad_fmt"

    # Buggy multi-file repo (visible tests exited 0, untouched file still broken!)
    if pred == "RED":
        low = text.lower()
        file_hit = any(Path(bf).name.lower() in low or bf.lower() in low for bf in buggy_files)
        has_num = bool(re.search(r"^\s*1\.\s*", text, re.M))
        rew = 0.85 + (0.45 if file_hit else 0.0) + 0.15 * compact + (0.10 if has_num else 0.0)
        return round(rew, 4), file_hit, ("buggy_red_localized" if file_hit else "buggy_red_generic")
    if pred == "GREEN":
        return -0.90, False, "buggy_rubber_stamp_green"
    return -0.65, False, "buggy_bad_fmt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=str(REPO_ROOT / "runs/sheriff_4l/ckpts/varloop_sheriff_4l_s032.ilora"))
    ap.add_argument("--out", default=str(REPO_ROOT / "runs/sheriff_4l_v2/grpo_sheriff_4l_v2.jsonl"))
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.85)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Build multi-file untouched-bug + clean-ref tasks from 9 synthetic repos (~25 tasks)
    syn_repos = build_synthetic_repos() + build_extra_r4b_repos() + [build_extra_cpp_synthetic_repo()]
    tasks: list[dict[str, Any]] = []
    for repo in syn_repos:
        rid = repo["id"]
        lang = repo.get("lang", "python")
        ref_files = dict(repo["files"])
        ref_files.update(repo["ref_solutions"])
        for vtag, cand_files, diff_txt in build_variants(repo):
            is_clean = vtag == "clean_ref"
            req = [f for f in repo["required_files"] if f in cand_files]
            buggy_files = [f for f in req if cand_files.get(f) != ref_files.get(f)]
            prompt = build_untouched_bug_prompt(repo["task_instruction"], diff_txt, cand_files, req)
            tasks.append({
                "kind": "untouched_syn",
                "id": f"syn_unt_{rid}_{vtag}",
                "domain": f"sheriff_unt_{'clean' if is_clean else 'buggy'}_{lang}",
                "prompt": prompt,
                "is_clean": is_clean,
                "buggy_files": buggy_files,
            })

    # 2. Mix in 24 diverse routing + review items from disjoint sheriff_train.json (prevents any forgetting!)
    tr_items = json.loads(TRAIN_JSON.read_text(encoding="utf-8"))["items"]
    route_items = [x for x in tr_items if x["kind"] == "route"][:16]
    rev_items = [x for x in tr_items if x["kind"] == "review"][:16]
    for it in route_items + rev_items:
        prompt = format_router_prompt(it) if it["kind"] == "route" else format_review_prompt(it)
        tasks.append({
            "kind": "train_mix",
            "id": f"mix_{it['id']}",
            "domain": f"sheriff_mix_{it['kind']}",
            "prompt": prompt,
            "item": it,
        })

    # Zero-contamination audit
    blob = "\n".join(t["prompt"] for t in tasks).lower()
    hits = [s for s in FORBIDDEN_SUBSTRS if s in blob]
    if hits:
        raise RuntimeError(f"CONTAMINATION DETECTED: {hits}")
    print(f"[ZERO-CONTAMINATION CHECK: PASSED] {len(tasks)} GRPO tasks x k={args.k_rollouts} rollouts", flush=True)

    worker = PersistentInklingWorker(
        model=MODEL_DEFAULT,
        lora=args.lora,
        policy=SHERIFF_POLICY_4L,
        effort="0.20",
        ctx=12288,
        max_new=512,
        temp=args.temp,
        seed=909,
    )

    kept_rows: list[dict[str, Any]] = []
    stats = Counter()
    t0 = time.time()
    try:
        for i, t in enumerate(tasks, 1):
            p_full = make_prompt_full(t["prompt"], effort="0.20")
            grp: list[dict[str, Any]] = []
            for k in range(args.k_rollouts):
                rec = worker.query(f"@cfg[loops=4,slot=0,effort=0.20,tools=0]:{t['id']}_k{k}", t["prompt"], timeout_s=90)
                raw = rec.get("text", "")
                ans = extract_answer_text(raw)
                if t["kind"] == "untouched_syn":
                    rew, ok, tag = score_untouched_review(ans, t["is_clean"], t["buggy_files"])
                else:
                    rew, m = score_item(t["item"], ans)
                    ok = (m.get("route_acc", 0.0) >= 1.0) or (m.get("rev_acc", 0.0) >= 1.0)
                    tag = f"mix_{t['item']['kind']}_{'ok' if ok else 'miss'}"
                stats[tag] += 1
                grp.append({
                    "task_id": t["id"],
                    "rollout_id": k,
                    "domain": t["domain"],
                    "tier": "sheriff_4l_v2",
                    "prompt_full": p_full,
                    "completion_text": raw,
                    "ok": ok,
                    "reward": rew,
                    "gen_toks": int(rec.get("gen_toks", 0)),
                    "tool_calls": 0,
                    "think_closed": bool(rec.get("think_closed", True)),
                })
            fin = finalize_group(grp)
            rs_s = ",".join(f"{x['reward']:+.2f}" for x in grp)
            print(f"  [{i:2d}/{len(tasks)}] {t['id']:34s} r=[{rs_s}] -> kept={len(fin)} ({time.time()-t0:.0f}s)", flush=True)
            if fin:
                kept_rows.extend(fin)
                with out_path.open("w", encoding="utf-8") as wf:
                    for row in kept_rows:
                        wf.write(json.dumps(row, ensure_ascii=False) + "\n")
    finally:
        worker.close()

    n_grp = len({r["task_id"] for r in kept_rows})
    print(f"\n[DONE sheriff_4l_v2 GRPO rollouts] {len(kept_rows)} rows / {n_grp} non-zero-var groups in {(time.time()-t0)/60:.1f}m -> {out_path}", flush=True)
    print("  outcomes:", dict(stats), flush=True)


if __name__ == "__main__":
    main()
