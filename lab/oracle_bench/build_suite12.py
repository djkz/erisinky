#!/usr/bin/env python3
"""Build the 12-task cross-section benchmark suite (`suite12.json`) grounded against local Inkling-2-Mini baselines.

Categories (4 domains x Med + Hard = 12 tasks):
  1. Memory & Temporal/Multi-Hop (LongMemEval-S, 4 tasks):
     - mem_ku_945e3d21    (medium, knowledge-update, local archivist_v2 0/2)
     - mem_ms_c4a1ceb8    (medium, multi-session, local base 0/2, v2 1/2)
     - mem_tr_18c2b244    (hard, temporal-reasoning cross-session ordering, local 0/2 no-stamp)
     - mem_abs_70e84552   (hard, temporal-reasoning + abstention, local stamper 0%)
  2. Competition Math (AIME 2025, 3 tasks):
     - aime25_5           (medium, local PASS)
     - aime25_13          (hard, local MISS in track1_aime25_30)
     - aime25_29          (hard, local MISS in track1_aime25_30)
  3. Hard Science / Multi-Step Logic (GPQA Diamond, 2 tasks):
     - gpqa_009           (medium, local 1/3 in night-2026-12-07)
     - gpqa_010           (hard, local 0/3 in night-2026-12-07)
  4. Algorithmic Coding / Invariants (LiveCodeBench lcb_mix30, 3 tasks):
     - lcb_M4_3720        (medium, minimize-the-maximum-edge-weight-of-graph, 14 tests)
     - lcb_H2_3783        (hard, permutations-iv, 13 tests)
     - lcb_H4_3781        (hard, maximize-the-distance-between-points-on-a-square, 13 tests)
"""
import json
import os
from pathlib import Path

ROOT = Path("/Users/tima/erisinky-wt/exp-lab/lab/oracle_bench")
TASKS_DIR = ROOT / "tasks"
TASKS_DIR.mkdir(parents=True, exist_ok=True)

LME_PATH = "/Users/tima/.inkarus/bench/longmemeval/longmemeval_s_cleaned.json"
AIME_PATH = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/benchmarks/aime25.json"
AIME_LOCAL = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/track1_aime25_30.json"
GPQA_PATH = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/runs/probe2026/gpqa_diamond_100.json"
GPQA_LOCAL = "/Users/tima/inkarus/runs/night-2026-12-07/gpqa/gpqa.jsonl"
LCB_PATH = "/Users/tima/erisinky/experiments/erisinky-turbo-varloop/benchmarks/lcb_mix30.json"

lme_by_id = {x["question_id"]: x for x in json.load(open(LME_PATH))}
aime_list = json.load(open(AIME_PATH))
aime_local_rows = {r["id"]: r for r in list(json.load(open(AIME_LOCAL)).values())[0]}
gpqa_list = json.load(open(GPQA_PATH))
gpqa_local_by_id = {}
for l in open(GPQA_LOCAL):
    if l.strip():
        r = json.loads(l)
        gpqa_local_by_id.setdefault(r["id"], []).append(r)
lcb_by_id = {x["id"]: x for x in json.load(open(LCB_PATH))}

suite = []

# 1. Memory tasks (LongMemEval-S)
mem_specs = [
    ("mem_ku_945e3d21", "945e3d21", "medium", "knowledge-update", "local base_wb 0/2, v2_wb 0/2"),
    ("mem_ms_c4a1ceb8", "c4a1ceb8", "medium", "multi-session", "local base_wb 0/2, v2_wb 1/2"),
    ("mem_tr_18c2b244", "gpt4_18c2b244", "hard", "temporal-reasoning", "local base_wb 0/2, v2_wb 0/2 (no-stamp)"),
    ("mem_abs_70e84552", "gpt4_70e84552_abs", "hard", "temporal-abstention", "local stamper 0%, base_wb 1/4 abs"),
]
for tid, qid, diff, subcat, local_note in mem_specs:
    item = lme_by_id[qid]
    tdir = TASKS_DIR / tid
    bdir = tdir / "bank"
    bdir.mkdir(parents=True, exist_ok=True)
    # Write each episode cleanly in chronological order with exact header `=== <sid> (<date>) ===`
    order = sorted(range(len(item["haystack_session_ids"])), key=lambda i: item["haystack_dates"][i])
    manifest_eps = []
    for idx, i in enumerate(order):
        sid = item["haystack_session_ids"][i]
        dt = item["haystack_dates"][i]
        lines = [f"=== {sid} ({dt}) ==="]
        for turn in item["haystack_sessions"][i]:
            lines.append(f"{turn['role']}: {turn['content']}")
        ep_path = bdir / f"{idx+1:03d}_{sid}.txt"
        ep_path.write_text("\n".join(lines) + "\n")
        manifest_eps.append({"file": ep_path.name, "id": sid, "date": dt})
    (tdir / "question.txt").write_text(f"Current date: {item['question_date']}\nQuestion: {item['question']}\n")
    suite.append({
        "id": tid,
        "category": "memory",
        "subcategory": subcat,
        "difficulty": diff,
        "source_id": qid,
        "question_date": item["question_date"],
        "prompt": f"Current date: {item['question_date']}\nQuestion: {item['question']}\n\nThe memory bank is in `./bank/` ({len(manifest_eps)} episode files, each starting with `=== <ep_id> (<date>) ===`).",
        "gold": str(item["answer"]),
        "gold_sessions": item.get("answer_session_ids", []),
        "is_abs": qid.endswith("_abs"),
        "local_baseline": local_note,
        "task_dir": str(tdir),
    })

# 2. AIME 2025 tasks
for idx, diff in [(5, "medium"), (13, "hard"), (29, "hard")]:
    item = aime_list[idx]
    tid = f"aime25_{idx}"
    lr = aime_local_rows.get(tid, {})
    tdir = TASKS_DIR / tid
    tdir.mkdir(parents=True, exist_ok=True)
    prob = item["problem"]
    (tdir / "problem.txt").write_text(prob + "\n")
    suite.append({
        "id": tid,
        "category": "math",
        "subcategory": "aime25",
        "difficulty": diff,
        "source_id": str(item["id"]),
        "prompt": f"Solve the following AIME 2025 problem. Give the exact integer answer inside \\boxed{{...}}.\n\n{prob}",
        "gold": str(item["answer"]).strip(),
        "local_baseline": f"local 4L: ok={lr.get('ok')} gen_toks={lr.get('gen_toks')} tool_calls={lr.get('tool_calls')}",
        "task_dir": str(tdir),
    })

# 3. GPQA Diamond tasks
for idx, diff in [(9, "medium"), (10, "hard")]:
    item = gpqa_list[idx]
    tid = f"gpqa_{idx:03d}"
    lrs = gpqa_local_by_id.get(tid, [])
    ok_cnt = sum(bool(x["ok"]) for x in lrs)
    avg_th = int(sum(x.get("think_tokens", 0) for x in lrs) / max(1, len(lrs)))
    tdir = TASKS_DIR / tid
    tdir.mkdir(parents=True, exist_ok=True)
    qtxt = item.get("question") or item.get("prompt")
    (tdir / "question.txt").write_text(qtxt + "\n")
    suite.append({
        "id": tid,
        "category": "science",
        "subcategory": "gpqa_diamond",
        "difficulty": diff,
        "source_id": tid,
        "prompt": f"Answer the following GPQA Diamond science question. Put ONLY the single capital letter (A, B, C, or D) inside \\boxed{{...}}.\n\n{qtxt}",
        "gold": str(item["answer"]).strip().upper(),
        "local_baseline": f"local night-2026-12-07: {ok_cnt}/{len(lrs)} pass, avg_think={avg_th}t",
        "task_dir": str(tdir),
    })

# 4. LiveCodeBench algorithmic coding tasks
for lid, diff in [("lcb_M4_3720", "medium"), ("lcb_H2_3783", "hard"), ("lcb_H4_3781", "hard")]:
    item = lcb_by_id[lid]
    tdir = TASKS_DIR / lid
    tdir.mkdir(parents=True, exist_ok=True)
    starter = item.get("starter_code") or ""
    (tdir / "problem.md").write_text(f"# {item['title']} ({item['difficulty']})\n\n{item['question_content']}\n")
    (tdir / "starter.py").write_text(starter + "\n")
    # Store tests outside the agent's prompt (hidden harness grader!)
    (ROOT / f"tests_{lid}.json").write_text(json.dumps({
        "func_name": item.get("func_name"),
        "testtype": item.get("testtype"),
        "tests": item.get("tests"),
    }))
    suite.append({
        "id": lid,
        "category": "coding",
        "subcategory": f"lcb_{item['difficulty']}",
        "difficulty": diff,
        "source_id": item["question_id"],
        "title": item["title"],
        "func_name": item.get("func_name"),
        "testtype": item.get("testtype"),
        "tests_file": str(ROOT / f"tests_{lid}.json"),
        "prompt": (
            f"Solve the algorithmic coding problem in `./problem.md` (starter code in `./starter.py`).\n"
            f"Write your complete Python 3 solution into `./solution.py` (using the exact starter signature) "
            f"and verify it on edge cases before finishing.\n\n"
            f"Title: {item['title']}\n\n{item['question_content']}\n\nStarter code:\n```python\n{starter}\n```"
        ),
        "gold": f"{len(item.get('tests') or [])} hidden unit tests",
        "local_baseline": f"LCB {item['difficulty']} ({len(item.get('tests') or [])} tests)",
        "task_dir": str(tdir),
    })

out_path = ROOT / "suite12.json"
out_path.write_text(json.dumps(suite, indent=2))
print(f"Built {len(suite)} cross-section tasks -> {out_path}")
for t in suite:
    print(f"  {t['id']:18} | {t['category']:8} | {t['difficulty']:6} | {t['local_baseline']}")
